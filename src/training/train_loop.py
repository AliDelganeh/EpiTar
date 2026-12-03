
import torch
import os
from tqdm import tqdm

from src.training.train_utils import beta_anneling, lambda_anneling, get_cos_lr
from src.training.loss.loss import MultiTaskLoss
from src.training.optimizer import get_stage1_params, get_stage2_params
from src.training.infrence import evaluate


def train_loop(model, critic1, critic2, num_epochs, batch_size,
                use_focal,train_loader=None, val_loader=None,
                log_file_path="./logs", w_neg=None, w_pos=None,
                gamma=None, resume = True, checkpoint_path="./logs"):

    os.makedirs(log_file_path, exist_ok=True)


    steps_per_epoch = len(train_loader)
    total_steps = num_epochs * steps_per_epoch
    len_stage1 = int(0.25 * total_steps)
    len_stage2 = total_steps - len_stage1
    warmup_step_1 = int(0.2 * len_stage1)
    warmup_step_2 = int(0.2 * len_stage2)

    # value obtained from Optuna
    lr_head = 4e-4
    lr_bert = 2e-5

    beta1_max, beta2_max = 0.7, 0.7
    lambda1_max= lambda2_max = 0.7

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)        
 
    criterion = MultiTaskLoss(use_focal=use_focal, use_jsd=True, w_neg=w_neg, w_pos=w_pos).to(device)
    val_criterion = MultiTaskLoss(use_focal=use_focal, use_jsd=False, w_neg=w_neg, w_pos=w_pos).to(device)

    accumulation_steps = 4
    model.to(device)
    # critic.to(device)
    critic1.to(device)
    critic2.to(device)
    
    patience = 8
    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    early_stopping_counter = 0
    in_stage2 = False

    stage1_parameter = get_stage1_params(model, lr_head=lr_head)
    optimizer = torch.optim.AdamW(stage1_parameter)
    for g in optimizer.param_groups:
        g["base_lr"] = g["lr"]
    
    critic_optimizer = torch.optim.AdamW(list(critic1.parameters()) + list(critic2.parameters()), lr=lr_head)
    
    if resume and os.path.exists(checkpoint_path):
        print("checkpoint exist and  checkpoint is loading")
        checkpoint = torch.load(checkpoint_path, map_location=device)

        model.load_state_dict(checkpoint["model_state_dict"])
        critic1.load_state_dict(checkpoint["critic1_state_dict"])
        critic2.load_state_dict(checkpoint["critic2_state_dict"])
        # critic.load_state_dict(checkpoint["critic_state_dict"])
        
        start_epoch = checkpoint["epoch"] + 1
        global_step = checkpoint["global_step"]
        best_val_loss = checkpoint["best_val_loss"]
        early_stopping_counter = checkpoint["early_stopping_counter"]
        in_stage2 = checkpoint["in_stage2"]

        if in_stage2:
            head_groups, bert_groups = get_stage2_params(
                model, lr_head, lr_bert
            )
            optimizer = torch.optim.AdamW(head_groups + bert_groups)

        else:
            stage1_parameter = get_stage1_params(model, lr_head)
            optimizer = torch.optim.AdamW(stage1_parameter)

        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        for g in optimizer.param_groups:
            g["base_lr"] = g["lr"]

        critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])
        
        if amp_dtype == torch.float16 and "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])

        print(f"the model parmeters are recoverd")


    for epoch in range(start_epoch, num_epochs):
        model.train()
        # critic.train()
        critic1.train()
        critic2.train()

        train_loss = 0.0
        train_correct = 0.0
        running_cl = 0.0
        running_mrna_kl = 0.0
        running_mirna_kl = 0.0
        total_samples = 0

        progress_bar = tqdm(train_loader, desc=f"epoch {epoch + 1} / {num_epochs}")
        optimizer.zero_grad()
        critic_optimizer.zero_grad()

        for batch_idx, batch in enumerate(progress_bar):
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)

            if global_step == len_stage1:
                print("\nStage 2 of training start: unfreeze bert models")
                
                head_groups, bert_groups = get_stage2_params(model, lr_head, lr_bert)
                # optimizer = torch.optim.AdamW(head_groups + bert_groups)
                for g in optimizer.param_groups:
                    if g["group_type"] == "head":
                        g["base_lr"] = lr_head

                for g in bert_groups:
                    optimizer.add_param_group(g)
                
                in_stage2= True

            current_base_lr_head = lr_head
            current_base_lr_bert = 0.0

            scale_factor_head = 1.0
            scale_factor_bert = 1.0
            if global_step < len_stage1:
                current_base_lr_head = get_cos_lr(global_step, warmup_step_1, len_stage1, base_lr=lr_head)
                scale_factor_head = current_base_lr_head / lr_head

            else:
                steps_in_stage2 = global_step - len_stage1
                stage2_lr_head = 0.5 * lr_head
                current_base_lr_head = get_cos_lr(steps_in_stage2, warmup_step_2, len_stage2, base_lr=stage2_lr_head)
                current_base_lr_bert = get_cos_lr(steps_in_stage2, warmup_step_2, len_stage2, base_lr=stage2_lr_head)
                
                scale_factor_head = current_base_lr_head / lr_head
                scale_factor_bert = current_base_lr_bert / lr_bert
                

            for param_group in optimizer.param_groups:
                if param_group.get("group_type") == "head":
                    param_group["lr"] = param_group["base_lr"] * scale_factor_head
                else:
                    param_group["lr"] = param_group["base_lr"] * scale_factor_bert

            beta1 = beta_anneling(global_step, total_steps, beta_max=beta1_max)
            beta2 = beta_anneling(global_step, total_steps, beta_max=beta2_max)
            lambda1 = lambda_anneling(global_step, total_steps, lambda_max=lambda1_max)
            lambda2 = lambda_anneling(global_step, total_steps, lambda_max=lambda2_max)


            with torch.autocast(device_type=device.type, dtype=amp_dtype,enabled=use_amp):
                
                logits, mu_mrna, logvar_mrna, mu_mir, logvar_mir, p_mrna, p_mir, h_mrna, h_mir = model(
                    mirna_ids=batch["mirna_ids"],
                    mrna_ids=batch["mrna_ids"],
                    mirna_mask=batch["mirna_attention_mask"],
                    mrna_mask=batch["mrna_attention_mask"],
                    epivec=batch["epivec"],
                    return_attention=False
                    )
                loss, mirna_kl_b, mrna_kl_b, cl_loss = criterion(
                    logits, batch["label"],
                    mu1=mu_mrna, logvar1=logvar_mrna, 
                    mu2=mu_mir, logvar2=logvar_mir,
                    gamma=gamma, beta1=beta1, beta2=beta2,
                    lambda1=lambda1, lambda2=lambda2, 
                    z1_pooled=p_mrna,  h1_pooled=h_mrna,
                    z2_pooled=p_mir, h2_pooled=h_mir,
                    mask1=batch["mrna_attention_mask"],
                    mask2=batch["mirna_attention_mask"],
                    critic1=critic1,
                    critic2=critic2,
                )
                loss = loss / accumulation_steps

            if amp_dtype == torch.bfloat16:
                loss.backward()
            else:
                scaler.scale(loss).backward()

            if (batch_idx +1) % accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
                if amp_dtype == torch.float16:
                    scaler.unscale_(optimizer)
                    scaler.unscale_(critic_optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    # torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    torch.nn.utils.clip_grad_norm_(list(critic1.parameters()) + list(critic2.parameters()), 1.0)

                    scaler.step(optimizer)
                    scaler.step(critic_optimizer)
                    scaler.update()

                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                    # torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    torch.nn.utils.clip_grad_norm_(list(critic1.parameters()) + list(critic2.parameters()), 1.0)
                    optimizer.step()
                    critic_optimizer.step()

                critic_optimizer.zero_grad()
                optimizer.zero_grad()


            labels = batch["label"].squeeze(-1).long()
            pred = (torch.sigmoid(logits.squeeze(-1)) > 0.5).long()
            
            train_correct += (pred == labels).sum().item()
            train_loss += loss.item() * accumulation_steps
            avg_loss = train_loss / (batch_idx + 1)
            
            total_samples += labels.size(0)

            running_cl += cl_loss.item()
            running_mrna_kl += mrna_kl_b.item()
            running_mirna_kl += mirna_kl_b.item()

            progress_bar.set_postfix({
                "loss": f"{avg_loss:.4f}",
                "lr_head": f"{current_base_lr_head:.2e}",
                "lr_bert" : f"{current_base_lr_bert:.2e}",
                "beta1": f"{beta1:.3f}",
                "beta2": f"{beta2:.3f}",
            })

            global_step += 1

        avg_train_loss = train_loss / total_samples
        train_accuracy = train_correct / total_samples

        val_metrics, *_ = evaluate(
            model, val_loader, device,
            val_criterion, batch_size, gamma,
            beta1=1.0, beta2=1.0)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            early_stopping_counter = 0

            torch.save(model.state_dict(), os.path.join(log_file_path, "best_epitar_model.pt"))
        
        checkpoint = {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "critic1_state_dict": critic1.state_dict(),
            "critic2_state_dict": critic2.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "critic_optimizer_state_dict": critic_optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "early_stopping_counter": early_stopping_counter,
            "in_stage2": in_stage2
        }

        if scaler.is_enabled():
            checkpoint["scaler_state_dict"] = scaler.state_dict()

        torch.save(checkpoint, checkpoint_path)

        print(
            f"\n Epoch {epoch + 1}/{num_epochs} Finished:"
            f"\n Train -> Loss: {avg_train_loss:.4f} | Acc: {train_accuracy:.4f} "
            f"\n Val -> Loss: {val_metrics['loss']:.4f} | Acc: {val_metrics['accuracy']:.4f} |"
            f"\n AUC: {val_metrics['auc']:.4f} | AUPR: {val_metrics['aupr']:.4f}"
        )


        if early_stopping_counter >= patience:
            print("\nNo improvement. [early stopping] training stopped")
            break

