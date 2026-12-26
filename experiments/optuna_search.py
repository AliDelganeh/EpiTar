import gc
import optuna
from pathlib import Path
import pandas as pd
import torch
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler
import time

from src.model.epitar_model import EpiTarModel
from src.training.optimizer import get_stage1_params, get_stage2_params
from src.training.infrence import evaluate
from src.training.loss.loss import MultiTaskLoss
from src.training.loss.JSD_critic import JSDCritic
from src.training.train_utils import beta_anneling, lambda_anneling, get_cos_lr
from src.model.prepare_bert import Prepare
from src.data.dataloader import build_data

def create_obj(df, seed, name, batch_size):
    def objective(trial):
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        lr_bert = trial.suggest_float("lr_bert", 1e-5, 5e-5, log=True)
        lr_head = trial.suggest_float("lr_head", 1e-4, 1e-3, log=True)
        latent_dim = trial.suggest_categorical("latent_dim", [64, 128])
        beta1_max = trial.suggest_float("beta1", 0.01, 0.7, log=True)
        beta2_max = trial.suggest_float("beta2", 0.01, 0.7, log=True)
        lambda1_max = trial.suggest_float("lambda1", 0.001, 0.1, log=True)
        lambda2_max = lambda1_max
        # lambda2_max= trial.suggest_float("lambda1", 1e-4, 1e-1, log=True)
        
        if name == "epitar":
            use_focal=True
            gamma = trial.suggest_categorical("gamma", [1.0, 2.0, 3.0])
            w_neg = trial.suggest_float("w_neg", 0.55, 0.65)
            w_pos = 1.0 - w_neg

        else:
            use_focal=False
            gamma, w_neg, w_pos = None, 0.5, 0.5
        
        criterion = MultiTaskLoss(use_focal=use_focal, use_jsd=True, w_neg=w_neg, w_pos=w_pos).to(device)
        val_criterion = MultiTaskLoss(use_focal=use_focal, use_jsd=False, w_neg=w_neg, w_pos=w_pos).to(device)


        mrna_bert = Prepare(target_module = ['wo', 'gated_layers', 'Wqkv'])
        mirna_bert = Prepare(target_module = ['wo', 'gated_layers', 'Wqkv'])
        mrna_encoder = mrna_bert.prepare_bert()
        mirna_encoder = mirna_bert.prepare_bert()

        mrna_tokenizer= mrna_bert.prepare_tokenizer()
        mirna_tokenizer= mirna_bert.prepare_tokenizer()

        train_loader, val_loader = build_data(mrna_tokenizer=mrna_tokenizer, mirna_tokenizer=mirna_tokenizer, split_type="groupshuffle_split",
                                            df=df, seed=seed, batch_size=batch_size, for_optuna=True, split_data=True)


        num_epoches = 8
        stage1_epoches = 3
        total_steps = len(train_loader) * num_epoches
        stage1_steps = stage1_epoches * len(train_loader)
        stage2_steps = total_steps - stage1_steps
        global_step = 0
        accumulation_steps = 4

        best_score = 0

   
        model = EpiTarModel(
            mrna_encoder, mirna_encoder,
            h_dim_mrna=768, h_dim_mirna=768,
            latent_dim=latent_dim,).to(device)
    
        
        critic1 = JSDCritic(dim_x=latent_dim, dim_y=768).to(device)
        critic2 = JSDCritic(dim_x=latent_dim, dim_y=768).to(device)

        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16) 
       
        stage1_parameter = get_stage1_params(model, lr_head=lr_head)
        optimizer = torch.optim.AdamW(stage1_parameter)
        for g in optimizer.param_groups:
            g["base_lr"] = g["lr"]
        
        critic_optimizer = torch.optim.AdamW(list(critic1.parameters()) + list(critic2.parameters()), lr=lr_head)
        
        # critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=lr_head)

        try:
            for epoch in range(num_epoches):
                model.train()
                critic1.train()
                critic2.train()

                train_correct = 0
                train_total = 0
                train_loss = 0.0


                if epoch == stage1_epoches:
                    print("\nStage 2 of training start: unfreeze bert models")
                    
                    head_groups, bert_groups = get_stage2_params(model, lr_head, lr_bert)
                    # optimizer = torch.optim.AdamW(head_groups + bert_groups)
                    for g in optimizer.param_groups:
                        if g["group_type"] == "head":
                            g["base_lr"] = lr_head

                    for g in bert_groups:
                        g["base_lr"] = lr_bert
                        optimizer.add_param_group(g)

                
                optimizer.zero_grad()
                critic_optimizer.zero_grad()

                trial_start = time.perf_counter()
                
                progressbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epoches}")

                for batch_idx, batch in enumerate(progressbar):
                    for k, v in batch.items():
                        if isinstance(v, torch.Tensor):
                            batch[k] = v.to(device)

                    group_start = (batch_idx // accumulation_steps) * accumulation_steps
                    group_size = min(accumulation_steps, len(train_loader) - group_start)

                    scale_factor_head = 1.0
                    scale_factor_bert = 1.0
                    current_lr_head = lr_head
                    current_lr_bert = 0.0
                    
                    if global_step < stage1_steps:
                        current_lr_head = get_cos_lr(
                            global_step, int(0.2 * stage1_steps), stage1_steps, lr_head)
                        
                        scale_factor_head = current_lr_head / lr_head
                    
                    else:
                        current_step = global_step - stage1_steps
                    
                        current_lr_head = get_cos_lr(
                            current_step, int(0.2 * stage2_steps), stage2_steps, lr_head)

                        current_lr_bert = get_cos_lr(
                            current_step, int(0.2 * stage2_steps), stage2_steps, lr_bert)

                        scale_factor_head = current_lr_head / lr_head
                        scale_factor_bert = current_lr_bert / lr_bert
                

                    for param_group in optimizer.param_groups:
                        if param_group["group_type"] == "head":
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
                        loss, *_ = criterion(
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

                        loss = loss / group_size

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
                    probs = (torch.sigmoid(logits.squeeze(-1)) > 0.5).long()
                    pred = torch.argmax(logits, dim=1)
                    train_correct += (pred == labels).sum().item()
                    train_acc = train_correct / labels.size(0)
                    train_loss += loss.item() * accumulation_steps
                    progressbar.set_postfix({"loss": f"{train_loss:.3f}"})
                    
                    

                    global_step += 1

                val_metrics, *_ = evaluate(
                            model, val_loader, device,
                            val_criterion, batch_size, gamma,
                            beta1=1.0, beta2=1.0)

                val_acc, val_aupr = float(val_metrics["accuracy"]), float(val_metrics["aupr"])
                score = 0.7 * val_aupr + 0.3 * val_acc
                
                if best_score < score:
                    best_score = score
                
                trial.report(score, epoch)
                trail_duration = time.perf_counter() - trial_start
                print(f"Trial duration: {trail_duration/60:.2f} minutes")
                
                if trial.should_prune():
                    raise optuna.TrialPruned()
                

            return best_score
        
        finally:
            del model
            del optimizer
            del critic_optimizer
            del critic1
            del critic2
            del criterion
            del val_criterion

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return objective
    
)
