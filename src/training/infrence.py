
from tqdm import tqdm
import os
import torch

from src.training.train_utils import compute_metrics

@torch.no_grad()
def evaluate(model, val_loader, device, criterion, batch_size, gamma=None, beta1=1.0, beta2=1.0):
    model.eval()
    all_probs, all_labels, all_preds = [], [], []
    total_loss = 0.0
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
   
    for batch in val_loader:
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)

        with torch.autocast(device_type=device.type, dtype=amp_dtype,enabled=use_amp):
            logits, mu1, logvar1, mu2, logvar2, *_= model(
                mirna_ids=batch["mirna_ids"],
                mrna_ids=batch["mrna_ids"],
                mirna_mask=batch["mirna_attention_mask"],
                mrna_mask=batch["mrna_attention_mask"],
                epivec=batch["epivec"],
                return_attention=False
                )
            
            loss, *_ = criterion(
                logits, batch["label"],
                mu1=mu1, logvar1=logvar1,
                mu2=mu2, logvar2=logvar2, 
                gamma=gamma, 
                beta1=beta1, beta2=beta2,
                mask1=batch["mrna_attention_mask"],
                mask2=batch["mirna_attention_mask"]
                )
            
       
        labels = batch["label"].cpu().view(-1)
        total_sampel = labels.size(0)
        total_loss += loss.item() * total_sampel
        
        probs = torch.sigmoid(logits.squeeze(-1).float()).cpu().view(-1)
        preds = (probs > 0.5).long()


        all_probs.extend(probs.numpy().tolist())
        all_labels.extend(labels.numpy().tolist())
        all_preds.extend(preds.numpy().tolist())

    avg_loss = total_loss / total_sampel

    val_matrics = compute_metrics(all_preds, all_probs, all_labels)
    val_matrics["loss"] = avg_loss

    return val_matrics, all_labels, all_probs

# ============================================================================
# Test
# ============================================================================

@torch.no_grad()
def test(model, test_dataloader, device, criterion, batch_size, gamma=None, beta1=1.0, beta2=1.0, log_path="./logs"):
    os.makedirs(log_path, exist_ok=True)
    model.eval()

    all_probs, all_labels, all_preds, all_logits = [], [], [], []
    total_loss = 0.0
    
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    for batch in test_dataloader:
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)
        
        with torch.autocast(device_type=device.type, dtype=amp_dtype,enabled=use_amp):
            logits, mu1, logvar1, mu2, logvar2, *_= model(
                mirna_ids=batch["mirna_ids"],
                mrna_ids=batch["mrna_ids"],
                mirna_mask=batch["mirna_attention_mask"],
                mrna_mask=batch["mrna_attention_mask"],
                epivec=batch["epivec"],
                return_attention=False
                )
            
            loss, *_ = criterion(
                logits, batch["label"],
                mu1=mu1, logvar1=logvar1,
                mu2=mu2, logvar2=logvar2, 
                gamma=gamma,
                beta1=beta1, beta2=beta2,
                mask1=batch["mrna_attention_mask"],
                mask2=batch["mirna_attention_mask"]
                )

        labels = batch["label"].cpu().view(-1)
        total_sampel = labels.size(0)
        total_loss += loss.item() * total_sampel
        probs = torch.sigmoid(logits.squeeze(-1).float()).cpu().view(-1)
        preds = (probs > 0.5).long()
        labels = batch["label"].cpu().view(-1)

        all_probs.extend(probs.numpy().tolist())
        all_labels.extend(labels.numpy().tolist())
        all_preds.extend(preds.numpy().tolist())
    
    
    avg_loss = total_loss / max(1, total_sampel)

    test_metrics = compute_metrics(all_preds, all_probs, all_labels)
    test_metrics["loss"] = avg_loss

    print(f"\n Test Loss: {test_metrics['loss']:.4f} | Acc: {test_metrics['accuracy']:.4f} | "
          f"\n AUC: {test_metrics['auc']:.4f} | AUPR: {test_metrics['aupr']:.4f} | F1: {test_metrics['f1']:.4f} |"
          f"\n sensitivity: {test_metrics['sensitivity']}| specificity: {test_metrics['specificity']} |"
          f"\n ppv: {test_metrics['ppv']} | npv: {test_metrics['npv']}")

    return test_metrics, all_labels, all_probs
