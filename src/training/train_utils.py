import math
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, confusion_matrix,
    f1_score, roc_auc_score, average_precision_score
)


def get_cos_lr(step, warmup_step, total_step, base_lr, min_lr=0.0):
    
    if step < warmup_step:
        return base_lr * (step / max(1, warmup_step))
    
    progress = (step - warmup_step) / max(1, (total_step - warmup_step))
    multiplier = 0.5 * (math.cos(math.pi * progress) + 1.0)
    return min_lr + (base_lr - min_lr) * multiplier


def beta_anneling(step, total_steps, beta_max, beta_min=0.0):
    return beta_min + (beta_max - beta_min) * step / max(1, total_steps)


def lambda_anneling(step, total_steps, lambda_max, lambda_min=0.0):
    return lambda_min + (lambda_max - lambda_min) * step / max(1, total_steps)


def compute_metrics(all_preds, all_probs, all_labels):
    """outputs: Nx2 logits, labels: N"""

    cm = confusion_matrix( all_labels, all_preds,labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "accuracy": accuracy_score(all_labels, all_preds),
        "sensitivity": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "ppv": tp / (tp + fp) if (tp + fp) > 0 else 0.0,
        "npv": tn / (tn + fn) if (tn + fn) > 0 else 0.0,
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "recall": recall_score(all_labels, all_preds, zero_division=0),
        "f1": f1_score(all_labels, all_preds, zero_division=0),
        "auc": roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.5,
        "aupr": average_precision_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0,
    }
    return metrics

