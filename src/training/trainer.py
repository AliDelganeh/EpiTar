import random
import os
import torch
import numpy as np
import pandas as pd
from src.model.prepare_bert import Prepare
from src.model.epitar_model import EpiTarModel

from src.training.train_loop import train_loop
from src.training.infrence import test
from src.training.loss.loss import MultiTaskLoss
from src.training.loss.JSD_critic import JSDCritic
from src.data.dataloader import build_data

def run_experiment(
        dataset_name, seed, num_epochs, batch_size, save_dir, latent_dim,
        lr_head, lr_bert, beta1_max, beta2_max, lambda1_max, 
        df_path=None, train_path=None, val_path=None, test_path=None,
        w_neg=None, w_pos=None, gamma=None, split=True, for_ig=False):

    """
    split=True:
        Load the full dataset from train_path and create random splits.

    split=False:
        Load predefined train, validation and test datasets.
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    #build model
    mrna_bert = Prepare(target_module = ['wo', 'gated_layers', 'Wqkv'])
    mirna_bert = Prepare(target_module = ['wo', 'gated_layers', 'Wqkv'])
    mrna_encoder = mrna_bert.prepare_bert()
    mirna_encoder = mirna_bert.prepare_bert()

    mrna_tokenizer= mrna_bert.prepare_tokenizer()
    mirna_tokenizer= mirna_bert.prepare_tokenizer()

    model = EpiTarModel(mrna_encoder=mrna_encoder, mirna_encoder=mirna_encoder, h_dim_mrna=768, h_dim_mirna=768, latent_dim=latent_dim).to(device)

    critic1 = JSDCritic(dim_x=latent_dim, dim_y=768).to(device)
    critic2 = JSDCritic(dim_x=latent_dim, dim_y=768).to(device)

    run_log_dir = os.path.join(save_dir, f"seed_{seed}")
    os.makedirs(run_log_dir, exist_ok=True)
    best_model_path = os.path.join(run_log_dir, "best_epitar_model.pt")
    
    run_checkpoint = os.path.join(run_log_dir, "training_checkpoint.pt")

    if for_ig:
        if not os.path.exists(best_model_path):
            raise FileNotFoundError(
                f"Best model checkpoint not found: {best_model_path}"
                )

        checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint)
        model.eval()
       
        test_df = pd.read_csv(test_path)
        test_loader = build_data(mrna_tokenizer=mrna_tokenizer, mirna_tokenizer=mirna_tokenizer,
                             test_df=test_df, seed=seed, batch_size=batch_size, for_optuna=False, 
                             split_data=False, for_ig=True
                             )
    
    elif split:
        df = pd.read_csv(df_path)
        train_loader, val_loader, test_loader = build_data(
            mrna_tokenizer=mrna_tokenizer, mirna_tokenizer=mirna_tokenizer, split_type="random_split",
            df=df, seed=seed, batch_size=batch_size, for_optuna=False, split_data=True)

    else:        
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)
        
        train_loader, val_loader, test_loader = build_data(
            mrna_tokenizer=mrna_tokenizer, mirna_tokenizer=mirna_tokenizer,
            train_df=train_df, val_df=val_df, test_df=test_df, seed=seed, 
            batch_size=batch_size, for_optuna=False, split_data=False)

    if dataset_name == "epitar":
        use_focal = True
        
        if gamma is None or w_neg is None or w_pos is None:
            raise ValueError(
                "gamma, w_neg and W_pos must be provided for Focal Loss."
            )
        gamma = gamma
        w_neg = w_neg
        w_pos = w_pos
    
    else:
        use_focal=False

        gamma, w_neg, w_pos = None, 0.5, 0.5

    val_criterion = MultiTaskLoss(use_focal=use_focal, use_jsd=False, w_neg=w_neg, w_pos=w_pos).to(device)

    if not for_ig:
        train_loop(model=model, critic1=critic1, critic2=critic2, num_epochs=num_epochs, batch_size=batch_size,
                    use_focal=use_focal,lr_head=lr_head, lr_bert=lr_bert, beta1_max=beta1_max, beta2_max=beta2_max, 
                    lambda1_max=lambda1_max, train_loader=train_loader, val_loader=val_loader, log_file_path=run_log_dir,
                    w_neg=w_neg, w_pos=w_pos, gamma=gamma, resume=True, checkpoint_path=run_checkpoint)


    best_model_path = os.path.join(run_log_dir, "best_epitar_model.pt")

    if not for_ig:
        if os.path.exists(best_model_path):
            model.load_state_dict(
                torch.load(best_model_path, map_location=device)
            )
        else:
            raise FileNotFoundError(
                f"Best model checkpoint not found: {best_model_path}"
            )
        
    test_metric, all_label, all_probs = test(
        model=model, test_dataloader=test_loader, device=device, criterion=val_criterion, batch_size=batch_size,
        gamma=gamma, beta1=1.0, beta2=1.0, log_path=run_log_dir)

    np.savez(
        os.path.join(run_log_dir, "test_auxiliary.npz"), label=all_label, probs=all_probs)

    results_df = pd.DataFrame([test_metric])

    result_csv_path = os.path.join(run_log_dir, "test_metrics.csv")

    results_df.to_csv(result_csv_path, index=False)

    print("\n" + "=" * 20)
    print(f"FINAL TEST RESULT (seed={seed}):")
    for metric in ["accuracy", "precision", "recall", "f1", "auc", "aupr"]:
        print(f"{metric.upper():<10}: {test_metric[metric]:.4f}")
    return results_df   
