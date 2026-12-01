import torch
from captum.attr import LayerIntegratedGradients
from src.interpretability.wrapper import EpiTarWraper
import numpy as np
import os
import time
import random
    

def build_baseline(input_ids, tokenizer, device):
    """
    create baseline for integrated gradiant for thisMask non-special sequence tokens
    with mask_token_id while keeping special tokens
    
    input:
        input_ids: torch.tensor of associeted embedding shape(batch, rna seq len)
        tokenizer: tokenizer for associeted embedding
        special_ids:special token ids for associeted embedding
    output:
        baseline: torch.tensor of associeted embedding shape(batch, rna seq len)
    """
    special_ids = torch.tensor(tokenizer.all_special_ids, device=device)
    baseline = input_ids.clone()

    mask = torch.isin(input_ids, special_ids)
    baseline[~mask] = tokenizer.mask_token_id
    return baseline

def load_model_and_ligs(model, weight_path, seed, device):
    """
    Load model weights  and create LayerIntegratedGradients objects
    """

    run_log_dir = os.path.join(weight_path, f"seed_{seed}")
    best_model_path = os.path.join(run_log_dir, "best_model.pt")

    if not os.path.exists(weight_path):
        raise FileExistsError(f"the model weights not exist in: {best_model_path}")

    model = model.to(device)
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"]

    model.load_state_dict(state_dict)
    model.eval()

    wrapper = EpiTarWraper(model).to(device)
    wrapper.eval()

    layers = {
        "mrna": model.mrna_encoder.get_input_embeddings(),
        "mirna": model.mirna_encoder.get_input_embeddings(),
        }
    forwards = {
        "with_m6a": wrapper.with_m6a_forward,
        "without_m6a": wrapper.without_m6a_forward,
    }

    ligs = {
        rna: {
            cond: LayerIntegratedGradients(forward_func=forwards[cond], layer=layers[rna])
            for cond in ["with_m6a", "without_m6a"]
        }
        for rna in ["mrna", "mirna"]
    }

    return model, wrapper, ligs

def prepare_ig_batch(batch, mrna_tokenizer, mirna_tokenizer, device):
    """
    build baselines, inputs, and additional_forward_args
    """

    for k, v in batch.items():
        if isinstance (v, torch.Tensor):
            batch[k] = v.to(device)

    mrna_baseline = build_baseline(batch["mrna_ids"], mrna_tokenizer)
    mirna_baseline = build_baseline(batch["mirna_ids"], mirna_tokenizer)

    inputs = (batch["mrna_ids"], batch["mirna_ids"])
    
    baselines_by_rna = {
        "mrna": (mrna_baseline, batch["mirna_ids"]),
        "mirna": (batch["mrna_ids"], mirna_baseline),
    }
    additional_forward_args = (batch["mirna_attention_mask"],
                                batch["mrna_attention_mask"],
                                batch["epivec"])

    return {
        "mrna_baseline": mrna_baseline,
        "mirna_baseline": mirna_baseline,
        "inputs": inputs,
        "baselines_by_rna": baselines_by_rna,
        "additional_forward_args": additional_forward_args,
    }


def benchmark_n_step(loader, model, mrna_tokenizer, mirna_tokenizer, path,
                      seed, internal_batch_size=32, steps=(16, 32, 64), device=None):

    """Find convergence delta and runtime across step counts on a single batch."""

    if device == None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    batch = next(iter(loader))
    model, wrapper, ligs = load_model_and_ligs(model, path, seed, device)
    summary = []

    prepared = prepare_ig_batch(batch, mrna_tokenizer, mirna_tokenizer, device)

    inputs = prepared["inputs"]
    add_args = prepared["additional_forward_args"]

    for rna in ["mrna", "mirna"]:
        for cond in ["with_m6a", "without_m6a"]:
            lig = ligs[rna][cond]
            baseline = prepared["baselines_by_rna"][rna]

            for n_step in steps:
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                start_time = time.perf_counter()

                _, delta = lig.attribute(inputs=inputs,
                                         baselines=baseline,
                                         additional_forward_args=add_args,
                                         n_steps=n_step,
                                         internal_batch_size=internal_batch_size,
                                         return_convergence_delta=True,
                ) 
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                elapsed_sec = time.perf_counter() - start_time 

                abs_delta = torch.abs(delta.detach().cpu())

                data = {
                    "rna":rna,
                    "m6A condition":cond,
                    "n_step":n_step,
                    "runtime_sec": round(elapsed_sec, 4),
                    "mean_abs_delta": abs_delta.mean().item(),
                    "max_abs_delta": abs_delta.max().item()
                } 
                summary.append(data)

                print(
                    f"rna={rna:5s} | cond={cond:11s} | n_step={n_step} | "
                    f"time={data['runtime_sec']:.4f}s | "
                    f"mean|delta|={data['mean_abs_delta']:.6f} | "
                    f"max|delta|={data['max_abs_delta']:.6f}"
                )

def ig_test(model, loader, mrna_tokenizer, mirna_tokenizer,
             batch_size, run_dir, seed=42, device=None):

    if device == None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    torch.backends.cudnn.deterministic = True

    prepared = prepare_ig_batch(batch, mrna_tokenizer, mirna_tokenizer, device)

    model, wrapper, ligs = load_model_and_ligs(model, run_dir, device)
     
    results = {
        rna: {
            m6a_condition: {"score": [], "delta": []}
            for m6a_condition in ["with_m6a", "without_m6a"]
        }
        for rna in ["mrna", "mirna"]
    }

    for batch in loader:
        prepared = prepare_ig_batch(batch, mrna_tokenizer, mirna_tokenizer, device)
        inputs = prepared["inputs"]
        add_args = prepared["additional_forward_args"]
        
        for rna in ["mrna", "mirna"]:
            baseline = prepared["baselines_by_rna"][rna]
            for m6a_condition in ["with_m6a", "without_m6a"]:
                attr, delta = ligs[rna][m6a_condition].attribute(inputs=inputs,
                                                                baselines=baseline,
                                                                additional_forward_args= add_args,
                                                                n_steps=64,
                                                                internal_batch_size=batch_size,
                                                                return_convergence_delta=True)

                # sum over hidden dim of representation
                score = attr.sum(dim=-1).detach().cpu() 
                delta = delta.detach().cpu()

                results[rna][m6a_condition]["score"].append(score)
                results[rna][m6a_condition]["delta"].append(delta)

    saved_ig = {}
    for rna in ["mrna", "mirna"]:
        for m6a_condition in ["with_m6a", "without_m6a"]:
            scores = torch.cat(results[rna][m6a_condition]["score"], dim=0)
            deltas = torch.cat(results[rna][m6a_condition]["delta"], dim=0)
        
            saved_ig[f"{rna}_{m6a_condition}_scores"] = scores.numpy()
            saved_ig[f"{rna}_{m6a_condition}_deltas"] = deltas.numpy()
        
            results[rna][m6a_condition]["score"] = scores
            results[rna][m6a_condition]["delta"] = deltas 
    
    np.savez(os.path.join(run_dir, "ig_results.npz"), **saved_ig)
    return results

#####################################################################################################################################################################################################################
#####################################################################################################################################################################################################################

mrna_bert = Prepare(target_module = ['wo', 'gated_layers', 'Wqkv'])
mirna_bert = Prepare(target_module = ['wo', 'gated_layers', 'Wqkv'])
mrna_encoder = mrna_bert.prepare_bert()
mirna_encoder = mirna_bert.prepare_bert()
model = EpiTarModel(mrna_encoder, mirna_encoder, h_dim_mrna=768, h_dim_mirna=768,
                    lattent_dim=latent_dim, determinestic=True).to(device)


mrna_tokenizer= mrna_bert.prepare_tokenizer()
mirna_tokenizer= mirna_bert.prepare_tokenizer()

train_loader, val_loader = build_data(mrna_tokenizer=mrna_tokenizer, mirna_tokenizer=mirna_tokenizer, split_type="static",
                                    df=df, seed=seed, batch_size=batch_size, split_data=False, for_ig=True)

   
    