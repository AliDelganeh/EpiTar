
import torch.nn as nn

def prepare_weight_decay(module:nn.Module, weight_decay=0.05, lr=None):
    """
    this function prepares the parameters of a given module for optimization, applying weight decay to all parameters except
    ("baias", "layernorm") and return a list of dictionaries thats required for optimizer initialization.
    """
    no_decay_keywords = ["bias", "layernorm", "layer_norm", "rmsnorm"]
    optimizer_grouped_parameters = []

    for name, parameters in module.named_parameters():
        if not parameters.requires_grad:
            continue

        w = 0.0 if any(nd in name.lower() for nd in no_decay_keywords) else weight_decay

        grouped_parameters ={"params": [parameters], "weight_decay": w ,"lr" : lr, "base_lr": lr, "group_type": "head"}
        optimizer_grouped_parameters.append(grouped_parameters)
    return optimizer_grouped_parameters

def get_stage1_params(model, lr_head, lr_bert=None, weight_decay=0.05):
    """
    freeze the BERT encoders and only train Other modules
    """
    optimizer_grouped_parameters = []

    for encoder in [model.mrna_encoder, model.mirna_encoder]:
        for param in encoder.parameters():
            param.requires_grad = False

    modules = ["film", "mirna_vib", "mrna_vib", "mlp", "mrna_attention", "mirna_attention", "pooling", "layernorm1", "Linear1", "mrna_cross_pooling", "mirna_cross_pooling"]
    for module in modules:
        if hasattr(model, module):
            mod = getattr(model, module)
            optimizer_grouped_parameters.extend(
              prepare_weight_decay(mod, weight_decay, lr_head)
            )
    return optimizer_grouped_parameters

def get_stage2_params(model, lr_head, lr_bert, weight_decay=0.05, deacy_rate=0.95):

    """
    unfreeze LoRA parameters and apply LLRD
    """
    no_decay_keywords = ["bias", "layernorm", "layer_norm", "rmsnorm"]
    optimizer_header_parameters = []
    optimizer_bert_parameters = []

    modules = ["film", "mirna_vib", "mrna_vib", "mlp", "mrna_attention", "mirna_attention", "pooling", "layernorm1", "Linear1", "mrna_cross_pooling", "mirna_cross_pooling"]
    for module in modules:
        if hasattr(model, module):
            mod = getattr(model, module)
            optimizer_header_parameters.extend(
              prepare_weight_decay(mod, weight_decay, lr_head)
            )

    #unfreeze bert model
    for encoder in [model.mirna_encoder, model.mrna_encoder]:
        num_layers = encoder.config.num_hidden_layers

        for name, parameters in encoder.named_parameters():
            
            if "lora" in name.lower():
                parameters.requires_grad = True

                if  "encoder.layer" in name:
                    current_layer = int(name.split("encoder.layer.")[1].split(".")[0])
                    idx_from_top = num_layers - current_layer - 1
                    lr = lr_bert * (deacy_rate ** idx_from_top)

                else:
                    lr = lr_bert
                
            else:
                parameters.requires_grad = False
                continue

            
            w = 0.0 if any(nd in name.lower() for nd in no_decay_keywords) else weight_decay

            grouped_parameters ={"params": [parameters], "weight_decay": w, "lr":lr, "base_lr": lr, "group_type" :"bert"}
            optimizer_bert_parameters.append(grouped_parameters)
    
    return optimizer_header_parameters, optimizer_bert_parameters
