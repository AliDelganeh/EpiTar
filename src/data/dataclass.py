import torch
import numpy as np 
from torch.utils.data import Dataset

def check_token_aligment(attention_mask, seqs, max_len, name):
    n_token = attention_mask.sum(dim=1).tolist()
    unexpected = [i for i , (n,s) in enumerate (zip(n_token, seqs))
         if n != len(s) + 2 and len(s) + 2 <=max_len]

    print(f"{name} dataset contain {len(unexpected)} from {len(seqs)} missmatch")

def process_epivec_for_cls_sep(epivec_list, target_len):
    """
    Pad each epivec to target_len,then add [0] to start and end of epivector
      to epivec have same sahpe with tokenized sequence

    inputs:
        epivec =  list of  epivecs
        target_len = max mRNA nucleotide length (excluding CLS/SEP).
        Output:
            torch.tensor (target_len + 2,)
    """

    processed = []
    for vec in epivec_list:
        vec = list(vec)[:target_len]
        vec_with_special = [0.0] + vec + [0.0]

        if len(vec_with_special) < target_len + 2:
            vec_with_special = vec_with_special + [0.0] * (target_len + 2 - len(vec_with_special))
        
        processed.append(vec_with_special)
    return torch.tensor(processed, dtype=torch.float32)

class BioDataset(Dataset):
    def __init__(self, dataset, mrna_tokenizer, mirna_tokenizer):
        self.mrna_tokenizer = mrna_tokenizer
        self.mirna_tokenizer = mirna_tokenizer

        self.labels = torch.tensor(dataset["label"].values, dtype=torch.long)
        self.has_m6a = torch.tensor(dataset["has_m6a"].values, dtype=torch.float32)

        mrna_raw_list = [m.strip().upper() for m in dataset["Target Site"].astype(str).tolist()]
        mrna_formated_list = [" ".join(list(seq.strip())) for seq in mrna_raw_list]
        
        raw_epivec = dataset["epivec"].tolist()
        max_epivec_len = max(len(v) for v in raw_epivec)
        max_len_mrna = max(len(s) for s in mrna_raw_list) + 2
        
        self.mrna_encodings = mrna_tokenizer(
            mrna_formated_list,
            max_length=max_len_mrna,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt")
        
        mirna_raw_list = dataset["miRNA Seq (3'-->5')"].astype(str).tolist()
        mirna_raw_list = [s.strip().upper().replace("U", "T") for s in mirna_raw_list]
        mirna_formated_list = [" ".join(list(seq.strip().upper())) for seq in mirna_raw_list]
        max_len_mirna = max(len(seq) for seq in mirna_raw_list) + 2

        self.mrna_raw_list = mrna_raw_list
        self.mirna_raw_list = mirna_raw_list
        
        self.mirna_encodings = mirna_tokenizer(
            mirna_formated_list,
            max_length=max_len_mirna,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        
        self.epivec = process_epivec_for_cls_sep(raw_epivec, target_len=max_epivec_len)

        check_token_aligment(self.mrna_encodings["attenSStion_mask"], mrna_raw_list, max_len_mrna, "mRNA")
        check_token_aligment(self.mrna_encodings["attention_mask"], mrna_raw_list, max_len_mrna, "miRNA")
    
    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "mrna seq" : self.mrna_raw_list[index],
            "mirna seq" : self.mirna_raw_list[index],

            "mrna_ids": self.mrna_encodings["input_ids"][index],
            "mrna_attention_mask": self.mrna_encodings["attention_mask"][index],
            "mirna_ids": self.mirna_encodings["input_ids"][index],
            "mirna_attention_mask": self.mirna_encodings["attention_mask"][index],
            "epivec": self.epivec[index],
            "has_m6a": self.has_m6a[index],
            "label": self.labels[index]
        }
