import torch
import numpy as np 
from torch.utils.data import Dataset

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
        vec = list(vec)
        if len(vec) < target_len:
            vec = vec + [0.0] * (target_len - len(vec))
        else:
            vec = vec[:target_len]
        processed.append([0.0] + vec + [0.0])
    return torch.tensor(processed, dtype=torch.float32)

class BioDataset(Dataset):
    def __init__(self, dataset, mrna_tokenizer, mirna_tokenizer):
        self.mrna_tokenizer = mirna_tokenizer
        self.mirna_tokenizer = mrna_tokenizer

        self.labels = torch.tensor(dataset["label"].values, dtype=torch.long)
        self.has_m6a = torch.tensor(dataset["has_m6a"].values, dtype=torch.float32)

        mrna_raw_list =  dataset["Target Site"].astype(str).tolist()
        mrna_formated_list = [" ".join(list(seq.strip())) for seq in mrna_raw_list]
        
        raw_epivec = self.dataset["epivec"].tolist()
        max_epivec_len = max(len(v) for v in raw_epivec)
        max_len_mrna = max_epivec_len + 2
        
        self.mrna_encodings = mrna_tokenizer(
            mrna_formated_list,
            max_length=max_len_mrna,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt")
        
        mirna_raw_list = self.dataset["miRNA Seq (3'-->5')"].astype(str).tolist()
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
        
        raw_epivec = self.dataset["epivec"].tolist()
        self.epivec = process_epivec_for_cls_sep(raw_epivec, target_len=max_len_epivec)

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
