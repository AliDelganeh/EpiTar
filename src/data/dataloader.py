import ast
import numpy as np
from sklearn.model_selection import (GroupShuffleSplit, train_test_split)
from torch.utils.data import DataLoader
from src.data.dataclass import BioDataset

def parse_epivec(x):
    if isinstance(x, str):
        x = x.strip()
        if x.startswith("[") and "," not in x:
            return np.fromstring(x.strip("[]"), sep=" ", dtype=np.float32)

        return np.asarray( ast.literal_eval(x), dtype=np.float32)
    return np.asarray(x, dtype=np.float32)

def build_data(mrna_tokenizer, mirna_tokenizer, split_type=None, df=None, 
                train_df=None, val_df=None, test_df=None, seed=None, batch_size=None,
                for_optuna=False, split_data=True, for_ig=False):
    """
    Build train, validation, and test DataLoaders.
    split_data=True: split data automatic, False: use predefined train_df, val_df, test_df 
    split_type = ["random_split", "groupshuffle_split"]
    Args:
        for_optuna :  build dataset for Optuna
    """

    if split_data:
        if seed is None:
            seed = 42

        if df is None:
            raise ValueError("df not provided")
        
        df = df.copy()
        df["epivec"] = df["epivec"].apply(parse_epivec)
        if split_type == "random_split":
            train_df, val_test_df = train_test_split(
                df, test_size=0.3, random_state=seed, stratify=df["label"]
            )

            val_df, test_df = train_test_split(
                val_test_df, test_size=0.5, random_state=seed, stratify=val_test_df["label"]
            )

        elif split_type == "groupshuffle_split":
            gss_train = GroupShuffleSplit(n_splits=10, test_size=0.3, random_state=seed)
            
            for train_idx, val_idx in gss_train.split(df, df["label"], groups=df["miRNA Seq (3'-->5')"]): 
                if ( (len(df.iloc[train_idx]["label"].unique()) > 1) and (len(df.iloc[val_idx]["label"].unique()) > 1) ):
                    train_df = df.iloc[train_idx].reset_index(drop=True)
                    val_test_df = df.iloc[val_idx].reset_index(drop=True)
                    break
                
                else:
                    raise RuntimeError("No valid train/val-test split found — check label distribution.")


            gss_val = GroupShuffleSplit(n_splits=10, test_size=0.5, random_state=seed)
            for val_idx, test_idx in gss_val.split(val_test_df, val_test_df["label"], groups=val_test_df["miRNA Seq (3'-->5')"]):
                if ( (len(val_test_df.iloc[val_idx]["label"].unique() > 1)) and (len(val_test_df.iloc[test_idx]["label"].unique()>1)) ):
                    val_df = val_test_df.iloc[val_idx].reset_index(drop=True)
                    test_df = val_test_df.iloc[test_idx].reset_index(drop=True)
                    break
                else:
                    raise RuntimeError("No valid train/val-test split found — check label distribution.")


        # else:
        #     train_dataset = BioDataset(train_df, mrna_tokenizer, mirna_tokenizer)
        #     val_dataset = BioDataset(val_df, mrna_tokenizer, mirna_tokenizer)
        #     test_dataset = BioDataset(test_df, mrna_tokenizer, mirna_tokenizer)

        #     train_loader = DataLoader(
        #         train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True
        #     )
        #     val_loader = DataLoader(
        #         val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True
        #     )
        #     test_loader = DataLoader(
        #         test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True
        #     )

    #predefine split
    else:
        if for_ig:
            df = df.copy()
            df["epivec"] = df["epivec"].apply(parse_epivec)
            test_dataset = BioDataset(df, mrna_tokenizer, mirna_tokenizer)
            test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
            return test_loader
        
        else:
            if train_df is None or val_df is None or test_df is None:
                raise ValueError("train_df, val_df and test_df must be provided.")
            
            train_df = train_df.copy()
            val_df = val_df.copy()
            test_df = test_df.copy()

            for df in [train_df, val_df, test_df]:
                df["epivec"] = df["epivec"].apply(parse_epivec)


    train_dataset = BioDataset(train_df, mrna_tokenizer, mirna_tokenizer)
    val_dataset = BioDataset(val_df, mrna_tokenizer, mirna_tokenizer)
    test_dataset = BioDataset(test_df, mrna_tokenizer, mirna_tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    if for_optuna:
        return train_loader, val_loader

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True
    )
    return train_loader, val_loader, test_loader
