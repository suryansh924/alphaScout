import pandas as pd
import numpy as np
from typing import List, Tuple
from sklearn.model_selection import GroupKFold, KFold
import torch
from torch.utils.data import Dataset
import json

class SurrogateDataset(Dataset):
    def __init__(self, df: pd.DataFrame, features_list: list, target_col="sharpe_full"):
        self.df = df.reset_index(drop=True)
        self.features_list = features_list
        self.target_col = target_col
        self.targets = torch.tensor(self.df[target_col].values, dtype=torch.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        return self.features_list[idx], self.targets[idx]


def load_benchmark(path="data/bench/bench_v2.parquet") -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "sharpe_holdout" in df.columns:
        raise ValueError("Holdout data detected in bench parquet. Remove it to prevent leakage.")
    return df


def get_splits(df: pd.DataFrame, regime: str, seed: int = 42, n_splits: int = 5) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Returns a list of (train_idx, val_idx) for the specified evaluation regime.
    
    Regimes:
    - config_interpolation: KFold, mixing configs of same hypothesis.
    - hypothesis_cold_start: GroupKFold by hypothesis_id.
    - family_cold_start: GroupKFold by family.
    """
    if regime == "config_interpolation":
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return list(kf.split(df))
        
    elif regime == "hypothesis_cold_start":
        gkf = GroupKFold(n_splits=n_splits)
        return list(gkf.split(df, groups=df["hypothesis_id"]))
        
    elif regime == "family_cold_start":
        n_families = df["family"].nunique()
        splits = min(n_splits, n_families)
        gkf = GroupKFold(n_splits=splits)
        return list(gkf.split(df, groups=df["family"]))
        
    else:
        raise ValueError(f"Unknown regime: {regime}")
