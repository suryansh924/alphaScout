from collections.abc import Iterator

import numpy as np
import pandas as pd


def generate_folds(dates: pd.DatetimeIndex, config) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yields (fold_name, train_idx, test_idx).
    
    config should have:
    - train_start: str (e.g. '2012-01-01')
    - folds: list[tuple[str, int]] (e.g. [('2015-12-31', 2016), ...])
    """
    train_start = pd.Timestamp(config.train_start)
    
    for i, (train_end_str, test_year) in enumerate(config.folds):
        train_end = pd.Timestamp(train_end_str)
        test_start = pd.Timestamp(f"{test_year}-01-01")
        test_end = pd.Timestamp(f"{test_year}-12-31")
        
        train_mask = (dates >= train_start) & (dates <= train_end)
        test_mask = (dates >= test_start) & (dates <= test_end)
        
        train_idx = np.where(train_mask)[0]
        test_idx = np.where(test_mask)[0]
        
        yield f"fold_{i+1}", train_idx, test_idx

def get_holdout_mask(dates: pd.DatetimeIndex, config) -> np.ndarray:
    """Returns boolean mask for the holdout period."""
    holdout_start = pd.Timestamp(config.holdout_start)
    end = pd.Timestamp(config.end)
    return (dates >= holdout_start) & (dates <= end)
