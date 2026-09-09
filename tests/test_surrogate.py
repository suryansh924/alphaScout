import pytest
import pandas as pd
from alphascout.surrogate.dataset import load_benchmark, get_splits

def test_no_holdout_leakage():
    # If a file has sharpe_holdout, load_benchmark should raise ValueError
    df_fake = pd.DataFrame({"sharpe_holdout": [1.0], "sharpe_full": [1.0]})
    df_fake.to_parquet("test_leakage.parquet")
    
    with pytest.raises(ValueError, match="Holdout data detected"):
        load_benchmark("test_leakage.parquet")
        
    import os
    os.remove("test_leakage.parquet")

def test_split_regimes():
    # Create mock data
    df = pd.DataFrame({
        "hypothesis_id": ["h1", "h1", "h2", "h2", "h3", "h3", "h4", "h4"],
        "family": ["f1", "f1", "f1", "f1", "f2", "f2", "f2", "f2"],
        "sharpe_full": [1, 2, 3, 4, 5, 6, 7, 8]
    })
    
    # 1. config_interpolation
    splits = get_splits(df, "config_interpolation", n_splits=2)
    assert len(splits) == 2
    for train, val in splits:
        assert len(set(train).intersection(set(val))) == 0
        
    # 2. hypothesis_cold_start
    splits = get_splits(df, "hypothesis_cold_start", n_splits=2)
    for train, val in splits:
        train_hyps = set(df.iloc[train]["hypothesis_id"])
        val_hyps = set(df.iloc[val]["hypothesis_id"])
        assert len(train_hyps.intersection(val_hyps)) == 0
        
    # 3. family_cold_start
    splits = get_splits(df, "family_cold_start", n_splits=2)
    for train, val in splits:
        train_fams = set(df.iloc[train]["family"])
        val_fams = set(df.iloc[val]["family"])
        assert len(train_fams.intersection(val_fams)) == 0
