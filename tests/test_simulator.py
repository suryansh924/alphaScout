import pytest
import pandas as pd
from alphascout.bo.simulator import Oracle, SearchEnvironment

def test_simulator_hides_labels():
    df = pd.DataFrame({
        "config_hash": ["A", "B", "C"],
        "hypothesis_id": ["H1", "H1", "H2"],
        "sharpe_full": [1.0, 2.0, 3.0],
        "sharpe_fold_1": [0.9, 1.9, 2.9],
        "ic_mean": [0.1, 0.2, 0.3],
        "param1": [10, 20, 30]
    })
    
    oracle = Oracle(df)
    env = SearchEnvironment(oracle, "H1", budget=1)
    
    cand = env.candidate_space
    assert "sharpe_full" not in cand.columns
    assert "sharpe_fold_1" not in cand.columns
    assert "ic_mean" not in cand.columns
    assert "config_hash" in cand.columns
    assert "param1" in cand.columns
    
    assert env.get_regret() == float("inf")
    
    val = env.evaluate("A")
    assert val == 1.0
    assert env.is_done()
    
    with pytest.raises(RuntimeError):
        env.evaluate("B")
        
    assert env.get_regret() == 1.0 # True max for H1 is 2.0, we found 1.0

def test_simulator_invalid_candidate():
    df = pd.DataFrame({
        "config_hash": ["A", "B"],
        "hypothesis_id": ["H1", "H2"],
        "sharpe_full": [1.0, 2.0]
    })
    
    oracle = Oracle(df)
    env = SearchEnvironment(oracle, "H1", budget=2)
    
    with pytest.raises(ValueError):
        env.evaluate("B")
