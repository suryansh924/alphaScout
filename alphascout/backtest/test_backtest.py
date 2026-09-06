import numpy as np
import pandas as pd
import pytest

from alphascout.backtest.engine import run_backtest
from alphascout.backtest.metrics import ic, max_drawdown, sharpe
from alphascout.backtest.walkforward import generate_folds


@pytest.fixture
def dummy_data():
    np.random.seed(42)
    days = 1000
    tickers = 50
    returns = np.random.normal(0.0005, 0.02, (days, tickers))
    
    # Create a real signal: true forward return + noise
    # We delay signal by 1 in backtest, so signal[t] predicts returns[t+1]
    # Hence, signal[t] = returns[t+1] + noise
    signal = np.zeros_like(returns)
    signal[:-1] = returns[1:] + np.random.normal(0, 0.05, (days - 1, tickers))
    signal[-1] = np.random.normal(0, 0.05, tickers)
    
    # groups
    groups = np.random.randint(0, 5, (days, tickers))
    
    return signal, returns, groups

def test_deterministic_sharpe(dummy_data):
    signal, returns, groups = dummy_data
    
    config = {
        "winsorize_mad": 4.0,
        "truncate": 0.05,
        "decay": 2,
        "delay": 1,
        "costs_bps": 5.0
    }
    
    res1 = run_backtest(signal, returns, config, groups)
    res2 = run_backtest(signal, returns, config, groups)
    
    s1 = sharpe(res1["pnl"])
    s2 = sharpe(res2["pnl"])
    
    assert np.isclose(s1, s2), "Sharpe should be deterministic"
    assert s1 > 0, "Signal is positively correlated, Sharpe should be positive"

def test_canary_lookahead(dummy_data):
    """Canary test: use returns[t] as signal[t]. But delay=1, so we trade at t+1 based on return[t]. 
       Wait, lookahead means signal[t] uses return[t+1] but without delay, or signal[t] = returns[t+1] with delay=0. 
       Let's say we set delay=0."""
    _, returns, _ = dummy_data
    
    # deliberately lookahead: signal is exactly tomorrow's return
    signal = np.zeros_like(returns)
    signal[:-1] = returns[1:]
    
    config = {
        "delay": 1, # wait, if delay is 1, positions[t+1] = signal[t] = returns[t+1]. So we trade exactly with perfect foresight!
        "winsorize_mad": 0,
        "truncate": 0,
        "decay": 1,
        "costs_bps": 0.0
    }
    
    res = run_backtest(signal, returns, config)
    s = sharpe(res["pnl"])
    
    assert s > 10.0, f"Canary test failed! Lookahead Sharpe is only {s}"
    
def test_metrics(dummy_data):
    signal, returns, _ = dummy_data
    
    # ic tests
    forward_returns = np.zeros_like(returns)
    forward_returns[:-1] = returns[1:]
    
    ic_res = ic(signal, forward_returns)
    assert ic_res["ic_mean"] > 0
    
    pnl = np.array([1, -2, 3, -1, 5, -10, 2])
    md = max_drawdown(pnl)
    # cumsum: 1, -1, 2, 1, 6, -4, -2
    # runmax: 1, 1, 2, 2, 6, 6, 6
    # draw: 0, -2, 0, -1, 0, -10, -8
    # min: -10
    assert md == -10.0

def test_walkforward():
    dates = pd.date_range("2012-01-01", "2018-12-31")
    
    class DummyConfig:
        train_start = "2012-01-01"
        folds = [("2015-12-31", 2016), ("2016-12-31", 2017)]
        holdout_start = "2018-01-01"
        end = "2018-12-31"
        
    folds = list(generate_folds(dates, DummyConfig))
    
    assert len(folds) == 2
    f1_name, f1_tr, f1_te = folds[0]
    
    assert f1_name == "fold_1"
    # test f1_tr stops at 2015-12-31
    assert dates[f1_tr[-1]] == pd.Timestamp("2015-12-31")
    # test f1_te starts at 2016-01-01
    assert dates[f1_te[0]] == pd.Timestamp("2016-01-01")
