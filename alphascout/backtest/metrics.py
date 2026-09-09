import numpy as np
import scipy.stats
import pandas as pd

def sharpe(pnl: np.ndarray, ann_factor: float = 252.0) -> float:
    """Mean / std * sqrt(252)."""
    if len(pnl) == 0:
        return np.nan
    std = np.std(pnl)
    if std == 0:
        return 0.0
    return float(np.mean(pnl) / std * np.sqrt(ann_factor))

def ic(signal: np.ndarray, forward_returns: np.ndarray) -> dict:
    """Cross-sectional Spearman correlation between signal and forward return.
       forward_returns[t] should be returns[t+1] (the return realized from t to t+1).
    """
    # Filter to intersection first so ranks are computed only over joint valid universe
    valid = ~np.isnan(signal) & ~np.isnan(forward_returns)
    s = np.where(valid, signal, np.nan)
    r = np.where(valid, forward_returns, np.nan)
    
    # Vectorized rank using pandas (which is implemented efficiently in C)
    rx = pd.DataFrame(s).rank(axis=1).values
    ry = pd.DataFrame(r).rank(axis=1).values
    
    # Vectorized pearson correlation on the ranks
    rx = rx - np.nanmean(rx, axis=1, keepdims=True)
    ry = ry - np.nanmean(ry, axis=1, keepdims=True)
    
    cov = np.nansum(rx * ry, axis=1)
    var_x = np.nansum(rx**2, axis=1)
    var_y = np.nansum(ry**2, axis=1)
    
    denom = np.sqrt(var_x * var_y)
    ics_arr = np.divide(cov, denom, out=np.full_like(cov, np.nan), where=denom!=0)
    
    valid = ~np.isnan(ics_arr)
    if not np.any(valid):
        return {"ic_mean": np.nan, "ic_ir": np.nan}
        
    ics_arr = ics_arr[valid]
    ic_mean = np.mean(ics_arr)
    ic_std = np.std(ics_arr)
    ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
    
    return {"ic_mean": float(ic_mean), "ic_ir": float(ic_ir)}

def max_drawdown(pnl: np.ndarray) -> float:
    """Max drawdown of cumulative pnl."""
    if len(pnl) == 0:
        return 0.0
    cum_pnl = np.cumsum(pnl)
    running_max = np.maximum.accumulate(cum_pnl)
    drawdown = cum_pnl - running_max
    return float(np.min(drawdown))

def hit_rate(pnl: np.ndarray) -> float:
    """Fraction of days with positive PnL."""
    valid_pnl = pnl[~np.isnan(pnl)]
    if len(valid_pnl) == 0:
        return 0.0
    return float(np.sum(valid_pnl > 0) / len(valid_pnl))

def turnover_mean(turnover: np.ndarray) -> float:
    """Mean daily turnover as a fraction of gross book."""
    valid = turnover[~np.isnan(turnover)]
    if len(valid) == 0:
        return 0.0
    return float(np.mean(valid))
