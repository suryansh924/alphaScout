import numpy as np
import scipy.stats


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
    days = signal.shape[0]
    ics = []
    
    for i in range(days):
        s = signal[i]
        r = forward_returns[i]
        valid = ~np.isnan(s) & ~np.isnan(r)
        
        if np.sum(valid) > 2:
            try:
                corr, _ = scipy.stats.spearmanr(s[valid], r[valid])
                if not np.isnan(corr):
                    ics.append(corr)
            except Exception:
                pass
                
    if not ics:
        return {"ic_mean": np.nan, "ic_ir": np.nan}
        
    ics_arr = np.array(ics)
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
