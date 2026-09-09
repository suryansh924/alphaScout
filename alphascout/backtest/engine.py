import numpy as np

def winsorize(signal: np.ndarray, m: float = 4.0) -> np.ndarray:
    """Winsorize cross-sectionally at +/- m MAD."""
    if m <= 0:
        return signal
    median = np.nanmedian(signal, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(signal - median), axis=1, keepdims=True)
    
    mad = np.where(mad == 0, 1e-8, mad)
    lower = median - m * mad
    upper = median + m * mad
    
    return np.clip(signal, lower, upper)

def neutralize(signal: np.ndarray, groups: np.ndarray | None) -> np.ndarray:
    """Demean within group. Groups should be same shape as signal or 1D broadcastable.
       Groups can contain NaNs. We compute group means cross-sectionally.
    """
    if groups is None:
        return signal
        
    out = signal.copy()
    
    if np.all(groups == 1):
        mean = np.nanmean(signal, axis=1, keepdims=True)
        return signal - mean
        
    import pandas as pd
    
    rows, cols = signal.shape
    valid = ~np.isnan(signal) & ~(pd.isna(groups) if groups.dtype == object else np.isnan(groups))
    
    if not np.any(valid):
        return out
        
    sig_flat = signal[valid]
    grp_flat = groups[valid]
    row_idx = np.broadcast_to(np.arange(rows)[:, None], signal.shape)[valid]
    
    df = pd.DataFrame({'sig': sig_flat, 'row': row_idx, 'grp': grp_flat})
    df['sig_demean'] = df['sig'] - df.groupby(['row', 'grp'])['sig'].transform('mean')
    
    out[valid] = df['sig_demean'].values
    return out

def normalize(signal: np.ndarray) -> np.ndarray:
    """Cross-sectionally normalize so positions sum to 0 and gross exposure is 1."""
    mean = np.nanmean(signal, axis=1, keepdims=True)
    demeaned = signal - mean
    
    gross = np.nansum(np.abs(demeaned), axis=1, keepdims=True)
    gross = np.where(gross == 0, 1.0, gross)
    
    return demeaned / gross

def truncate(signal: np.ndarray, t: float) -> np.ndarray:
    """Clip any single position to +/- t of gross book, renormalise."""
    out = np.clip(signal, -t, t)
    return normalize(out)

def decay(signal: np.ndarray, d: int) -> np.ndarray:
    """Exponentially weighted average of the signal over d days."""
    if d <= 1:
        return signal
    import pandas as pd
    df = pd.DataFrame(signal)
    return df.ewm(alpha=1.0/d, adjust=False, ignore_na=True).mean().values

def apply_delay(signal: np.ndarray, delay_days: int) -> np.ndarray:
    """Shift positions forward by delay_days days. Always >= 1."""
    out = np.full_like(signal, np.nan)
    if delay_days < signal.shape[0]:
        out[delay_days:] = signal[:-delay_days]
    return out

def run_backtest(signal: np.ndarray, returns: np.ndarray, config: dict, groups: np.ndarray | None = None) -> dict:
    """Run backtest pipeline."""
    winsor_m = config.get("winsorize_mad", 4.0)
    trunc_t = config.get("truncate", 0.05)
    decay_d = config.get("decay", 1)
    delay_d = config.get("delay", 1)
    bps = config.get("costs_bps", 5.0)
    
    assert delay_d >= 1, "Delay must be >= 1 to prevent lookahead"
    
    s = winsorize(signal, winsor_m)
    s = neutralize(s, groups)
    s = normalize(s)
    
    if trunc_t > 0:
        s = truncate(s, trunc_t)
        
    s = decay(s, decay_d)
    positions = apply_delay(s, delay_d)
    
    pnl_matrix = positions * returns
    pnl_daily = np.nansum(pnl_matrix, axis=1)
    
    pos_filled = np.nan_to_num(positions)
    pos_diff = np.diff(pos_filled, axis=0)
    turnover_daily = np.sum(np.abs(pos_diff), axis=1) / 2.0
    turnover_daily = np.insert(turnover_daily, 0, 0.0)
    
    costs_daily = turnover_daily * (bps / 10000.0)
    pnl_net = pnl_daily - costs_daily
    
    return {
        "pnl": pnl_net,
        "pnl_gross": pnl_daily,
        "positions": positions,
        "turnover": turnover_daily,
        "costs": costs_daily,
        "raw_signal": signal
    }
