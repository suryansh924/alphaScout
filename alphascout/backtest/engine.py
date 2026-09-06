import numpy as np


def winsorize(signal: np.ndarray, m: float = 4.0) -> np.ndarray:
    """Winsorize cross-sectionally at +/- m MAD."""
    if m <= 0:
        return signal
    median = np.nanmedian(signal, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(signal - median), axis=1, keepdims=True)
    
    # Avoid division by zero or NaN issues if MAD is 0
    # But actually we just clip:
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
    
    # Iterate through each row (day) since groups might change over time, or just vectorise
    # If groups is same shape:
    rows, cols = signal.shape
    for i in range(rows):
        row_sig = signal[i]
        row_grp = groups[i]
        valid = ~np.isnan(row_sig) & ~np.isnan(row_grp)
        
        if not np.any(valid):
            continue
            
        # Unique valid groups
        ug = np.unique(row_grp[valid])
        for g in ug:
            mask = valid & (row_grp == g)
            out[i, mask] -= np.mean(row_sig[mask])
            
    return out

def normalize(signal: np.ndarray) -> np.ndarray:
    """Cross-sectionally normalize so positions sum to 0 and gross exposure is 1."""
    # demean first
    mean = np.nanmean(signal, axis=1, keepdims=True)
    demeaned = signal - mean
    
    # sum of absolute values
    gross = np.nansum(np.abs(demeaned), axis=1, keepdims=True)
    gross = np.where(gross == 0, 1.0, gross) # avoid div by zero
    
    return demeaned / gross

def truncate(signal: np.ndarray, t: float) -> np.ndarray:
    """Clip any single position to +/- t of gross book, renormalise."""
    out = np.clip(signal, -t, t)
    # Re-normalize to ensure gross exposure is 1
    # Is it demeaned again? Usually truncation just scales or clips, but to maintain sum=0 we might need to demean and normalize iteratively or just once.
    # The spec says "clip single position to +/- t of gross book, renormalise"
    return normalize(out)

def decay(signal: np.ndarray, d: int) -> np.ndarray:
    """Exponentially weighted average of the signal over d days."""
    if d <= 1:
        return signal
    
    alpha = 1.0 / d
    out = np.zeros_like(signal)
    
    # Handle NaN initialization:
    # First valid observation for each column starts the EMA
    # We can do this efficiently using pandas, but spec says no pandas in loops.
    # We'll use a simple loop over days.
    
    prev = np.zeros(signal.shape[1])
    has_prev = np.zeros(signal.shape[1], dtype=bool)
    
    for i in range(signal.shape[0]):
        row = signal[i]
        valid = ~np.isnan(row)
        
        # update where valid
        update_mask = valid & has_prev
        prev[update_mask] = (1 - alpha) * prev[update_mask] + alpha * row[update_mask]
        
        # initialize where valid but no prev
        init_mask = valid & ~has_prev
        prev[init_mask] = row[init_mask]
        has_prev[init_mask] = True
        
        # for invalid, output NaN or continue EMA without update? Usually EMA of signal implies missing values are just skipped or decay towards 0.
        # Assuming missing data decays towards 0 or stays NaN. We will keep NaN.
        out[i] = np.where(has_prev, prev, np.nan)
        out[i, ~valid] = np.nan # if current is nan, output nan
        
    return out

def apply_delay(signal: np.ndarray, delay_days: int) -> np.ndarray:
    """Shift positions forward by delay_days days. Always >= 1."""
    out = np.full_like(signal, np.nan)
    if delay_days < signal.shape[0]:
        out[delay_days:] = signal[:-delay_days]
    return out

def run_backtest(signal: np.ndarray, returns: np.ndarray, config: dict, groups: np.ndarray | None = None) -> dict:
    """
    Run backtest pipeline.
    config keys:
    - winsorize_mad: float (default 4.0)
    - neutralize: str ('none', 'sector', 'subindustry', 'market') - but we expect `groups` to be passed accordingly
    - truncate: float (e.g. 0.05)
    - decay: int (e.g. 1, 2, 4)
    - delay: int (e.g. 1)
    - costs_bps: float (e.g. 5.0)
    """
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
    
    # PnL: position_{t-1} * return_t -> wait, apply_delay already shifted positions.
    # So if delay is 1, positions[t] is signal[t-1].
    # Therefore, pnl at t is positions[t] * returns[t]
    
    pnl_matrix = positions * returns
    pnl_daily = np.nansum(pnl_matrix, axis=1)
    
    # Turnover: sum(|pos_t - pos_{t-1}|) / 2
    # pos_t and pos_{t-1} need to be compared. If a stock goes to NaN, it's 0 position.
    pos_filled = np.nan_to_num(positions)
    pos_diff = np.diff(pos_filled, axis=0)
    turnover_daily = np.sum(np.abs(pos_diff), axis=1) / 2.0
    # prepend 0 for the first day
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
