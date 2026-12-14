import numpy as np
import pandas as pd
from itertools import combinations
from scipy.stats import norm

def compute_pbo(fold_sharpes_matrix: np.ndarray) -> float:
    """
    Computes Probability of Backtest Overfitting (PBO).
    fold_sharpes_matrix: shape (N_configs, S_folds)
    Returns the probability that the IS-optimal config is in the bottom 50% OOS.
    """
    N, S = fold_sharpes_matrix.shape
    assert S >= 2, f"Need at least 2 folds, got {S}"
    
    # Half the folds in-sample, the rest out (6 folds -> 20 splits, 7 -> 35).
    fold_indices = list(range(S))
    is_combinations = list(combinations(fold_indices, S // 2))
    
    overfit_count = 0
    
    for is_folds in is_combinations:
        is_folds = list(is_folds)
        oos_folds = [i for i in fold_indices if i not in is_folds]
        
        # Compute mean IS Sharpe for all configs
        is_sharpes = fold_sharpes_matrix[:, is_folds].mean(axis=1)
        oos_sharpes = fold_sharpes_matrix[:, oos_folds].mean(axis=1)
        
        # Select best config in-sample
        best_idx = np.argmax(is_sharpes)
        
        # Rank of the selected config's OOS performance (0 = worst, N-1 = best)
        # We want to know if it falls in the bottom 50%.
        # np.argsort(np.argsort) gives the rank.
        oos_ranks = np.argsort(np.argsort(oos_sharpes))
        best_oos_rank = oos_ranks[best_idx]
        
        # If rank < N/2, it underperformed the median
        if best_oos_rank < N / 2.0:
            overfit_count += 1
            
    return overfit_count / len(is_combinations)

def expected_max_sharpe(sharpes: np.ndarray) -> float:
    """
    Approximates the Expected Maximum Sharpe Ratio given a sample of Sharpes.
    Uses the Bailey & Lopez de Prado (2014) approximation for independent trials.
    """
    N = len(sharpes)
    if N <= 1:
        return sharpes[0] if N == 1 else 0.0
        
    mu = np.mean(sharpes)
    sigma = np.std(sharpes)
    
    # Euler-Mascheroni constant
    gamma = 0.5772156649
    
    # Approximation of the expected maximum of N normal variables
    # E[max] approx mu + sigma * ( (1-gamma) * Z_inv(1 - 1/N) + gamma * Z_inv(1 - 1/(N*e)) )
    # A simpler and widely used bound is mu + sigma * sqrt(2 * ln(N))
    # We will use the simple approximation for robustness if scipy norm ppf acts up for very large N.
    # But N is at most ~200 here, so norm.ppf is fine.
    
    z1 = norm.ppf(1 - 1.0 / N)
    z2 = norm.ppf(1 - 1.0 / (N * np.e))
    
    expected_max = mu + sigma * ((1 - gamma) * z1 + gamma * z2)
    return expected_max

def compute_dsr(best_sharpe: float, sharpes: np.ndarray, n_days: int) -> float:
    """
    Computes Deflated Sharpe Ratio (DSR) using Bailey & Lopez de Prado (2014).
    best_sharpe: The selected IS Sharpe.
    sharpes: Array of all evaluated IS Sharpes.
    n_days: Number of days in the backtest.
    """
    N = len(sharpes)
    if N <= 1:
        # No deflation if only 1 config evaluated
        SR0 = 0.0
    else:
        SR0 = expected_max_sharpe(sharpes)
        
    # Variance of the Sharpe ratio estimator
    # Var(SR) approx (1 + 0.5 * SR^2) / (T - 1)
    # Using annualized best_sharpe, we need to adjust for daily.
    # The benchmark saves annualized sharpes. 
    # For DSR formula, we usually use the daily SR, but if we use annualized SR, 
    # we need to be careful with the sqrt(252) factor.
    # Let's assume best_sharpe is annualized.
    # Daily SR = best_sharpe / sqrt(252).
    daily_sr = best_sharpe / np.sqrt(252)
    daily_sr0 = SR0 / np.sqrt(252)
    
    var_sr = (1 + 0.5 * daily_sr**2) / (n_days - 1)
    std_sr = np.sqrt(var_sr)
    
    if std_sr == 0:
        return 0.0
        
    Z = (daily_sr - daily_sr0) / std_sr
    dsr = norm.cdf(Z)
    return dsr
