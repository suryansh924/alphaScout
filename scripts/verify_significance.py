import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, bootstrap

def holm_bonferroni(p_values, alpha=0.05):
    """Simple Holm-Bonferroni implementation without statsmodels."""
    n = len(p_values)
    sorted_indices = np.argsort(p_values)
    adjusted_p = np.zeros(n)
    
    running_max = 0
    for i, idx in enumerate(sorted_indices):
        multiplier = n - i
        adj = p_values[idx] * multiplier
        running_max = max(running_max, adj)
        adjusted_p[idx] = min(running_max, 1.0)
        
    reject = adjusted_p < alpha
    return reject, adjusted_p

def main():
    with open("data/bo/phase6_results.json", "r") as f:
        data = json.load(f)

    df = pd.DataFrame(data)
    df = df[df["budget"] == 50]
    
    df_pivot = df.pivot(index=["seed", "hypothesis_id"], columns="strategy", values="pbo").dropna()
    
    base_strategy = "NeuralBO_beta_0.0"
    if base_strategy not in df_pivot.columns:
        print(f"Base strategy {base_strategy} not found.")
        return
        
    betas = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    results = []
    
    for beta in betas:
        target_strategy = f"NeuralBO_beta_{beta}"
        if target_strategy not in df_pivot.columns:
            continue
            
        pbo_base = df_pivot[base_strategy].values
        pbo_target = df_pivot[target_strategy].values
        diff = pbo_base - pbo_target
        
        if np.all(diff == 0):
            continue
            
        res = wilcoxon(pbo_base, pbo_target, alternative="greater", zero_method="zsplit")
        mean_diff = np.mean(diff)
        
        bs_res = bootstrap((diff,), np.mean, confidence_level=0.95, method='BCa')
        ci_low, ci_high = bs_res.confidence_interval
        
        results.append({
            "beta": beta,
            "mean_diff": mean_diff,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "p_raw": res.pvalue
        })
        
    if results:
        p_raw_list = [r["p_raw"] for r in results]
        reject, p_holm = holm_bonferroni(p_raw_list, alpha=0.05)
        
        print(f"{'Beta':<5} | {'Mean Diff':<10} | {'95% CI':<20} | {'p (raw)':<10} | {'p (Holm)':<10} | {'Sig?':<5}")
        print("-" * 75)
        for i, r in enumerate(results):
            sig_str = "Yes" if reject[i] else "No"
            print(f"{r['beta']:<5.2f} | {r['mean_diff']:<+10.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {r['p_raw']:<10.4f} | {p_holm[i]:<10.4f} | {sig_str}")

if __name__ == "__main__":
    main()
