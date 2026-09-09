import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def main():
    with open("data/bo/phase6_results.json", "r") as f:
        data = json.load(f)

    df = pd.DataFrame(data)

    summary = df.groupby(["strategy", "budget"]).agg({
        "sharpe_oos": ["mean", "std"],
        "regret": ["mean", "std"],
        "pbo": ["mean", "std"],
        "dsr": ["mean", "std"]
    }).reset_index()
    summary.columns = ['_'.join(col).strip() if col[1] else col[0] for col in summary.columns.values]
    
    print("=== Phase 6 Summary ===")
    print(summary.to_string(index=False))
    
    # 1. Beta tradeoff plot for NeuralBO
    neural_summary = summary[summary["strategy"].str.startswith("NeuralBO")].copy()
    neural_summary["beta"] = neural_summary["strategy"].apply(lambda x: float(x.split("_")[-1]))
    neural_summary = neural_summary.sort_values("beta")
    
    for budget in [20, 50]:
        b_data = neural_summary[neural_summary["budget"] == budget]
        if b_data.empty: continue
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Regret
        axes[0].errorbar(b_data["beta"], b_data["regret_mean"], yerr=b_data["regret_std"], marker='o', label="Regret", color='tab:blue', capsize=5)
        axes[0].set_ylabel("Mean Regret (lower is better)")
        axes[0].set_xlabel("Beta (Exploration)")
        axes[0].set_title(f"Regret vs Beta (N={budget})")
        axes[0].grid(True)
        
        # OOS Sharpe
        axes[1].errorbar(b_data["beta"], b_data["sharpe_oos_mean"], yerr=b_data["sharpe_oos_std"], marker='o', label="OOS Sharpe", color='tab:green', capsize=5)
        axes[1].set_ylabel("Mean OOS Sharpe (higher is better)")
        axes[1].set_xlabel("Beta (Exploration)")
        axes[1].set_title(f"OOS Sharpe vs Beta (N={budget})")
        axes[1].grid(True)
        
        # PBO
        axes[2].errorbar(b_data["beta"], b_data["pbo_mean"], yerr=b_data["pbo_std"], marker='o', label="PBO", color='tab:red', capsize=5)
        axes[2].set_ylabel("Mean PBO (lower is better)")
        axes[2].set_xlabel("Beta (Exploration)")
        axes[2].set_title(f"PBO vs Beta (N={budget})")
        axes[2].grid(True)
        
        plt.tight_layout()
        plt.savefig(f"data/bo/beta_tradeoff_N{budget}.png", dpi=300)
        
    # 2. DSR vs OOS Sharpe Plot
    plt.figure(figsize=(10, 8))
    strategies = summary['strategy'].unique()
    markers = {20: '^', 50: 'D'}
    colors = plt.cm.tab10(np.linspace(0, 1, len(strategies)))
    
    for i, strategy in enumerate(strategies):
        strat_data = summary[summary['strategy'] == strategy]
        for budget in [20, 50]:
            point = strat_data[strat_data['budget'] == budget]
            if not point.empty:
                plt.scatter(
                    point['dsr_mean'],
                    point['sharpe_oos_mean'],
                    label=f"{strategy} (N={budget})" if budget == 20 else "",
                    c=[colors[i]],
                    marker=markers[budget],
                    s=100
                )
                
    plt.title("Deflated Sharpe Ratio (DSR) vs. OOS Sharpe")
    plt.xlabel("Mean DSR (Selection-Bias Adjusted Confidence)")
    plt.ylabel("Mean OOS Sharpe (True Robustness)")
    plt.grid(True)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig("data/bo/dsr_oos_plot.png", dpi=300)

if __name__ == "__main__":
    main()
