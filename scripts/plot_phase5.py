import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def main():
    with open("data/bo/results.json", "r") as f:
        data = json.load(f)

    df = pd.DataFrame(data)

    # 1. Summary Statistics (Mean +/- Std)
    summary = df.groupby(["strategy", "budget"]).agg({
        "sharpe_oos": ["mean", "std"],
        "regret": ["mean", "std"],
        "efficiency_honesty_gap": ["mean", "std"]
    }).reset_index()
    
    # Flatten multi-level columns
    summary.columns = ['_'.join(col).strip() if col[1] else col[0] for col in summary.columns.values]

    os.makedirs("data/bo", exist_ok=True)
    
    print("=== Validation Pass: BO Simulation Summary ===\n")
    print(summary.to_string(index=False))
    summary.to_csv("data/bo/summary_stats.csv", index=False)
    
    # 2. Pareto Plot: Regret vs Efficiency-Honesty Gap
    plt.figure(figsize=(10, 8))
    
    strategies = summary['strategy'].unique()
    budgets = summary['budget'].unique()
    
    markers = {5: 'o', 10: 's', 20: '^', 50: 'D'}
    colors = plt.cm.tab10(np.linspace(0, 1, len(strategies)))
    
    for i, strategy in enumerate(strategies):
        strat_data = summary[summary['strategy'] == strategy]
        for budget in budgets:
            point = strat_data[strat_data['budget'] == budget]
            if not point.empty:
                plt.scatter(
                    point['efficiency_honesty_gap_mean'],
                    point['regret_mean'],
                    label=f"{strategy} (N={budget})" if budget == 5 else "",
                    c=[colors[i]],
                    marker=markers[budget],
                    s=100,
                    alpha=0.8
                )
    
    plt.title("Pareto Front: Regret vs. Honesty Gap (IS - OOS)")
    plt.xlabel("Mean Efficiency-Honesty Gap (Lower is less overfit)")
    plt.ylabel("Mean Regret (Lower is better search)")
    plt.grid(True, linestyle="--", alpha=0.6)
    
    # Create legend manually
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], color='w', label=f'Budget {b}', 
                              markerfacecolor='k', markersize=10, marker=m) 
                       for b, m in markers.items()]
    legend_elements.extend([Line2D([0], [0], color=colors[i], lw=4, label=s) 
                            for i, s in enumerate(strategies)])
    
    plt.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig("data/bo/pareto_plot.png", dpi=300, bbox_inches="tight")
    print("\nSaved Pareto plot to data/bo/pareto_plot.png")

if __name__ == "__main__":
    main()
