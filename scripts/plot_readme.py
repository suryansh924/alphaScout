"""The one chart at the top of the README, in a light and a dark version.

    python scripts/plot_readme.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UPLIFT = 2.0
ROWS = [("w0.00", "No trail\n(one lucky config)"), ("w0.10", "Faint trail"),
        ("w0.25", "Clear trail"), ("w0.50", "Wide trail"),
        ("current", "Realistic\n(planted in returns)")]
THEMES = {
    "light": {"ink": "#191919", "muted": "#666666", "gp": "#257de0", "random": "#b4b4ae"},
    "dark": {"ink": "#efefef", "muted": "#9c9c9c", "gp": "#338ced", "random": "#6b6b66"},
}


def main() -> None:
    table = pd.read_csv(ROOT / "data" / "control" / "results" / "phase2_us_summary.csv")
    table = table[table["uplift"] == UPLIFT].set_index(["world", "strategy"])["steps_to_discovery"]
    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
                         "svg.fonttype": "path", "svg.hashsalt": "alphascout"})
    for name, c in THEMES.items():
        fig, ax = plt.subplots(figsize=(9, 4.6))
        for i, (world, _) in enumerate(ROWS):
            y = i + (0.35 if world == "current" else 0)
            for offset, strategy, color in [(-0.19, "GP-BO", c["gp"]),
                                            (0.19, "Random", c["random"])]:
                value = table[world, strategy]
                ax.barh(y + offset, value, height=0.34, color=color,
                        label=("Bayesian optimisation" if strategy == "GP-BO"
                               else "Random search") if i == 0 else None)
                ax.text(value + 1.2, y + offset, f"{value:.0f}", va="center", fontsize=10,
                        color=c["ink"] if strategy == "GP-BO" else c["muted"])
        ax.set_yticks([i + (0.35 if w == "current" else 0) for i, (w, _) in enumerate(ROWS)],
                      [label for _, label in ROWS], color=c["ink"], fontsize=10.5)
        ax.invert_yaxis()
        ax.set_xlim(0, 106)
        ax.set_xticks([])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.axhline(3.68, color=c["muted"], lw=0.6, ls=(0, (2, 4)))
        fig.text(0.02, 0.955, "Experiments needed to find a planted edge (fewer is better)",
                 color=c["ink"], fontsize=13.5, fontweight="bold")
        ax.legend(loc="lower left", bbox_to_anchor=(-0.24, 1.0), ncol=2, frameon=False,
                  labelcolor=c["ink"], fontsize=10.5, handlelength=1.2)
        fig.text(0.02, 0.015, f"+{UPLIFT:.0f} Sharpe edge, US training data, mean of 30 "
                 "hypotheses × 5 seeds, capped at 100.", color=c["muted"], fontsize=9)
        fig.subplots_adjust(left=0.21, right=0.98, top=0.82, bottom=0.07)
        fig.savefig(ROOT / "docs" / "img" / f"edge_shape_{name}.svg", transparent=True,
                    metadata={"Date": None})
        fig.savefig(ROOT / "docs" / "img" / f"edge_shape_{name}.png", dpi=110,
                    facecolor="#ffffff" if name == "light" else "#0d1117")
        plt.close(fig)


if __name__ == "__main__":
    main()
