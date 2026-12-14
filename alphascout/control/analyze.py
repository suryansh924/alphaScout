"""Join the search traces to holdout results, test the pre-specified comparisons, plot.

This is the only module that opens `*.holdout.npz`.
Metric and comparison definitions are fixed in docs/ANALYSIS_PLAN.md.

    python -m alphascout.control.analyze --market us
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from alphascout import config
from alphascout.control import oracle, stats
from alphascout.control.search import BUDGET, UPLIFTS
from alphascout.grammar.hypotheses import ALL
from alphascout.robustness.deflate import compute_dsr, compute_pbo

RESULTS = config.DATA / "control" / "results"
BUDGETS = [10, 20, 50, 100]
DISCOVERY = 0.9
PAIRS = [("GP-BO", "Grid"), ("GP-BO", "Random"), ("Neural-BO", "Random"),
         ("Neural-BO", "GP-BO"), ("Robust-BO", "Neural-BO"),
         ("GP-BO", "Coarse-grid"), ("Coarse-grid", "Random")]
COLORS = {"Random": "#257de0", "Grid": "#f47230", "GP-BO": "#00b894",
          "Neural-BO": "#f2a600", "Robust-BO": "#ee7fac", "Coarse-grid": "#8b5cf6"}


def evaluate_runs(market: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (per-run-per-budget metrics, mean convergence curves, control diagnostics)."""
    traces = pd.read_parquet(oracle.OUT / market / "traces.parquet")
    runs, curves, diag = [], [], []
    for h in ALL:
        data = np.load(oracle.OUT / market / f"{h.id}.npz")
        train, folds, star = data["train"], data["folds"], int(data["planted"])
        hold = np.load(oracle.OUT / market / f"{h.id}.holdout.npz")["holdout"]
        base_is = oracle.planted_sharpe(train, 0.0)
        base_oos = oracle.planted_sharpe(hold, 0.0)
        mine = traces[traces["hypothesis_id"] == h.id]

        for uplift in UPLIFTS:
            c = oracle.solve_strength(train[star], uplift)
            is_sr = oracle.planted_sharpe(train, c)
            oos_sr = oracle.planted_sharpe(hold, c)
            fold_sr = oracle.planted_sharpe(folds, c)
            true_up = is_sr - base_is
            needle = (true_up >= DISCOVERY * true_up.max()) if uplift else None
            if uplift:
                diag.append({
                    "hypothesis_id": h.id, "uplift": uplift,
                    "discoverable_fraction": needle.mean(),
                    "planted_holdout_uplift": oos_sr[star] - base_oos[star],
                })

            for (strategy, seed), t in mine[mine["uplift"] == uplift].groupby(["strategy", "seed"]):
                seq = t.sort_values("step")["config"].to_numpy()
                seen = is_sr[seq]
                # Index of the best config seen so far, at every step.
                best_step = np.maximum.accumulate(
                    np.where(seen >= np.maximum.accumulate(seen), np.arange(len(seq)), 0))
                chosen = seq[best_step]
                found = needle[chosen] if uplift else np.zeros(len(seq), dtype=bool)
                steps = int(np.argmax(found)) + 1 if found.any() else BUDGET + 1

                curves.append(pd.DataFrame({
                    "uplift": uplift, "strategy": strategy, "step": np.arange(1, len(seq) + 1),
                    "found": found.astype(float) if uplift else np.nan,
                    "is": is_sr[chosen], "oos": oos_sr[chosen],
                }))
                for b in BUDGETS:
                    pick = chosen[b - 1]
                    runs.append({
                        "hypothesis_id": h.id, "uplift": uplift, "strategy": strategy,
                        "seed": seed, "budget": b,
                        "discovered": float(found[b - 1]) if uplift else np.nan,
                        "steps_to_discovery": float(min(steps, BUDGET)) if uplift else np.nan,
                        "sharpe_is": is_sr[pick], "sharpe_oos": oos_sr[pick],
                        "gap": is_sr[pick] - oos_sr[pick],
                        "captured_oos": oos_sr[pick] - base_oos[pick],
                        "regret": is_sr.max() - is_sr[pick],
                        "dsr": compute_dsr(is_sr[pick], is_sr[seq[:b]], int(data["n_days"])),
                        "pbo": compute_pbo(fold_sr[seq[:b]]),
                    })
    curves = (pd.concat(curves).groupby(["uplift", "strategy", "step"])[["found", "is", "oos"]]
              .mean().reset_index())
    return pd.DataFrame(runs), curves, pd.DataFrame(diag)


def comparisons(runs: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for budget in BUDGETS:
        for uplift in UPLIFTS:
            group = runs[(runs["budget"] == budget) & (runs["uplift"] == uplift)]
            metrics = ["sharpe_oos", "gap"] + (
                ["steps_to_discovery", "discovered", "captured_oos"] if uplift else [])
            for metric in metrics:
                parts.append(stats.compare(group, metric, PAIRS)
                             .assign(uplift=uplift, budget=budget))
    out = pd.concat(parts, ignore_index=True)
    # Steps-to-discovery does not depend on budget; keep it once.
    out = out[~((out["metric"] == "steps_to_discovery") & (out["budget"] != 50))].copy()
    out["primary"] = (out["budget"] == 50) & out["metric"].isin(["steps_to_discovery",
                                                                 "sharpe_oos"])
    out["p_holm"] = np.nan
    for idx in out[out["primary"]].groupby("metric").groups.values():
        out.loc[idx, "p_holm"] = stats.holm(out.loc[idx, "p"])
    return out


def plot(curves: pd.DataFrame, market: str) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), sharex=True)
    for col, uplift in enumerate(UPLIFTS):
        for row, (value, label) in enumerate([("found", "share of runs whose pick is the plant"),
                                              ("oos", "OOS Sharpe of current pick")]):
            ax = axes[row, col]
            for strategy, color in COLORS.items():
                s = curves[(curves["uplift"] == uplift) & (curves["strategy"] == strategy)]
                ax.plot(s["step"], s[value], color=color, lw=2, label=strategy)
            ax.grid(color="#e5e5e5", lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(label)
            if row == 1:
                ax.set_xlabel("experiments")
        axes[0, col].set_title(f"planted uplift +{uplift}" if uplift else "nothing planted")
        axes[0, col].set_ylim(0, 1)
    axes[0, 0].text(50, 0.5, "no plant to find", ha="center", color="#666666")
    low = min(a.get_ylim()[0] for a in axes[1])
    high = max(a.get_ylim()[1] for a in axes[1])
    for a in axes[1]:
        a.set_ylim(low, high)
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=6,
               frameon=False)
    fig.suptitle(f"{market.upper()}: convergence by strategy (30 hypotheses x 5 seeds)", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(RESULTS / f"{market}_convergence.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", choices=["nse", "us"], required=True)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)

    runs, curves, diag = evaluate_runs(args.market)
    runs.to_parquet(RESULTS / f"{args.market}_runs.parquet", index=False, compression="zstd")
    curves.to_csv(RESULTS / f"{args.market}_curves.csv", index=False, float_format="%.5f")

    summary = runs.drop(columns=["hypothesis_id", "seed"]).groupby(
        ["uplift", "budget", "strategy"]).mean().reset_index()
    summary.to_csv(RESULTS / f"{args.market}_summary.csv", index=False, float_format="%.4f")
    table = comparisons(runs)
    table.to_csv(RESULTS / f"{args.market}_comparisons.csv", index=False, float_format="%.5f")
    control = diag.groupby("uplift")[["discoverable_fraction", "planted_holdout_uplift"]].mean()
    control.to_csv(RESULTS / f"{args.market}_control.csv", float_format="%.4f")
    plot(curves, args.market)

    pd.set_option("display.width", 200)
    print(control)
    print(summary[summary["budget"] == 50].to_string(index=False, float_format="%.3f"))
    print(table[table["primary"]].to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
