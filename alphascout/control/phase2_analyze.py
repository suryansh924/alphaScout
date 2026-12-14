"""Phase 2 metrics, the pre-specified tests, and figures (ANALYSIS_PLAN.md).

Reads the US holdout moments only, for the secondary OOS metric of the baselines.
No NSE file is opened.

    python -m alphascout.control.phase2_analyze
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from alphascout.control import discovery, oracle, phase2, stats
from alphascout.grammar.hypotheses import ALL

RESULTS = oracle.OUT / "results"
WORLDS = [phase2.world_name(w) for w in phase2.WIDTHS] + ["current"]
LABELS = {"w0.00": "needle (w=0)", "w0.10": "small (0.10)", "w0.25": "medium (0.25)",
          "w0.50": "large (0.50)", "current": "current"}
BASELINES = ["TPE", "SMAC", "NEI-BO", "EI-BO"]
COLORS = {"Random": "#257de0", "GP-BO": "#00b894", "Coarse-grid": "#8b5cf6", "TPE": "#f47230",
          "SMAC": "#f2a600", "NEI-BO": "#b91c1c", "EI-BO": "#6b7280"}
AT = 50


def primary_family() -> list[tuple[str, float, str, str]]:
    """(world, uplift, a, b): the 16 comparisons of the plan (amendment 1 dropped HEBO)."""
    sweep = [(phase2.world_name(w), u, "GP-BO", "Random")
             for w in phase2.WIDTHS for u in phase2.SWEEP_UPLIFTS]
    baselines = [("current", u, s, "Random")
                 for s in ["TPE", "SMAC"] for u in phase2.BASELINE_UPLIFTS]
    noisy = [("current", 0.5, "NEI-BO", "Random"), ("current", 0.5, "NEI-BO", "GP-BO")]
    return sweep + baselines + noisy


def traces() -> pd.DataFrame:
    """All Phase 2 checkpoints, plus the Phase 1 traces for the current-plant world."""
    parts = [pd.read_parquet(p) for p in sorted((phase2.OUT / "parts").rglob("*.parquet"))]
    new = pd.concat(parts, ignore_index=True)
    old = pd.read_parquet(oracle.OUT / phase2.MARKET / "traces.parquet")
    old = old[old["strategy"].isin(phase2.SWEEP) & (old["uplift"] > 0)]
    out = pd.concat([new, old.assign(world="current", fallbacks=0)], ignore_index=True)
    expected = {(s, name, u) for s, name, u, _ in
                phase2.plan_jobs("sweep", phase2.SWEEP)
                + phase2.plan_jobs("baselines", BASELINES)}
    have = out.groupby(["strategy", "world", "uplift"]).size()
    missing = [k for k in sorted(expected)
               if have.get(k, 0) != len(ALL) * phase2.SEEDS * phase2.BUDGET]
    if missing:
        raise SystemExit(f"incomplete runs, finish them first: {missing}")
    return out


def evaluate(all_traces: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    runs, curves, worlds = [], [], []
    for h in ALL:
        hold = np.load(oracle.OUT / phase2.MARKET / f"{h.id}.holdout.npz")["holdout"]
        data = np.load(oracle.OUT / phase2.MARKET / f"{h.id}.npz")
        train, star = data["train"], int(data["planted"])
        mine = all_traces[all_traces["hypothesis_id"] == h.id]
        for (name, uplift), group in mine.groupby(["world", "uplift"]):
            sharpe, gain = phase2.world(h.id, name, uplift)
            # Only the return-level plant has an out-of-sample counterpart.
            oos = (oracle.planted_sharpe(hold, oracle.solve_strength(train[star], uplift))
                   if name == "current" else None)
            worlds.append((name, uplift, h.id, discovery.qualifying(gain).mean(),
                           int((gain >= 0.5 * uplift).sum())))
            for (strategy, seed), run in group.groupby(["strategy", "seed"]):
                seq = run.sort_values("step")["config"].to_numpy()
                found = discovery.found_by_step(seq, sharpe, gain)
                pick = discovery.current_picks(seq, sharpe)[AT - 1]
                runs.append((h.id, name, uplift, strategy, seed,
                             discovery.steps_to_discovery(found), float(found[AT - 1]),
                             np.nan if oos is None else oos[pick],
                             int(run["fallbacks"].iloc[0])))
                curves.append(pd.DataFrame({"world": name, "uplift": uplift,
                                            "strategy": strategy,
                                            "step": np.arange(1, len(seq) + 1),
                                            "found": found.astype(float)}))
    runs = pd.DataFrame(runs, columns=["hypothesis_id", "world", "uplift", "strategy", "seed",
                                       "steps_to_discovery", "discovered", "sharpe_oos",
                                       "fallbacks"])
    curves = (pd.concat(curves).groupby(["world", "uplift", "strategy", "step"])["found"]
              .mean().reset_index())
    worlds = (pd.DataFrame(worlds, columns=["world", "uplift", "hypothesis_id",
                                            "qualifying_share", "configs_over_half_uplift"])
              .groupby(["world", "uplift"])[["qualifying_share", "configs_over_half_uplift"]]
              .mean().reset_index())
    return runs, curves, worlds


def comparisons(runs: pd.DataFrame) -> pd.DataFrame:
    """Every pair against Random and GP-BO in every world; the plan's families are flagged."""
    primary = set(primary_family())
    rows = []
    for (name, uplift), group in runs.groupby(["world", "uplift"]):
        present = set(group["strategy"])
        pairs = [(a, b) for a in present for b in ["Random", "GP-BO"]
                 if a != b and b in present and (a, b) != ("Random", "GP-BO")]
        pairs += [("Coarse-grid", "Random")] * (("Coarse-grid", "Random") not in pairs
                                                and "Coarse-grid" in present)
        for metric in ["steps_to_discovery", "discovered", "sharpe_oos"]:
            if metric == "sharpe_oos" and name != "current":
                continue
            table = stats.compare(group, metric, sorted(pairs))
            rows.append(table.assign(world=name, uplift=uplift))
    out = pd.concat(rows, ignore_index=True)
    key = list(zip(out["world"], out["uplift"], out["a"], out["b"]))
    listed = np.array([k in primary for k in key])
    steps = listed & (out["metric"] == "steps_to_discovery").to_numpy()
    oos = (listed & (out["metric"] == "sharpe_oos").to_numpy()
           & out["a"].isin(["TPE", "SMAC", "NEI-BO"]).to_numpy())
    out["family"] = np.where(steps, "primary", np.where(oos, "secondary", ""))
    out["p_holm"] = np.nan
    for family, size in [("primary", 16), ("secondary", 8)]:
        idx = out.index[out["family"] == family]
        assert len(idx) == size, (family, len(idx))
        out.loc[idx, "p_holm"] = stats.holm(out.loc[idx, "p"])
    return out


def style(ax):
    ax.grid(color="#e5e5e5", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def plot_sweep(runs: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    mean = runs.groupby(["uplift", "world", "strategy"])["steps_to_discovery"].mean()
    for ax, uplift in zip(axes, phase2.SWEEP_UPLIFTS):
        for strategy in phase2.SWEEP:
            values = [mean[uplift, w, strategy] for w in WORLDS]
            ax.plot(range(len(WORLDS) - 1), values[:-1], marker="o", lw=2,
                    color=COLORS[strategy], label=strategy)
            # "current" is a different plant, not the next width: no line to it.
            ax.plot(len(WORLDS) - 1, values[-1], marker="s", ls="", color=COLORS[strategy])
        ax.axvline(len(WORLDS) - 1.5, color="#999999", lw=0.8, ls="--")
        ax.set_xticks(range(len(WORLDS)), [LABELS[w] for w in WORLDS])
        ax.set_title(f"planted uplift +{uplift}")
        ax.tick_params(axis="x", labelrotation=25)
        style(ax)
    axes[0].set_ylabel("mean experiments to find (lower is better)")
    axes[0].legend(frameon=False)
    fig.suptitle("US train window: how broad the edge is, and who finds it")
    fig.tight_layout()
    fig.savefig(RESULTS / "us_sweep.png", dpi=130)
    plt.close(fig)


def plot_baselines(curves: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    current = curves[curves["world"] == "current"]
    for ax, uplift in zip(axes, phase2.BASELINE_UPLIFTS):
        for strategy, color in COLORS.items():
            s = current[(current["uplift"] == uplift) & (current["strategy"] == strategy)]
            ax.plot(s["step"], s["found"], color=color, lw=1.8, label=strategy)
        ax.set_title(f"planted uplift +{uplift}")
        ax.set_xlabel("experiments")
        style(ax)
    axes[0].set_ylabel("share of runs whose pick is the plant")
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS / "us_baselines.png", dpi=130)
    plt.close(fig)


def main() -> None:
    all_traces = traces()
    all_traces.query("strategy not in ['Random','GP-BO','Coarse-grid'] or world != 'current'") \
        .to_parquet(phase2.OUT / "traces.parquet", index=False, compression="zstd")
    runs, curves, worlds = evaluate(all_traces)
    table = comparisons(runs)
    summary = (runs.drop(columns=["hypothesis_id", "seed"])
               .groupby(["world", "uplift", "strategy"]).mean().reset_index())
    runs.to_parquet(RESULTS / "phase2_us_runs.parquet", index=False, compression="zstd")
    for name, frame in [("summary", summary), ("curves", curves), ("comparisons", table),
                        ("worlds", worlds)]:
        frame.to_csv(RESULTS / f"phase2_us_{name}.csv", index=False, float_format="%.5f")
    plot_sweep(runs)
    plot_baselines(curves)

    pd.set_option("display.width", 200)
    print(worlds.to_string(index=False, float_format="%.3f"))
    print(summary.to_string(index=False, float_format="%.3f"))
    for family in ["primary", "secondary"]:
        print(f"\n{family}\n" + table[table["family"] == family]
              .drop(columns="family").to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
