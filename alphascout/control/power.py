"""Minimum detectable gap in experiments-to-find (ANALYSIS_PLAN.md, Phase 2).

Uses the Phase 1 traces and train-window moments only; no holdout file is opened.

    python -m alphascout.control.power
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, t

from alphascout.control import discovery, oracle
from alphascout.grammar.hypotheses import ALL

PAIRS = [("GP-BO", "Random"), ("GP-BO", "Coarse-grid"), ("Coarse-grid", "Random"),
         ("GP-BO", "Grid"), ("Neural-BO", "Random"), ("Neural-BO", "GP-BO"),
         ("Robust-BO", "Neural-BO")]
UPLIFTS = [0.5, 1.0, 2.0]
FAMILY = len(PAIRS) * len(UPLIFTS)  # Phase 1: experiments-to-find, per market
POWER = 0.8
N_RESAMPLE = 2000
N_PERM = 20_000


def per_hypothesis_steps(market: str) -> pd.DataFrame:
    """One row per (hypothesis, uplift, strategy): mean over seeds."""
    traces = pd.read_parquet(oracle.OUT / market / "traces.parquet")
    rows = []
    for h in ALL:
        data = np.load(oracle.OUT / market / f"{h.id}.npz")
        train, star = data["train"], int(data["planted"])
        mine = traces[traces["hypothesis_id"] == h.id]
        for uplift in UPLIFTS:
            sharpe = oracle.planted_sharpe(train, oracle.solve_strength(train[star], uplift))
            gain = sharpe - oracle.planted_sharpe(train, 0.0)
            for (strategy, seed), run in mine[mine["uplift"] == uplift].groupby(
                    ["strategy", "seed"]):
                seq = run.sort_values("step")["config"].to_numpy()
                found = discovery.found_by_step(seq, sharpe, gain)
                rows.append((h.id, uplift, strategy, seed, discovery.steps_to_discovery(found)))
    out = pd.DataFrame(rows, columns=["hypothesis_id", "uplift", "strategy", "seed", "steps"])
    return out.groupby(["hypothesis_id", "uplift", "strategy"])["steps"].mean().reset_index()


def rejection_rate(samples: np.ndarray, flips: np.ndarray, alpha: float) -> float:
    """Share of resampled experiments where the two-sided sign-flip test rejects."""
    n = samples.shape[1]
    null = np.abs(samples @ flips.T) / n
    observed = np.abs(samples.mean(axis=1))[:, None]
    p = (1 + (null >= observed - 1e-12).sum(axis=1)) / (1 + len(flips))
    return float((p < alpha).mean())


def detectable_gap(diff: np.ndarray, alpha: float, seed: int = 0) -> float:
    """Smallest true mean gap (A faster than B) detected with 80% power."""
    rng = np.random.default_rng(seed)
    centred = diff - diff.mean()
    base = centred[rng.integers(0, len(diff), (N_RESAMPLE, len(diff)))]
    flips = rng.choice([-1.0, 1.0], (N_PERM, len(diff)))
    lo, hi = 0.0, float(discovery.BUDGET)
    for _ in range(12):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if rejection_rate(base - mid, flips, alpha) >= POWER else (mid, hi)
    return hi


def normal_theory_gap(diff: np.ndarray, alpha: float) -> float:
    n = len(diff)
    return (t.ppf(1 - alpha / 2, n - 1) + norm.ppf(POWER)) * diff.std(ddof=1) / np.sqrt(n)


def main() -> None:
    rows = []
    for market in ["us", "nse"]:
        per_hyp = per_hypothesis_steps(market)
        for uplift in UPLIFTS:
            wide = per_hyp[per_hyp["uplift"] == uplift].pivot(
                index="hypothesis_id", columns="strategy", values="steps")
            for a, b in PAIRS:
                diff = (wide[a] - wide[b]).to_numpy()
                rows.append({
                    "market": market, "uplift": uplift, "a": a, "b": b, "n": len(diff),
                    "mean_a": wide[a].mean(), "mean_b": wide[b].mean(),
                    "observed_gap": diff.mean(), "sd_diff": diff.std(ddof=1),
                    "mde_holm": detectable_gap(diff, 0.05 / FAMILY),
                    "mde_uncorrected": detectable_gap(diff, 0.05),
                    "mde_holm_normal": normal_theory_gap(diff, 0.05 / FAMILY),
                })
    out = pd.DataFrame(rows)
    path = oracle.OUT / "results" / "power.csv"
    out.to_csv(path, index=False, float_format="%.3f")
    print(out.to_string(index=False, float_format="%.1f"))


if __name__ == "__main__":
    main()
