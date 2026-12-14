"""Paired tests over hypotheses. Seeds are averaged first: n is hypotheses, not runs.

Also re-tests the earlier Phase 6 table:  python -m alphascout.control.stats
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from alphascout import config

N_BOOT = 10_000
N_PERM = 100_000


def paired_test(diff: np.ndarray, seed: int = 0) -> dict:
    """Mean paired difference, percentile bootstrap 95% CI, two-sided sign-flip p."""
    diff = np.asarray(diff, dtype=float)
    diff = diff[~np.isnan(diff)]
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, len(diff), (N_BOOT, len(diff)))].mean(axis=1)
    flips = rng.choice([-1.0, 1.0], (N_PERM, len(diff)))
    null = np.abs((flips * diff).mean(axis=1))
    p = (1 + (null >= abs(diff.mean()) - 1e-12).sum()) / (1 + N_PERM)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"n": len(diff), "diff": diff.mean(), "ci_lo": lo, "ci_hi": hi, "p": p}


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def compare(runs: pd.DataFrame, metric: str, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """`runs` has columns hypothesis_id, strategy, <metric>; one row per seed."""
    per_hyp = runs.groupby(["hypothesis_id", "strategy"])[metric].mean().unstack()
    return pd.DataFrame([
        {"a": a, "b": b, "metric": metric, **paired_test((per_hyp[a] - per_hyp[b]).values)}
        for a, b in pairs
    ])


def phase6() -> pd.DataFrame:
    runs = pd.read_json(config.DATA / "bo" / "phase6_results.json")
    pairs = [
        ("GaussianProcessBO", "RandomSearch"),
        ("NeuralBO_beta_0.5", "RandomSearch"),
        ("NeuralBO_beta_0.5", "GaussianProcessBO"),
        ("RobustAcquisitionBO_beta_1.0_lam_1.0", "RobustAcquisitionBO_beta_1.0_lam_0.0"),
    ]
    parts = []
    for budget, group in runs.groupby("budget"):
        parts.append(compare(group, "sharpe_oos", pairs).assign(budget=budget))
    out = pd.concat(parts, ignore_index=True)
    out["p_holm"] = holm(out["p"])
    return out


if __name__ == "__main__":
    table = phase6()
    table.to_csv(config.DATA / "bo" / "phase6_significance.csv", index=False, float_format="%.4f")
    print(table.to_string(index=False, float_format="%.4f"))
