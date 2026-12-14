"""The dense search space: at least 512 configs per hypothesis."""
from __future__ import annotations

import hashlib
import itertools
import json

# Hypotheses whose template has no free parameter get a generic post-signal
# smoothing window instead (`smooth=1` is the unmodified signal).
SMOOTH = {"smooth": [1, 2, 3, 5, 10, 20, 40, 60]}

_W8 = [3, 5, 7, 10, 15, 20, 40, 60]
_WSTAT = [5, 10, 15, 20, 30, 40, 60, 90]
_WLONG = [40, 60, 90, 120, 150, 180, 220, 252]

DENSE_PARAMS: dict[str, dict[str, list[int]]] = {
    "rev_price_delta": {"w": _W8},
    "rev_return_zscore": {"w": _WSTAT},
    "rev_rank_sum_returns": {"w": _W8},
    "rev_volume_conditioned": {"w": [3, 5, 10, 20], "wv": [5, 10, 20]},
    "rev_rank_vs_recent_high": {"w": _WSTAT},
    "mom_price_delta_long": {"w": _WLONG},
    "mom_return_rank": {"w": _WLONG},
    "mom_skip_month": {"skip": [5, 10, 20], "w": [60, 126, 189, 231]},
    "mom_rank_delta": {"w": _WLONG},
    "mom_accel": {"w_short": [10, 20, 40], "w_long": [90, 120, 189]},
    "vol_low_vol": {"w": [10, 20, 30, 40, 60, 90, 120, 180]},
    "vol_of_vol": {"w": [5, 10, 20], "W": [40, 60, 120]},
    "vol_range_based": {"w": _WSTAT},
    "vol_rank_std": {"w": [10, 20, 30, 40, 60, 90, 120, 180]},
    "vol_downside": {"w": [10, 20, 30, 40, 60, 90, 120, 180]},
    "liq_rank_adv": SMOOTH,
    "liq_adv_change": {"w": _WSTAT},
    "liq_turnover_zscore": {"w": _WSTAT},
    "liq_illiquidity_reversal": SMOOTH,
    "liq_vwap_vs_close": SMOOTH,
    "vlm_corr_abs_return": {"w": [10, 20, 30, 40, 60, 90, 120, 180]},
    "vlm_price_volume_trend": {"w": [10, 20, 30, 40, 60, 90, 120, 180]},
    "vlm_vwap_corr_lag": {"k": [1, 3, 5], "w": [20, 40, 60]},
    "vlm_relative_volume_rank": {"w": _WSTAT},
    "vlm_turnover_momentum": {"w": [5, 10, 20, 30, 40, 60, 90, 120]},
    "rg_overnight_gap": SMOOTH,
    "rg_gap_mean_reversion_smoothed": {"w": [3, 5, 7, 10, 15, 20, 30, 40]},
    "rg_range_expansion": {"w": _WSTAT},
    "rg_close_position_in_range": {"w": [3, 5, 7, 10, 15, 20, 30, 40]},
    "rg_gap_volume_conditioned": {"wv": [3, 5, 10, 15, 20, 30, 40, 60]},
}

DECAYS = [1, 2, 3, 4, 6, 8, 12, 16]

# US has a single universe, so it gets a finer truncation axis instead.
AXES = {
    "nse": {"truncate": [0.001, 0.0025, 0.005, 0.01], "universe": ["top1000", "top500"]},
    "us": {
        "truncate": [0.0005, 0.001, 0.0025, 0.005, 0.0075, 0.01, 0.02, 0.05],
        "universe": ["top1000"],
    },
}


def param_combos(hyp_id: str) -> list[dict]:
    space = DENSE_PARAMS[hyp_id]
    return [dict(zip(space, v)) for v in itertools.product(*space.values())]


def config_hash(hyp_id: str, cfg: dict) -> str:
    return hashlib.md5(f"{hyp_id}_{json.dumps(cfg, sort_keys=True)}".encode()).hexdigest()


def configs(hyp_id: str, market: str) -> list[dict]:
    """In lexicographic order (params, universe, truncation, decay) -- the grid-search order."""
    axes = AXES[market]
    return [
        {"params": p, "decay": d, "truncate": t, "universe": u, "neutralization": "none"}
        for p, u, t, d in itertools.product(
            param_combos(hyp_id), axes["universe"], axes["truncate"], DECAYS
        )
    ]
