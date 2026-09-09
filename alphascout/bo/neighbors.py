import json
from typing import Any, Dict, Set

import pandas as pd


def _parse_params(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    return json.loads(value)


def build_neighbor_map(candidate_df: pd.DataFrame) -> Dict[str, Set[str]]:
    """
    For every config in a hypothesis's candidate space, find every other config
    that differs on exactly one grid axis (decay, truncation, neutralization,
    universe, or one of the hypothesis's own params) by exactly one step on
    that axis's sorted value list.

    This is the "one grid step away on any axis" neighbourhood BUILD_AlphaScout.md
    Phase 5 defines for the robustness-aware acquisition's spike penalty: a
    config whose predicted quality towers over these neighbours looks like an
    isolated spike rather than a plateau.
    """
    param_names = sorted({p for s in candidate_df["params"] for p in _parse_params(s)})
    axis_names = ["decay", "truncation", "neutralization", "universe"] + [
        f"param_{p}" for p in param_names
    ]

    axis_values = {
        "decay": sorted(candidate_df["decay"].unique()),
        "truncation": sorted(candidate_df["truncation"].unique()),
        "neutralization": sorted(candidate_df["neutralization"].unique()),
        "universe": sorted(candidate_df["universe"].unique()),
    }
    for p in param_names:
        vals = {_parse_params(s).get(p) for s in candidate_df["params"]}
        vals.discard(None)
        axis_values[f"param_{p}"] = sorted(vals)

    forward: Dict[tuple, str] = {}
    reverse: Dict[str, tuple] = {}
    for _, row in candidate_df.iterrows():
        params = _parse_params(row["params"])
        key = (row["decay"], row["truncation"], row["neutralization"], row["universe"]) + tuple(
            params.get(p) for p in param_names
        )
        forward[key] = row["config_hash"]
        reverse[row["config_hash"]] = key

    neighbor_map: Dict[str, Set[str]] = {}
    for chash, key in reverse.items():
        neighbors: Set[str] = set()
        for axis_i, axis_name in enumerate(axis_names):
            values = axis_values[axis_name]
            cur_val = key[axis_i]
            if cur_val not in values:
                continue
            idx = values.index(cur_val)
            for new_idx in (idx - 1, idx + 1):
                if 0 <= new_idx < len(values):
                    new_key = key[:axis_i] + (values[new_idx],) + key[axis_i + 1 :]
                    nb = forward.get(new_key)
                    if nb is not None and nb != chash:
                        neighbors.add(nb)
        neighbor_map[chash] = neighbors

    return neighbor_map


def robust_acquisition_scores(
    unseen,
    mu_map: Dict[str, float],
    sigma_map: Dict[str, float],
    neighbor_map: Dict[str, Set[str]],
    beta: float,
    lam: float,
) -> Dict[str, float]:
    """
    score(c) = UCB(c) - lam * spike_penalty(c)
    spike_penalty(c) = predicted_mean(c) - mean(predicted_mean(neighbours(c)))

    lam=0 recovers plain UCB (i.e. NeuralBO with the same beta) exactly, which
    is the ablation the build guide asks for.
    """
    scores = {}
    for c in unseen:
        mu_c = mu_map[c]
        ucb = mu_c + beta * sigma_map[c]

        neighbor_mus = [mu_map[n] for n in neighbor_map.get(c, ()) if n in mu_map]
        spike_penalty = (mu_c - sum(neighbor_mus) / len(neighbor_mus)) if neighbor_mus else 0.0

        scores[c] = ucb - lam * spike_penalty
    return scores
