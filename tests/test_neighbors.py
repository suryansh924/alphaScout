import json

import pandas as pd
import pytest

from alphascout.bo.neighbors import build_neighbor_map, robust_acquisition_scores


def make_candidate_df():
    """2 params (w x k) x 2 decay x 1 truncation x 1 neutralization x 1 universe = 12 configs."""
    rows = []
    for w in [3, 5, 10]:
        for k in [1, 2]:
            for decay in [1, 2]:
                params = {"w": w, "k": k}
                rows.append(
                    {
                        "params": json.dumps(params),
                        "decay": decay,
                        "truncation": 0.01,
                        "neutralization": "none",
                        "universe": "top1000",
                        "config_hash": f"w{w}_k{k}_d{decay}",
                    }
                )
    return pd.DataFrame(rows)


def test_neighbor_map_steps_on_each_axis_independently():
    df = make_candidate_df()
    nmap = build_neighbor_map(df)

    # w=5,k=1,decay=1 should neighbour: w=3 (step down on w), w=10 (step up on w),
    # decay=2 (step up on decay). k has only one other value (2), also a neighbour.
    neighbors = nmap["w5_k1_d1"]
    assert neighbors == {"w3_k1_d1", "w10_k1_d1", "w5_k2_d1", "w5_k1_d2"}


def test_neighbor_map_respects_grid_boundaries():
    df = make_candidate_df()
    nmap = build_neighbor_map(df)

    # w=3 is the smallest w value -> no "step down" neighbour on that axis.
    neighbors = nmap["w3_k1_d1"]
    assert "w3_k1_d1" not in neighbors  # never its own neighbour
    assert neighbors == {"w5_k1_d1", "w3_k2_d1", "w3_k1_d2"}


def test_neighbor_map_constant_axis_contributes_nothing():
    df = make_candidate_df()
    nmap = build_neighbor_map(df)
    # truncation and neutralization are constant across the whole candidate space,
    # so they must never appear as a source of neighbours.
    for chash, neighbors in nmap.items():
        for n in neighbors:
            assert n != chash


def test_no_config_is_its_own_neighbor():
    df = make_candidate_df()
    nmap = build_neighbor_map(df)
    for chash, neighbors in nmap.items():
        assert chash not in neighbors


def test_robust_acquisition_lambda_zero_is_plain_ucb():
    mu_map = {"a": 1.0, "b": 5.0, "c": 0.5}
    sigma_map = {"a": 0.1, "b": 0.1, "c": 0.1}
    neighbor_map = {"a": {"c"}, "b": set(), "c": {"a"}}

    scores = robust_acquisition_scores(
        unseen=["a", "b", "c"],
        mu_map=mu_map,
        sigma_map=sigma_map,
        neighbor_map=neighbor_map,
        beta=1.0,
        lam=0.0,
    )
    expected_ucb = {c: mu_map[c] + 1.0 * sigma_map[c] for c in mu_map}
    for c in scores:
        assert scores[c] == pytest.approx(expected_ucb[c])


def test_robust_acquisition_penalizes_isolated_spike():
    # "b" towers over its only neighbour "a"; "c" matches its neighbour.
    mu_map = {"a": 1.0, "b": 5.0, "c": 1.0}
    sigma_map = {"a": 0.0, "b": 0.0, "c": 0.0}
    neighbor_map = {"a": {"b"}, "b": {"a"}, "c": {"a"}}

    scores = robust_acquisition_scores(
        unseen=["b", "c"],
        mu_map=mu_map,
        sigma_map=sigma_map,
        neighbor_map=neighbor_map,
        beta=0.0,
        lam=1.0,
    )
    # b: mu=5, neighbour mean=1 -> spike_penalty=4 -> score = 5 - 1*4 = 1
    assert scores["b"] == pytest.approx(1.0)
    # c: mu=1, neighbour mean=1 -> spike_penalty=0 -> score = 1
    assert scores["c"] == pytest.approx(1.0)


def test_robust_acquisition_missing_neighbors_defaults_to_no_penalty():
    mu_map = {"a": 3.0}
    sigma_map = {"a": 0.2}
    scores = robust_acquisition_scores(
        unseen=["a"],
        mu_map=mu_map,
        sigma_map=sigma_map,
        neighbor_map={},
        beta=2.0,
        lam=0.5,
    )
    assert scores["a"] == pytest.approx(3.0 + 2.0 * 0.2)
