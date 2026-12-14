"""Phase 2: the structure plant, the discovery metric, the ask/tell loop, the power search."""
import numpy as np
import pandas as pd
import pytest

from alphascout.bo.simulator import Oracle, SearchEnvironment
from alphascout.control import baselines, discovery, phase2, power, space


def test_kernel_gain_is_a_needle_at_zero_width_and_broadens_with_width():
    pos = phase2.positions(space.configs("mom_accel", "us"))
    star = 137
    needle = phase2.kernel_gain(pos, star, 0.0, 2.0)
    assert np.flatnonzero(needle).tolist() == [star] and needle[star] == 2.0

    shares = []
    scaled = pos / pos.max(axis=0)
    distance = np.linalg.norm(scaled - scaled[star], axis=1)
    for width in phase2.WIDTHS:
        gain = phase2.kernel_gain(pos, star, width, 1.0)
        assert gain[star] == gain.max() == 1.0
        assert (np.diff(gain[np.argsort(distance, kind="stable")]) <= 1e-12).all()
        shares.append(discovery.qualifying(gain).mean())
    assert shares == sorted(shares) and shares[-1] > shares[0]


def test_positions_are_unique_and_cover_every_axis_value():
    pos = phase2.positions(space.configs("vol_of_vol", "us"))
    assert len(np.unique(pos, axis=0)) == len(pos) == np.prod(pos.max(axis=0) + 1)
    with pytest.raises(ValueError):
        phase2.positions(space.configs("vol_of_vol", "nse"))


def test_discovery_uses_the_best_seen_config_and_censors_at_the_budget():
    sharpe = np.array([0.1, 0.9, 0.5, 2.0])
    gain = np.array([0.0, 0.0, 0.0, 1.0])
    seq = np.array([0, 1, 2, 3])
    assert discovery.current_picks(seq, sharpe).tolist() == [0, 1, 1, 3]
    assert discovery.steps_to_discovery(discovery.found_by_step(seq, sharpe, gain)) == 4
    never = discovery.found_by_step(seq[:3], sharpe, gain)
    assert discovery.steps_to_discovery(never) == discovery.BUDGET


def _env(n=60, budget=30):
    df = pd.DataFrame({"hypothesis_id": "h", "config_hash": [f"c{i}" for i in range(n)],
                       "sharpe_full": np.linspace(0, 1, n)})
    env = SearchEnvironment(Oracle(df), "h", budget)
    pos = np.array([(i // 6, i % 6) for i in range(n)])
    return env, {"hashes": df["config_hash"].tolist(), "positions": pos, "seed": 0}


class _Stuck(baselines.AskTell):
    """Always suggests the same point."""

    def start(self, sizes, seed):
        self.told = []

    def ask(self):
        return (0, 0), None

    def tell(self, token, point, value):
        self.told.append((point, value))


def test_repeated_suggestions_cost_no_experiment_and_fall_back_to_random():
    env, context = _env()
    strategy = _Stuck()
    strategy.run(env, context)
    seen = [h for h, _ in env.history]
    assert len(seen) == len(set(seen)) == 30
    assert strategy.fallbacks == 29
    assert len(strategy.told) > len(seen)


@pytest.mark.parametrize("name,library", [("TPE", "optuna"), ("SMAC", "smac")])
def test_library_baselines_spend_the_budget_on_distinct_configs(name, library):
    pytest.importorskip(library)
    env, context = _env(budget=14)
    np.random.seed(0)
    baselines.STRATEGIES[name]().run(env, context)
    seen = [h for h, _ in env.history]
    assert len(seen) == len(set(seen)) == 14


@pytest.mark.parametrize("name", ["NEI-BO", "EI-BO"])
def test_botorch_strategies_spend_the_budget_on_distinct_configs(name):
    pytest.importorskip("botorch")
    env, context = _env(budget=8)
    context["config_features"] = {h: np.array([p[0], p[1], 1.0])
                                  for h, p in zip(context["hashes"], context["positions"])}
    np.random.seed(0)
    baselines.STRATEGIES[name]().run(env, context)
    seen = [h for h, _ in env.history]
    assert len(seen) == len(set(seen)) == 8


def test_detectable_gap_agrees_with_normal_theory():
    diff = np.random.default_rng(1).normal(0, 20, 30)
    assert power.detectable_gap(diff, 0.05) == pytest.approx(
        power.normal_theory_gap(diff, 0.05), rel=0.15)
