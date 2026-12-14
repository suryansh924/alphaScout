"""The fast oracle must agree with the reference backtester, and the plant must be what it says."""
import numpy as np
import pytest

from alphascout.backtest.engine import run_backtest
from alphascout.backtest.metrics import sharpe
from alphascout.control import oracle, search, space
from alphascout.grammar.hypotheses import ALL


def _panel(seed=0, days=400, names=40):
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=(days, names))
    signal[rng.random((days, names)) < 0.1] = np.nan
    returns = rng.normal(0, 0.02, size=(days, names))
    returns[rng.random((days, names)) < 0.02] = np.nan
    return signal, returns


@pytest.mark.parametrize("decay", [1, 4, 16])
def test_fast_pnl_matches_engine(decay):
    signal, returns = _panel()
    ref = run_backtest(signal, returns, {"truncate": 0.05, "decay": decay})["pnl"]
    pnl, _, _ = oracle.decayed_pnl(oracle.prepare(signal, 0.05), returns, [decay], None)
    np.testing.assert_allclose(pnl[0], ref, atol=1e-12)


def test_plant_is_linear_and_calibrated():
    signal, returns = _panel()
    s = oracle.prepare(signal, 0.05)
    _, _, w_star = oracle.decayed_pnl(s, returns, [2], None)
    pnl, cross, _ = oracle.decayed_pnl(s, returns, [2, 8], w_star)
    mask = np.ones(len(returns), dtype=bool)
    m = oracle.moments(pnl, cross, mask)

    c = oracle.solve_strength(m[0], 1.0)
    planted_returns = np.nan_to_num(returns) + c * w_star
    for i, decay in enumerate([2, 8]):
        ref = run_backtest(signal, planted_returns, {"truncate": 0.05, "decay": decay})["pnl"]
        assert oracle.planted_sharpe(m[i], c) == pytest.approx(sharpe(ref), abs=1e-8)
    assert oracle.planted_sharpe(m[0], c) - oracle.planted_sharpe(m[0], 0.0) == pytest.approx(1.0)


@pytest.mark.parametrize("market", ["nse", "us"])
def test_space_has_at_least_512_unique_configs(market):
    assert set(space.DENSE_PARAMS) == {h.id for h in ALL}
    for h in ALL:
        cfgs = space.configs(h.id, market)
        assert len({space.config_hash(h.id, c) for c in cfgs}) == len(cfgs) >= 512
        assert set(cfgs[0]["params"]) - {"smooth"} == set(h.param_space)


def test_coarse_grid_levels_start_at_the_ends_and_bisect():
    assert search.axis_levels(8).tolist() == [0, 2, 3, 1, 3, 2, 3, 0]
    assert search.axis_levels(4).tolist() == [0, 1, 2, 0]
    assert search.axis_levels(1).tolist() == [0]
