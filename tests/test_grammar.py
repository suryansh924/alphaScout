"""Phase 1 acceptance tests: grammar, AST, and the 30 base hypotheses.

The guide's Phase 1 gate is: every hypothesis parses into an AST and evaluates
to a (date x ticker) signal matrix. These tests are the machine-checkable half
of that, on a small synthetic panel so they run with no data dependency.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphascout.config import FAMILIES, market
from alphascout.grammar import hypotheses as H
from alphascout.grammar import ops
from alphascout.grammar.ast import (
    Const,
    Field,
    Op,
    Param,
    evaluate,
    free_params,
    parse,
    serialize,
)

DATES = pd.bdate_range("2020-01-01", periods=300)
SECS = [f"s{i}" for i in range(20)]


def _rand(rng, scale=1.0, positive=False):
    a = rng.normal(0, scale, size=(len(DATES), len(SECS)))
    if positive:
        a = np.abs(a) + 0.01
    return pd.DataFrame(a, index=DATES, columns=SECS)


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(0)
    close = 100 + _rand(rng, 1.0).cumsum()
    open_ = close.shift(1).fillna(close.iloc[0]) + _rand(rng, 0.2)
    high = np.maximum(close, open_) + _rand(rng, 0.1, positive=True)
    low = np.minimum(close, open_) - _rand(rng, 0.1, positive=True)
    volume = _rand(rng, 1000, positive=True)
    turnover = volume * close
    vwap = (high + low + close) / 3
    returns = close.pct_change()
    adv20 = turnover.rolling(20, min_periods=15).mean()
    return {
        "close": close, "open": open_, "high": high, "low": low,
        "volume": volume, "turnover": turnover, "vwap": vwap,
        "returns": returns, "adv20": adv20,
    }


# ---------------------------------------------------------------- ops
def test_ts_delay_is_a_pure_shift(panel):
    out = ops.ts_delay(panel["close"], 3)
    assert out.iloc[3:].equals(panel["close"].iloc[:-3].set_axis(out.index[3:]))
    assert out.iloc[:3].isna().all().all()


def test_rank_is_within_unit_interval_and_row_normalised(panel):
    out = ops.rank(panel["close"])
    valid = out.dropna(how="all")
    assert (valid.min(axis=1) >= 0).all()
    assert (valid.max(axis=1) <= 1).all()


def test_ts_rank_uses_only_the_trailing_window():
    # Strictly increasing series: the last value in any trailing window is
    # always its max, so ts_rank should read 1.0 everywhere the window is full
    # -- regardless of what happens LATER in the series. Changing a future
    # value must not change any earlier ts_rank reading; that's the no-
    # lookahead property this operator has to have.
    x = pd.DataFrame({"a": list(range(20))}, dtype=float)
    out = ops.ts_rank(x, w=5)
    assert out["a"].iloc[4:].tolist() == pytest.approx([1.0] * 16)

    x2 = x.copy()
    x2.loc[19, "a"] = -1000.0  # wildly change only the final observation
    out2 = ops.ts_rank(x2, w=5)
    assert out["a"].iloc[:19].equals(out2["a"].iloc[:19])


def test_div_masks_zero_denominator(panel):
    zeros = panel["close"] * 0
    out = ops.div(panel["close"], zeros)
    assert out.isna().all().all()


def test_scale_normalises_gross_book_per_day(panel):
    out = ops.scale(panel["returns"].fillna(0), booksize=1.0)
    gross = out.abs().sum(axis=1)
    nonzero = gross[gross > 0]
    assert nonzero.apply(lambda g: g == pytest.approx(1.0)).all()


def test_trade_when_zeros_out_the_false_branch(panel):
    cond = panel["returns"]
    x = panel["close"]
    out = ops.trade_when(cond, x)
    false_branch = (cond <= 0) | cond.isna()
    assert (out.to_numpy()[false_branch.to_numpy()] == 0).all()
    true_branch = ~false_branch
    assert np.array_equal(out.to_numpy()[true_branch.to_numpy()],
                          x.to_numpy()[true_branch.to_numpy()])


# ---------------------------------------------------------------- ast
def test_op_rejects_unknown_operator():
    with pytest.raises(ValueError):
        Op("not_a_real_op", (Field("close"),))


def test_op_wraps_bare_numbers_as_const():
    node = Op("ts_delay", (Field("close"), 5))
    assert node.args[1] == Const(5)


def test_free_params_recurses_through_nested_ops():
    tree = Op("ts_zscore", (Op("ts_std", (Field("returns"), Param("w1"))), Param("w2")))
    assert free_params(tree) == {"w1", "w2"}


def test_evaluate_raises_on_missing_param():
    tree = Op("ts_delay", (Field("close"), Param("w")))
    with pytest.raises(KeyError):
        evaluate(tree, {"close": pd.DataFrame()}, {})


def test_evaluate_raises_on_missing_field():
    tree = Field("nonexistent")
    with pytest.raises(KeyError):
        evaluate(tree, {"close": pd.DataFrame()}, {})


@pytest.mark.parametrize("s", [
    "field(close)",
    "const(5)",
    "param(w)",
    "neg(field(close))",
    "ts_corr(field(volume), abs(field(returns)), param(w))",
    ("trade_when(sub(field(volume), ts_mean(field(volume), param(wv))), "
     "neg(ts_delta(field(close), param(w))))"),
])
def test_serialize_parse_roundtrip(s):
    node = parse(s)
    assert serialize(node) == s
    assert serialize(parse(serialize(node))) == s


# ---------------------------------------------------------------- hypotheses
def test_thirty_hypotheses_across_six_families():
    assert len(H.ALL) == 30
    assert set(H.BY_FAMILY) == set(FAMILIES)
    for fam in FAMILIES:
        assert len(H.BY_FAMILY[fam]) == 5, fam


def test_hypothesis_ids_are_unique():
    ids = [h.id for h in H.ALL]
    assert len(ids) == len(set(ids))


def test_every_hypothesis_has_a_rationale():
    for h in H.ALL:
        assert h.rationale and len(h.rationale) > 20, h.id


def test_param_space_matches_free_params_exactly():
    # Enforced in Hypothesis.__post_init__ too; re-check explicitly so a future
    # relaxation of that guard doesn't silently un-test this.
    for h in H.ALL:
        assert free_params(h.template) == set(h.param_space), h.id


def test_hypothesis_rejects_param_space_mismatch():
    from alphascout.grammar.hypotheses import Hypothesis
    with pytest.raises(ValueError):
        Hypothesis(
            id="bad", family="reversal",
            template=Op("ts_delay", (Field("close"), Param("w"))),
            param_space={"wrong_name": [1, 2]},
            rationale="deliberately mismatched for the test",
        )


@pytest.mark.parametrize("h", H.ALL, ids=[h.id for h in H.ALL])
def test_hypothesis_evaluates_to_a_signal_matrix(panel, h):
    params = {k: v[0] for k, v in h.param_space.items()}
    out = evaluate(h.template, panel, params)
    assert isinstance(out, pd.DataFrame)
    assert out.shape == panel["close"].shape
    assert list(out.index) == list(panel["close"].index)
    assert list(out.columns) == list(panel["close"].columns)
    assert out.notna().any().any(), f"{h.id} produced an all-NaN signal"


@pytest.mark.parametrize("h", H.ALL, ids=[h.id for h in H.ALL])
def test_hypothesis_serialises_and_reparses(h):
    s = serialize(h.template)
    assert serialize(parse(s)) == s


def test_no_hypothesis_uses_unadjusted_prev_close():
    # prev_close is raw/unadjusted on the primary (NSE) panel -- see
    # panel_nse.py. A hypothesis should compute "yesterday's close" via
    # ts_delay(close, 1) on the ADJUSTED close instead.
    for h in H.ALL:
        assert "field(prev_close)" not in serialize(h.template), h.id


# ---------------------------------------------------------------- real panel
_NSE_CFG = market("nse")
_HAS_NSE_PANEL = (_NSE_CFG.panel / "close.parquet").exists()
_FIELDS_NEEDED = ("open", "high", "low", "close", "volume", "turnover", "vwap", "returns", "adv20")

pytestmark_real = pytest.mark.skipif(
    not _HAS_NSE_PANEL, reason="NSE panel not built; run `python -m alphascout.data.panel_nse`",
)


@pytest.fixture(scope="module")
def nse_panel():
    from alphascout.data import panel_nse
    return {f: panel_nse.load(f) for f in _FIELDS_NEEDED}


@pytestmark_real
@pytest.mark.parametrize("h", H.ALL, ids=[h.id for h in H.ALL])
def test_hypothesis_evaluates_on_the_real_nse_panel(nse_panel, h):
    params = {k: v[0] for k, v in h.param_space.items()}
    out = evaluate(h.template, nse_panel, params)
    assert isinstance(out, pd.DataFrame)
    assert out.shape == nse_panel["close"].shape
    assert out.notna().any().any(), f"{h.id} produced an all-NaN signal on the real panel"
    coverage = out.notna().sum().sum() / out.size
    assert coverage > 0.01, f"{h.id}: only {coverage:.4%} non-NaN on the real panel"
