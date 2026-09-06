"""Phase 0 acceptance tests for the PRIMARY (NSE) panel.

The Phase 0 gate is: a (date x security) matrix of adjusted closes with no
lookahead and a known survivorship story. These are the machine-checkable half.

Three of them are canaries in the same sense as the Phase 2 lookahead canary --
if they ever pass trivially, the guard they protect has been removed:

  test_bonus_ex_date_is_an_ordinary_day    the corporate-action adjustment
  test_renamed_company_is_one_column       symbol continuity
  test_universe_excludes_fund_units        ETFs ranked as if they were equities
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphascout.config import market
from alphascout.data import continuity, corpactions
from alphascout.data import panel_nse as P

CFG = market("nse")

pytestmark = pytest.mark.skipif(
    not (CFG.panel / "close.parquet").exists(),
    reason="NSE panel not built; run `python -m alphascout.data.panel_nse`",
)


@pytest.fixture(scope="module")
def close():
    return P.load("close")


@pytest.fixture(scope="module")
def meta():
    return pd.read_parquet(CFG.panel / "security_meta.parquet")


# ------------------------------------------------------------------ shape
def test_panel_shape_and_dtype(close):
    assert close.index.is_monotonic_increasing
    assert close.index.is_unique
    assert not close.columns.duplicated().any()
    assert close.dtypes.unique().tolist() == [np.dtype("float32")]
    assert len(close.columns) > 2000, "cross-section too thin to rank on"
    assert len(close) > 3500, "not the full 2011-2025 window"


def test_all_matrices_share_the_grid(close):
    for name in ("open", "high", "low", "close_unadj", "volume", "turnover",
                 "returns", "adv20", "vwap"):
        m = P.load(name)
        assert m.index.equals(close.index), f"{name} has a different calendar"
        assert list(m.columns) == list(close.columns), f"{name} has different columns"


# ------------------------------------------------------------------ continuity
def test_renamed_company_is_one_column(close, meta):
    """CANARY. Adani Ports traded as MUNDRAPORT until 2012-01-17.

    Keyed on the raw ticker this is a delisting plus an IPO. It must be one
    continuous column with no gap at the rename.
    """
    assert "ADANIPORTS" in close.columns
    assert "MUNDRAPORT" not in close.columns, "the old ticker survived as its own column"

    s = close["ADANIPORTS"]
    assert s.first_valid_index() <= pd.Timestamp("2011-01-31"), \
        "history before the rename was lost"
    window = s.loc["2012-01-10":"2012-01-25"]
    assert window.notna().all(), "gap in the series at the rename date"

    row = meta.loc[meta["security_id"] == "ADANIPORTS"].iloc[0]
    assert "MUNDRAPORT" in row["aliases"]


def test_long_rename_chain_resolves(close, meta):
    """APPAPER -> IPAPPM -> ANDPAPER -> ANDHRAPAP, four tickers over six years."""
    row = meta.loc[meta["security_id"] == "ANDHRAPAP"].iloc[0]
    assert row["n_aliases"] == 4, f"chain collapsed to {row['n_aliases']} tickers"
    for old in ("APPAPER", "IPAPPM", "ANDPAPER"):
        assert old not in close.columns
    assert close["ANDHRAPAP"].first_valid_index() <= pd.Timestamp("2011-01-31")


def test_rename_resolution_is_date_aware():
    """A ticker freed by a rename and reassigned must NOT weld two companies.

    A date-blind union-find would put OLD's pre-2015 history and NEW-OLD's
    post-2015 history in the same column. Only renames effective AFTER the row's
    date may be followed.
    """
    chains = continuity.build_chains(pd.DataFrame({
        "old": ["OLD"], "new": ["RENAMED"],
        "from_date": [pd.Timestamp("2015-01-01")],
    }))
    assert continuity.resolve("OLD", pd.Timestamp("2014-06-01"), chains) == "RENAMED"
    assert continuity.resolve("OLD", pd.Timestamp("2016-06-01"), chains) == "OLD"


def test_security_eras_do_not_overlap():
    smap = continuity.load()
    for sym, g in smap.groupby("symbol"):
        g = g.sort_values("valid_from")
        assert (g["valid_from"] <= g["valid_to"]).all(), f"{sym}: inverted era"
        assert (g["valid_from"].to_numpy()[1:]
                > g["valid_to"].to_numpy()[:-1]).all(), f"{sym}: overlapping eras"


def test_isin_cross_check_still_holds():
    """The master is trusted for 2011-2024 because ISIN never contradicts it.

    ISIN only exists in the bhavcopy from 2024-07, so this is the only period
    where the rename record can be independently checked. If it starts failing,
    the pre-2024 stretch is silently wrong and nothing else would notice.
    """
    candles = pd.read_parquet(CFG.panel.parent.parent / "raw" / "nse_candles.parquet",
                              columns=["symbol", "date", "isin"])
    a = continuity.audit(candles, continuity.load(), continuity.fetch_changes())
    assert a["isin_links_missing_from_master"] == 0, \
        f"symbolchange.csv missed: {a['missing_examples']}"


# ------------------------------------------------------------------ actions
def test_bonus_ex_date_is_an_ordinary_day(close):
    """CANARY. RELIANCE went ex a 1:1 bonus on 2017-09-07.

    Raw, the bhavcopy prints 1645.40 -> 818.10, a -50.3% 'return' on a day a
    holder lost nothing. Adjusted, it must be an ordinary day. This is the single
    largest error the NSE feed can inject, and it is silent.
    """
    r = P.load("returns").at[pd.Timestamp("2017-09-07"), "RELIANCE"]
    assert np.isfinite(r), "the ex-date return was masked instead of adjusted"
    assert abs(r) < 0.05, f"bonus ex-date still prints {r:.1%}"

    # And the adjusted level series must not step.
    s = close["RELIANCE"].loc["2017-09-01":"2017-09-15"].dropna()
    step = (s / s.shift(1) - 1).abs().max()
    assert step < 0.10, f"adjusted close steps {step:.1%} across the bonus"


def test_adjusted_returns_do_not_track_the_action_ratio(close):
    """The population version of the canary above.

    Raw, the ex-date return IS the price ratio, so they correlate at ~+0.99.
    Adjusted, an ex-date carries no information about the ratio at all.
    """
    smap = continuity.load()
    acts = P.actions_to_columns(corpactions.load(), smap)
    acts = acts[acts["column"].isin(close.columns)]
    px, stats = corpactions.verify(acts, P.load("close_unadj"))
    v = px[px["verified"]]
    assert len(v) > 300, f"only {len(v)} verified actions -- adjustment barely applied"
    assert stats["verified"] / max(stats["tested"], 1) > 0.8, \
        "most parsed ratios fail their price check; the parser has drifted"

    r = P.load("returns")
    rows = [(ratio, r.at[ex, col])
            for col, ex, ratio in zip(v["column"], v["ex_date"], v["value"])
            if ex in r.index and np.isfinite(r.at[ex, col])]
    d = pd.DataFrame(rows, columns=["ratio", "ret"])
    assert len(d) > 300
    corr = float(np.corrcoef(d["ratio"], d["ret"])[0, 1])
    assert abs(corr) < 0.25, (
        f"adjusted ex-date return still tracks the action ratio (corr={corr:+.2f}); "
        "corporate-action factors are wrong")
    # And a 1:1 bonus must no longer look like a -50% day.
    half = d[d["ratio"].between(0.45, 0.55)]
    assert half["ret"].median() > -0.10, "1:1 bonuses still print as large losses"


def test_actions_join_by_ticker_not_by_era():
    """CANARY. NSE's CA record is a CURRENT-view database, the bhavcopy is a tape.

    The API reports Adani Ports' 2011 bonus under ADANIPORTS -- there is not one
    filing in the whole record under MUNDRAPORT. Applying the candles' date-aware
    era filter here drops every action a renamed company filed before its rename,
    concentrated on exactly the names continuity.py exists to protect.
    """
    raw = pd.read_parquet(CFG.panel.parent.parent / "raw" / "nse_corpactions_raw.parquet")
    assert (raw["symbol"] == "MUNDRAPORT").sum() == 0, \
        "the CA record now uses historical tickers; the join must be revisited"
    early = raw[(raw["symbol"] == "ADANIPORTS") & (raw["ex_date"] < "2012-01-17")]
    assert len(early) > 0, "no pre-rename filing under the current ticker to test"

    mapped = P.actions_to_columns(corpactions.load(), continuity.load())
    hit = mapped[(mapped["symbol"] == "ADANIPORTS")
                 & (mapped["ex_date"] < "2012-01-17")]
    assert len(hit) > 0, "pre-rename actions were dropped"
    assert (hit["column"] == "ADANIPORTS").all()


def test_compound_actions_verify_as_one_event():
    """CANARY. ONGC 2011-02-08: "Bonus 1:1 And Face Value Split Rs.10 -> Rs.5".

    True ratio 0.5 x 0.5 = 0.25 against an observed 0.236. Verified leg by leg,
    0.5 fails against 0.236 twice and BOTH legs are discarded, leaving one of the
    market's largest names with a raw -76% print in the panel.
    """
    r = P.load("returns").at[pd.Timestamp("2011-02-08"), "ONGC"]
    assert np.isfinite(r) and abs(r) < 0.15, \
        f"ONGC compound bonus+split ex-date prints {r:.1%}"
    # And the abbreviated subject spelling must still parse (JSWSTEEL 2017).
    j = P.load("returns").at[pd.Timestamp("2017-01-04"), "JSWSTEEL"]
    assert np.isfinite(j) and abs(j) < 0.15, f"JSWSTEEL 'Fv Splt Frm' split prints {j:.1%}"


@pytest.mark.parametrize("subject,kind,value", [
    ("Bonus 1:1", "bonus", 0.5),
    ("Bonus 3:5", "bonus", 0.625),
    ("Face Value Split From Rs.10/- Per Share To Rs.2/- Per Share", "split", 0.2),
    ("Face Value Split (Sub-Division) - From Rs 10/- To Re 1/-", "split", 0.1),
    # The abbreviated spellings NSE actually uses. Each one that fails to parse
    # is a large-cap price break left in the panel.
    ("Fv Splt Frm Rs 10 To Re 1", "split", 0.1),
    ("Fv Splt Frm Rs 10 To Rs 2", "split", 0.2),
    ("Face Value Split Rs 10 To Rs 2", "split", 0.2),
    ("Bonus Shares In The Ratio Of 1:2", "bonus", 2 / 3),
])
def test_subject_parsing(subject, kind, value):
    got = {k: v for k, v in corpactions.parse_subject(subject)}
    assert kind in got, f"{subject!r} -> {got}"
    assert got[kind] == pytest.approx(value)


def test_dividend_parsing_is_not_confused_by_ratios():
    got = corpactions.parse_subject(
        "Annual General Meeting / Dividend - Rs 5 Per Share / Bonus 1:2")
    kinds = dict(got)
    assert kinds["dividend"] == pytest.approx(5.0)
    assert kinds["bonus"] == pytest.approx(2 / 3)


# ------------------------------------------------------------------ returns
def test_returns_are_plausible():
    r = P.load("returns")
    n = r.notna().sum().sum()
    assert n > 4_000_000, "too few returns to backtest"
    # NSE runs circuit bands on almost everything, so a genuine daily move past
    # 50% is rare. A high rate here means unadjusted actions are leaking through.
    assert (r.abs() > 0.5).sum().sum() / n < 1e-4
    assert 0.01 < r.stack().std() < 0.06


def test_returns_use_adjusted_prices_not_raw(close):
    """Guards against the returns column silently reverting to close/prev_close.

    The raw ratio is what the bhavcopy hands you and it is wrong on every ex-date.
    """
    raw = P.load("close_unadj")
    naive = (raw / raw.ffill().shift(1) - 1.0)
    r = P.load("returns")
    naive_bad = int((naive.abs() > 0.4).sum().sum())
    real_bad = int((r.abs() > 0.4).sum().sum())
    assert naive_bad > 500, "no large raw jumps at all -- the feed changed"
    assert real_bad < naive_bad / 2, (
        f"adjusted returns carry {real_bad} large jumps against {naive_bad} raw; "
        "the adjustment is not being applied")


# ------------------------------------------------------------------ survivorship
def test_delistings_are_spread_across_the_window(close):
    """Real delistings happen every year. A cluster is a feed gap, not history."""
    last = close.apply(lambda c: c.last_valid_index())
    dead = last[last < close.index[-1] - pd.Timedelta(days=90)]
    assert len(dead) > 300, f"only {len(dead)} dead names -- survivorship is not solved"

    by_year = dead.dt.year.value_counts()
    years = range(close.index[0].year, close.index[-1].year)
    assert all(by_year.get(y, 0) > 0 for y in years), \
        f"years with zero delistings: {[y for y in years if by_year.get(y, 0) == 0]}"
    # No single year may hold more than a third of them.
    assert by_year.max() / len(dead) < 0.33, "delistings cluster in one year"


def test_names_that_died_keep_their_history(close):
    """A delisted name must have a real series, not a stub."""
    last = close.apply(lambda c: c.last_valid_index())
    dead = last[last < pd.Timestamp("2020-01-01")].index
    lengths = close[list(dead)].notna().sum()
    assert lengths.median() > 250, "delisted names carry almost no history"


# ------------------------------------------------------------------ universe
def test_universe_excludes_fund_units(meta):
    """CANARY. NSE lists ETFs in the same EQ series as shares.

    LIQUIDBEES is a liquid-fund unit whose price barely moves by construction and
    which clears any turnover filter. Left in, it is a free zero-volatility name
    that every volatility hypothesis would find.
    """
    from alphascout.data.universe import load_mask
    funds = set(meta.loc[meta["asset_class"] != "equity", "security_id"])
    assert "LIQUIDBEES" in funds and "NIFTYBEES" in funds, \
        "known ETFs are not classified as fund units"
    for name in CFG.universe_sizes:
        try:
            mask = load_mask(name, "nse")
        except FileNotFoundError:
            pytest.skip("universe not built")
        present = [c for c in mask.columns if c in funds and mask[c].any()]
        assert not present, f"{name} admits fund units: {present[:5]}"


def test_universe_is_point_in_time():
    from alphascout.data.universe import load_mask
    for name in CFG.universe_sizes:
        try:
            mask = load_mask(name, "nse").loc[CFG.train_start:]
        except FileNotFoundError:
            pytest.skip("universe not built")
        close = P.load("close").loc[CFG.train_start:]
        orphan = (mask & close.isna()).sum().sum() / mask.sum().sum()
        assert orphan < 0.05, f"{name}: {orphan:.1%} of members have no price"
        counts = mask.sum(axis=1)
        live = counts[counts > 0]
        assert live.std() / live.mean() < 0.5, f"{name}: size wildly unstable"


def test_universe_never_admits_an_ineligible_name():
    """Regression: pandas nlargest pads a short result with NaN entries.

    When fewer than n names clear the eligibility filter, `scores.nlargest(n)`
    returns the eligible ones PLUS enough leftover NaN entries, in column order,
    to reach n. Every warm-up month therefore admitted the alphabetically first
    n columns -- unpriced names, ETFs, anything -- and selection had nothing to
    do with liquidity. Selecting on a padded rank is not a small error: it sits
    underneath every hypothesis rather than inside one.
    """
    import numpy as np
    padded = pd.Series([np.nan, 1.0, np.nan], index=["AAA", "REAL", "BBB"])
    assert list(padded.nlargest(3).index) != ["REAL"], \
        "pandas no longer pads nlargest; the dropna() guard can be revisited"

    from alphascout.data.universe import load_mask
    adv = P.load("adv20")
    for name in CFG.universe_sizes:
        try:
            mask = load_mask(name, "nse")
        except FileNotFoundError:
            pytest.skip("universe not built")
        # Membership is decided on the rebalance date and held for the month, so
        # a name may lose its bar mid-month (a halt, a delisting) -- that is
        # fine. What must never happen is being SELECTED without one.
        entry = mask & ~mask.shift(1, fill_value=False)
        orphan = int((entry & adv.shift(1).isna()).sum().sum())
        assert orphan == 0, f"{name}: {orphan:,} members were selected with no adv20"


def test_universe_membership_is_fixed_within_a_month():
    """Membership is decided before the month and held. Intra-month churn is a leak."""
    from alphascout.data.universe import load_mask
    try:
        mask = load_mask("top500", "nse")
    except FileNotFoundError:
        pytest.skip("universe not built")
    changes = mask.astype(int).diff().abs().sum(axis=1)
    changed_days = changes[changes > 0].index
    per_month = pd.Series(1, index=changed_days).groupby(
        changed_days.to_period("M")).sum()
    assert per_month.max() <= 1, \
        f"universe changed more than once in a month: {per_month[per_month > 1].head()}"
