"""Phase 0 acceptance tests for the SECONDARY (US) panel.

The primary market is NSE; see test_panel_nse.py.

The guide's Phase 0 gate is: a (date x ticker) matrix of adjusted closes with no
lookahead, and a known survivorship story. These tests are the machine-checkable
half of that. `test_fundamentals_never_precede_filing` is the Phase 0 analogue of
the Phase 2 canary -- if it ever passes trivially, the guard has been removed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphascout.config import RAW, market
from alphascout.data import panel as P

CFG = market("us")
PANEL, UNIVERSE, TRAIN_START = CFG.panel, CFG.universe, CFG.train_start

pytestmark = pytest.mark.skipif(
    not (PANEL / "close.parquet").exists(),
    reason="panel not built; run `python -m alphascout.data.panel`",
)


@pytest.fixture(scope="module")
def close():
    return P.load("close")


def test_panel_shape_and_dtype(close):
    assert close.index.is_monotonic_increasing
    assert close.index.is_unique
    assert close.dtypes.unique().tolist() == [np.dtype("float32")]
    assert len(close.columns) > 500, "cross-section too thin to rank on"


def test_no_duplicate_dates_or_symbols(close):
    assert not close.index.duplicated().any()
    assert not close.columns.duplicated().any()


def test_returns_are_plausible():
    r = P.load("returns")
    # A daily equity return outside +-100% is almost always an unhandled split.
    extreme = (r.abs() > 1.0).sum().sum()
    assert extreme / r.notna().sum().sum() < 1e-4, f"{extreme} extreme daily returns"


def test_dollar_volume_continuous_across_splits():
    """The bug this project's panel exists to fix.

    LSE gives split-adjusted close and as-traded volume, so raw close*volume
    jumps by the split ratio. adv20 is built from close_unadj and must not.
    """
    splits = pd.read_parquet(RAW / "stock_splits.parquet")
    close_unadj, volume = P.load("close_unadj"), P.load("volume")
    dates = close_unadj.index

    splits = splits.copy()
    splits["effective_date"] = pd.to_datetime(splits["effective_date"])
    splits["ratio"] = splits["split_to"] / splits["split_from"]
    big = splits[(splits["ratio"] >= 2)
                 & splits["effective_date"].between(dates[30], dates[-30])
                 & splits["symbol"].isin(close_unadj.columns)]
    assert len(big) > 0, "no in-window splits to test against"

    checked, jumps = 0, []
    for _, row in big.iterrows():
        sym, eff = row["symbol"], row["effective_date"]
        i = dates.searchsorted(eff)
        if i < 25 or i > len(dates) - 25:
            continue
        dv = close_unadj[sym] * volume[sym]
        pre, post = dv.iloc[i - 20:i].median(), dv.iloc[i:i + 20].median()
        if not (np.isfinite(pre) and np.isfinite(post)) or pre <= 0:
            continue
        checked += 1
        jumps.append((row["ratio"], post / pre))
    assert checked >= 20, "not enough splits actually verified"

    # The test is NOT that the jump is ~1.0: dollar volume genuinely runs hot
    # before a split and cools after, so ~0.8 is expected and healthy. The test
    # is that the jump no longer SCALES WITH THE SPLIT RATIO -- a wrong factor
    # leaves an error proportional to the ratio.
    ratio = np.log([j[0] for j in jumps])
    jump = np.log([j[1] for j in jumps])
    corr = float(np.corrcoef(ratio, jump)[0, 1])
    assert abs(corr) < 0.3, (
        f"corrected dollar-volume jump still tracks the split ratio (corr={corr:+.2f}); "
        "split factors are wrong")


def test_fundamentals_never_precede_filing():
    """No value may appear in the panel before its filing_date."""
    reports = pd.read_parquet(RAW / "financial_reports.parquet")
    oi = P.load("operating_income")
    long = P._extract(reports, "income", "operatingIncome")
    long = long[long["symbol"].isin(oi.columns)]
    assert not long.empty

    first_known = long.groupby("symbol")["known_at"].min()
    violations = []
    for sym, known in first_known.items():
        col = oi[sym].dropna()
        if col.empty:
            continue
        if col.index[0] < known - pd.Timedelta(days=1):
            violations.append((sym, col.index[0], known))
    assert not violations, f"fundamentals visible before filing: {violations[:5]}"


def test_placeholder_filing_dates_fall_back_to_the_lag():
    """Guards the specific lookahead the guide calls the classic bug.

    Only ~28% of rows carry a filing_date and about half of those equal the
    fiscal period end -- a placeholder. Believing one would make a report
    readable weeks before it was public.
    """
    from alphascout.config import FUNDAMENTAL_LAG_DAYS, MIN_FILING_GAP_DAYS

    synthetic = pd.DataFrame({
        "report_type": ["income"] * 3,
        "symbol": ["REAL", "PLACEHOLDER", "MISSING"],
        "date": pd.to_datetime(["2020-03-31"] * 3),          # fiscal period end
        "filing_date": pd.to_datetime(["2020-05-08", "2020-03-31", None]),
        "data": [{"operatingIncome": 1.0}] * 3,
    })
    got = P._extract(synthetic, "income", "operatingIncome").set_index("symbol")["known_at"]
    fallback = pd.Timestamp("2020-03-31") + pd.Timedelta(days=FUNDAMENTAL_LAG_DAYS)

    assert got["REAL"] == pd.Timestamp("2020-05-08"), "a real filing date was not used"
    assert got["PLACEHOLDER"] == fallback, "filing_date == fiscal date was believed"
    assert got["MISSING"] == fallback, "a null filing date did not fall back"

    # And the real table must actually exercise both branches.
    reports = pd.read_parquet(RAW / "financial_reports.parquet")
    r = reports[reports["report_type"] == "income"]
    gap = (pd.to_datetime(r["filing_date"], errors="coerce")
           - pd.to_datetime(r["date"], errors="coerce")).dt.days
    assert (gap < MIN_FILING_GAP_DAYS).sum() > 0, "no placeholders -- re-check the rule"
    assert (gap >= MIN_FILING_GAP_DAYS).sum() > 0, "no real filing dates found"


def test_universe_is_point_in_time():
    import glob
    files = glob.glob(str(UNIVERSE / "*.parquet"))
    if not files:
        pytest.skip("universe not built")
    mask = pd.read_parquet(files[0]).loc[TRAIN_START:]
    close = P.load("close").loc[TRAIN_START:]
    # Membership is fixed for a month, so a name can miss a bar mid-month
    # (a halt, or a masked bad tick). That is fine and the backtester holds no
    # position on those days -- but it must stay rare.
    orphan = (mask & close.isna()).sum().sum()
    rate = orphan / mask.sum().sum()
    assert rate < 0.10, f"{rate:.1%} of universe members have no price"
    counts = mask.sum(axis=1)
    live = counts[counts > 0]
    assert live.std() / live.mean() < 0.5, "universe size wildly unstable"


def test_market_cap_matches_known_value():
    """Anchors the split restatement of share counts.

    AAPL's market cap was ~$1.1T at end-Oct-2019 and ~$3.5-4.5T at end-2025. The
    FY2019 report states PRE-4:1-split shares, so a panel that forward-fills the
    raw count across the Aug-2020 split lands 4x low here.
    """
    mc = P.load("market_cap")
    if "AAPL" not in mc.columns:
        pytest.skip("AAPL not in panel")
    s = mc["AAPL"].dropna()

    v19 = s.loc["2019-10-01":"2019-11-30"]
    if len(v19):
        t = v19.mean() / 1e12
        assert 0.85 < t < 1.45, f"AAPL Oct-2019 market cap {t:.2f}T, expected ~1.1T"

    v25 = s.loc["2025-11-01":"2025-12-31"]
    if len(v25):
        t = v25.mean() / 1e12
        assert 2.5 < t < 6.0, f"AAPL end-2025 market cap {t:.2f}T, implausible"


def test_currency_fundamentals_not_split_scaled():
    """Only share counts get restated across splits; dollar amounts must not."""
    ta = P.load("total_assets")
    if "AAPL" not in ta.columns:
        pytest.skip("AAPL not in panel")
    v = ta["AAPL"].dropna()
    v = v.loc["2019-01-01":"2022-12-31"]
    if not len(v):
        pytest.skip("no coverage")
    # AAPL total assets ran ~$320-350bn through this period.
    b = v.mean() / 1e9
    assert 250 < b < 450, f"AAPL total assets {b:.0f}bn, expected ~320-350bn"
