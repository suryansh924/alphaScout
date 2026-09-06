"""Phase 0 data-quality report.

Read this before trusting the panel. It answers, with numbers: how big is the
usable cross-section over time, is the split correction actually working, do
fundamentals respect their filing dates, and how bad is survivorship.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from alphascout.config import HOLDOUT_START, RAW, TRAIN_START
from alphascout.data import panel as P

pd.set_option("display.width", 120)


def section(t: str) -> None:
    print(f"\n{'='*70}\n{t}\n{'='*70}")


def main() -> None:
    close = P.load("close")
    section("PANEL SHAPE")
    print(f"dates    {close.index[0].date()} -> {close.index[-1].date()}  ({len(close)} days)")
    print(f"symbols  {len(close.columns)}")
    print(f"density  {close.notna().mean().mean():.1%} of cells populated")

    section("CROSS-SECTION OVER TIME  (names with a live price)")
    live = close.notna().sum(axis=1)
    for yr in range(close.index[0].year, close.index[-1].year + 1):
        s = live[live.index.year == yr]
        if len(s):
            tag = "  <- holdout" if yr >= int(HOLDOUT_START[:4]) else ""
            print(f"  {yr}: {s.mean():6.0f}{tag}")

    section("SPLIT CORRECTION")
    splits = pd.read_parquet(RAW / "stock_splits.parquet")
    splits["effective_date"] = pd.to_datetime(splits["effective_date"])
    splits["ratio"] = splits["split_to"] / splits["split_from"]
    cu, vol = P.load("close_unadj"), P.load("volume")
    dates = close.index
    big = splits[(splits.ratio >= 2)
                 & splits.effective_date.between(dates[30], dates[-30])
                 & splits.symbol.isin(close.columns)]
    raw_j, fix_j, ratios = [], [], []
    for _, r in big.iterrows():
        i = dates.searchsorted(r.effective_date)
        if not (25 < i < len(dates) - 25):
            continue
        vals = []
        for series in (close[r.symbol] * vol[r.symbol], cu[r.symbol] * vol[r.symbol]):
            pre, post = series.iloc[i-20:i].median(), series.iloc[i:i+20].median()
            vals.append(post / pre if (np.isfinite(pre) and np.isfinite(post) and pre > 0)
                        else np.nan)
        if not any(np.isnan(v) for v in vals):
            raw_j.append(vals[0]); fix_j.append(vals[1]); ratios.append(r.ratio)
    print(f"  splits tested: {len(fix_j)}")
    if fix_j:
        # The test is NOT "corrected ~ 1.0": dollar volume genuinely runs hot
        # before a split and cools after, so ~0.8 is expected. The test is that
        # the corrected jump does not SCALE WITH THE SPLIT RATIO. If the factor
        # were wrong the error would track the ratio; if it is right, the
        # residual is flat across ratios.
        d = pd.DataFrame({"ratio": ratios, "raw": raw_j, "fixed": fix_j})
        print(f"  {'ratio':>7} {'n':>4} {'RAW jump':>10} {'FIXED jump':>11}")
        for rt, g in d.groupby("ratio"):
            if len(g) >= 4:
                print(f"  {rt:6.0f}:1 {len(g):4d} {g.raw.median():10.2f} {g.fixed.median():11.2f}")
        corr = np.corrcoef(np.log(d.ratio), np.log(d.fixed))[0, 1]
        raw_corr = np.corrcoef(np.log(d.ratio), np.log(d.raw))[0, 1]
        print(f"  corr(log split ratio, log jump):  RAW {raw_corr:+.2f}   FIXED {corr:+.2f}")
        print("  RAW should be strongly positive; FIXED should be near zero.")

    section("FUNDAMENTALS / LOOKAHEAD")
    rep = pd.read_parquet(RAW / "financial_reports.parquet")
    gap = (pd.to_datetime(rep.filing_date, errors="coerce")
           - pd.to_datetime(rep.date, errors="coerce")).dt.days.dropna()
    print(f"  reports: {len(rep):,}   with filing_date: {rep.filing_date.notna().sum():,} "
          f"({rep.filing_date.notna().mean():.1%} of rows)")
    usable = (gap >= 5).sum()
    print(f"  of those, gap >= 5d (a real filing date): {usable:,} "
          f"({usable/len(rep):.1%} of all rows) -- the rest fall back to the 45d lag")
    print(f"  filing_date - fiscal_date:  median {gap.median():.0f}d  "
          f"p10 {gap.quantile(.1):.0f}d  p90 {gap.quantile(.9):.0f}d")
    oi = P.load("operating_income")
    print("\n  operating_income coverage by year (all symbols):")
    for y in range(int(TRAIN_START[:4]), 2026):
        blk = oi.loc[str(y)]
        if len(blk):
            tag = "  <- holdout" if y >= int(HOLDOUT_START[:4]) else ""
            print(f"    {y}: {blk.notna().mean(axis=1).mean():5.1%}{tag}")

    section("RETURNS")
    r = P.load("returns")
    print(f"  daily mean {r.stack().mean():+.5f}   std {r.stack().std():.4f}")
    print(f"  |r| > 50%: {(r.abs() > .5).sum().sum():,} cells "
          f"({(r.abs() > .5).sum().sum() / r.notna().sum().sum():.4%})")

    section("SURVIVORSHIP")
    last = close.apply(lambda c: c.last_valid_index())
    dead = last[last < close.index[-1] - pd.Timedelta(days=30)]
    print(f"  symbols whose price series ends early: {len(dead)} / {len(close.columns)}")
    if len(dead):
        print(f"  by year: {dict(sorted(dead.dt.year.value_counts().items()))}")
    print("  Delistings would spread across all years. A cluster in one or two")
    print("  months is a feed gap, and means NO delisted coverage.")

    section("IN-UNIVERSE QUALITY  (what actually gets backtested)")
    try:
        from alphascout.data.universe import load_mask
        u = load_mask("top1000").loc[TRAIN_START:HOLDOUT_START]
        ru = P.load("returns").loc[TRAIN_START:HOLDOUT_START].where(u)
        st = ru.stack()
        print(f"  daily return std in-universe: {st.std():.4f}  "
              f"(annualised {st.std()*np.sqrt(252):.1%})")
        print(f"  |r| > 25%: {(ru.abs() > .25).sum().sum():,} cells "
              f"({(ru.abs() > .25).sum().sum()/ru.notna().sum().sum():.4%})")
        for f in ("operating_income", "total_assets", "market_cap"):
            m = P.load(f).loc[TRAIN_START:HOLDOUT_START].where(u)
            print(f"  {f:<18} in-universe coverage: {m.notna().sum().sum()/u.sum().sum():.1%}")
    except FileNotFoundError:
        print("  (universe not built)")

    try:
        from alphascout.data.universe import load_mask
        section("UNIVERSE")
        m = load_mask("top1000")
        c = m.sum(axis=1)
        c = c[c > 0]
        print(f"  members/day: mean {c.mean():.0f}  min {c.min()}  max {c.max()}")
        turn = (m.astype(int).diff().abs().sum(axis=1) / 2)
        print(f"  monthly churn: {turn[turn > 0].mean():.0f} names per rebalance")
    except FileNotFoundError:
        print("\n(universe not built yet)")


if __name__ == "__main__":
    main()
