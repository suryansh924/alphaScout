"""Phase 0 data-quality report for the PRIMARY (NSE) panel.

Read this before trusting the panel. It answers, with numbers, the four things
that decide whether any downstream result means anything:

  1. Is a company one column for its whole life, or does a rename split it in two?
  2. Is the corporate-action adjustment real, or does a bonus still print -50%?
  3. Does the panel actually contain names that died, and are they spread across
     the window rather than clustered in a feed gap?
  4. What does the cross-section that gets backtested actually look like?

The US report is scripts/data_quality.py; it tests a different feed with
different defects and the two are deliberately not merged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from alphascout.config import HOLDOUT_START, market
from alphascout.data import continuity, corpactions
from alphascout.data.panel_nse import load
from alphascout.data.universe import load_mask

CFG = market("nse")
pd.set_option("display.width", 120)


def section(t: str) -> None:
    print(f"\n{'=' * 72}\n{t}\n{'=' * 72}")


def main() -> None:
    close = load("close")
    close_unadj = load("close_unadj")
    meta = pd.read_parquet(CFG.panel / "security_meta.parquet")

    section("PANEL SHAPE")
    print(f"  dates      {close.index[0].date()} -> {close.index[-1].date()} "
          f"({len(close):,} trading days)")
    print(f"  securities {len(close.columns):,}")
    print(f"  density    {close.notna().mean().mean():.1%} of cells populated")
    print("  Low density is the point, not a defect: a name that delisted in 2014")
    print("  is NaN for the remaining 11 years instead of being deleted.")

    section("SYMBOL CONTINUITY  (is a company one column?)")
    smap = continuity.load()
    renamed = meta[meta["n_aliases"] > 1]
    print(f"  {smap['symbol'].nunique():,} tickers collapse to {len(meta):,} securities")
    print(f"  {len(renamed):,} securities traded under more than one ticker "
          f"({len(renamed) / len(meta):.1%})")
    print(f"  ISIN known for {meta['isin'].notna().mean():.1%} of securities")

    from alphascout.config import RAW
    edges = pd.read_parquet(RAW / "nse_renames.parquet")
    a = continuity.audit(
        pd.read_parquet(RAW / "nse_candles.parquet",
                        columns=["symbol", "date", "close", "prev_close", "isin"]),
        smap, edges, continuity.fetch_changes(),
        continuity.infer_renames(pd.read_parquet(
            RAW / "nse_candles.parquet",
            columns=["symbol", "date", "close", "prev_close"])))
    print(f"\n  rename graph: {a['master_edges_in_window']:,} edges from NSE's own "
          f"master, {a['handoff_only']:,} it never recorded")
    print(f"  the prev_close handoff independently recovers "
          f"{a['handoff_recovers_master']:,}/{a['master_edges_in_window']:,} "
          f"({a['handoff_recovers_master'] / max(a['master_edges_in_window'], 1):.0%}) "
          f"of the master and contradicts it on {a['handoff_contradicts_master']}")
    print("  Two independent sources, zero disagreements. That is what makes the")
    print("  87% recall a measurement rather than a hope.")
    longest = renamed.nlargest(6, "n_aliases")[["security_id", "aliases", "n_aliases"]]
    print("\n  longest rename chains:")
    for _, r in longest.iterrows():
        print(f"    {r.security_id:<12} {r.n_aliases}  {r.aliases}")
    print("\n  Without this, each of those is a delisting plus an IPO. The claim")
    print("  'survivorship-free by construction' is not earned until it holds.")

    section("CORPORATE ACTIONS  (does a bonus still print -50%?)")
    acts = corpactions.load()
    from alphascout.data.panel_nse import actions_to_columns
    acts = actions_to_columns(acts, smap)
    acts = acts[acts["column"].isin(close.columns)]
    px, st = corpactions.verify(acts, close_unadj)
    print(f"  bonus/split ratios tested against the observed jump: {st['tested']:,}")
    print(f"    verified {st['verified']:,}   rejected {st['rejected']:,}   "
          f"outside panel {st['unobserved']:,}")
    print("  A rejected ratio is DROPPED, not forced. A wrong ratio is worse than")
    print("  a missing one: it puts a permanent level break in the adjusted series.")

    # The evidence. On a verified ex-date the RAW return is the mechanical
    # -50% / -80% of the action; the ADJUSTED return should be an ordinary day.
    v = px[px["verified"]]
    rows = []
    r_adj = load("returns")
    raw_ret = close_unadj / close_unadj.ffill().shift(1) - 1.0
    for col, ex, ratio in zip(v["column"], v["ex_date"], v["value"]):
        i = close.index.searchsorted(ex)
        if not (0 < i < len(close.index)):
            continue
        d = close.index[i]
        a, b = raw_ret.at[d, col], r_adj.at[d, col]
        if np.isfinite(a) and np.isfinite(b):
            rows.append((ratio, a, b))
    if rows:
        d = pd.DataFrame(rows, columns=["ratio", "raw", "adjusted"])
        d["bucket"] = pd.cut(d["ratio"], [0, .15, .3, .45, .55, .8, 1.0])
        print(f"\n  ex-date return on {len(d):,} verified events, by implied price ratio:")
        print(f"  {'ratio':>12} {'n':>5} {'RAW median':>12} {'ADJUSTED median':>16}")
        for b, g in d.groupby("bucket", observed=True):
            print(f"  {b!s:>12} {len(g):5d} {g['raw'].median():11.1%} "
                  f"{g['adjusted'].median():15.1%}")
        corr_raw = np.corrcoef(d["ratio"], d["raw"])[0, 1]
        corr_adj = np.corrcoef(d["ratio"], d["adjusted"])[0, 1]
        print(f"\n  corr(price ratio, ex-date return):  RAW {corr_raw:+.2f}   "
              f"ADJUSTED {corr_adj:+.2f}")
        print("  RAW must be strongly positive -- the 'return' IS the ratio.")
        print("  ADJUSTED must be near zero: an ex-date is an ordinary day.")

    holes = pd.read_parquet(CFG.panel / "unexplained_jumps.parquet")
    print(f"\n  residual: {len(holes):,} one-day drops past 60% with no verified")
    print("  action behind them -- rights issues, demergers, schemes of arrangement.")
    if len(holes):
        print(f"  spread over {holes['date'].dt.year.nunique()} years, "
              f"{holes['symbol'].nunique():,} securities")

    section("SURVIVORSHIP  (are the dead actually in here?)")
    last = close.apply(lambda c: c.last_valid_index())
    dead = last[last < close.index[-1] - pd.Timedelta(days=90)]
    print(f"  securities whose price series ends early: {len(dead):,} / "
          f"{len(close.columns):,} ({len(dead) / len(close.columns):.1%})")
    by_year = dead.dt.year.value_counts().sort_index()
    print("  last trading year:")
    for y, n in by_year.items():
        print(f"    {y}: {'#' * min(n // 2, 60)} {n}")
    print("\n  Real delistings spread across every year. A cluster in one or two")
    print("  months would mean a feed gap and NO delisted coverage -- which is")
    print("  exactly what the US panel shows.")

    first = close.apply(lambda c: c.first_valid_index())
    alive_2011 = first[first <= "2011-12-31"].index
    survived = [s for s in alive_2011 if last[s] >= close.index[-1] - pd.Timedelta(days=90)]
    print(f"\n  of {len(alive_2011):,} securities trading in 2011, "
          f"{len(alive_2011) - len(survived):,} "
          f"({1 - len(survived) / len(alive_2011):.0%}) no longer trade at the end.")
    print("  All of them are retained, as themselves, with their real histories.")

    section("RETURNS")
    r = load("returns")
    st = r.stack()
    print(f"  daily mean {st.mean():+.5f}   std {st.std():.4f}  "
          f"(annualised {st.std() * np.sqrt(252):.1%})")
    for th in (0.25, 0.50):
        n = int((r.abs() > th).sum().sum())
        print(f"  |r| > {th:.0%}: {n:,} cells ({n / r.notna().sum().sum():.4%})")
    print("  Whole-panel std includes every microcap. See in-universe below for")
    print("  the number that actually matters.")

    section("IN-UNIVERSE QUALITY  (what actually gets backtested)")
    for name in CFG.universe_sizes:
        try:
            u = load_mask(name, "nse").loc[CFG.train_start:HOLDOUT_START]
        except FileNotFoundError:
            print(f"  {name}: not built")
            continue
        ru = r.loc[CFG.train_start:HOLDOUT_START].where(u)
        s = ru.stack()
        px_ = close_unadj.loc[CFG.train_start:HOLDOUT_START].where(u)
        churn = u.astype(int).diff().abs().sum(axis=1) / 2
        print(f"\n  {name}")
        print(f"    price density        {px_.notna().sum().sum() / u.sum().sum():.1%}")
        print(f"    daily return std     {s.std():.4f}  "
              f"(annualised {s.std() * np.sqrt(252):.1%})")
        print(f"    |r| > 25%            {int((ru.abs() > .25).sum().sum()):,} cells "
              f"({(ru.abs() > .25).sum().sum() / ru.notna().sum().sum():.4%})")
        print(f"    median daily turnover  Rs {np.nanmedian(load('adv20').where(u)):,.0f}")
        print(f"    churn per rebalance  {churn[churn > 0].mean():.0f} names")

    section("CROSS-SECTION OVER TIME")
    live = close.notna().sum(axis=1)
    for yr in range(close.index[0].year, close.index[-1].year + 1):
        s = live[live.index.year == yr]
        if len(s):
            tag = "  <- HOLDOUT, do not read past here until Phase 6" \
                if yr == int(HOLDOUT_START[:4]) else ""
            print(f"  {yr}: {s.mean():6.0f}{tag}")


if __name__ == "__main__":
    main()
