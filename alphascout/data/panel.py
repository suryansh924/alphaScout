"""US vendor pulls -> aligned (date x ticker) matrices. The SECONDARY panel.

NSE is the primary market (see panel_nse.py); this one is kept as a transfer
check -- does a result found on Indian equities survive on US equities. Its
survivorship story is materially worse: the vendor catalog carries effectively
no delisted names, so no absolute claim can rest on it.

Three corrections happen here, and each one is a lookahead or a bias if skipped.

1. SPLITS. LSE returns `close` back-adjusted for splits but `volume` as traded.
   So `close * volume` understates true dollar volume by the cumulative split
   factor on every date before a split -- which penalises exactly the names that
   split, the historically liquid ones. We rebuild an unadjusted close from
   stock_splits and use that for every liquidity calculation.

2. DIVIDENDS. `close` is split-adjusted only, not total-return. Returns add the
   dividend back on its ex-date, converted into split-adjusted units.

3. FUNDAMENTALS. financial_reports carries both `date` (fiscal period end) and
   `filing_date` (when it became public). We key on filing_date. Using `date` is
   the classic lookahead bug -- it would let a backtest read Q3 numbers weeks
   before they existed.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from alphascout.config import FUNDAMENTAL_LAG_DAYS, MIN_FILING_GAP_DAYS, RAW, market

CFG = market("us")
PANEL = CFG.panel
MIN_SYMBOLS_PER_DAY = CFG.min_symbols_per_day
WARMUP_START, END = CFG.warmup_start, CFG.end
PRICE_FLOOR, PRICE_CEIL = CFG.price_floor, CFG.price_ceil
MAX_ABS_RETURN = CFG.max_abs_return

# Bad-tick guards. The vault carries occasional corrupt prices ($0.01 for a $33
# stock, $66,400,000 for a $37 one). They are rare (~0.02% of cells) but they
# dominate every moment: untreated they push the daily return std to 2.03 versus
# 0.034 trimmed. Splits are already handled, so `close` is continuous and a
# large one-day move that immediately reverses is a tick, not a corporate event.
SPIKE_LOG = np.log(4.0)
MAX_DIV_YIELD = 0.25      # a single dividend above this share of price is corrupt


def clean_prices(mats: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict]:
    """Mask implausible prices and one-day spike-and-revert ticks.

    A genuine jump that persists (biotech readout, takeout) is kept: only moves
    that reverse the next day are removed.
    """
    close = mats["close"]
    out_of_band = (close <= PRICE_FLOOR) | (close > PRICE_CEIL)

    lr = np.log(close.where(close > 0)).diff()
    nxt = lr.shift(-1)
    spike = (lr.abs() > SPIKE_LOG) & (nxt.abs() > SPIKE_LOG) & (np.sign(lr) != np.sign(nxt))

    bad = (out_of_band | spike.fillna(False)) & close.notna()
    stats = {"out_of_band": int(out_of_band.sum().sum()),
             "spikes": int((spike.fillna(False) & close.notna()).sum().sum()),
             "total_masked": int(bad.sum().sum()),
             "pct": float(bad.sum().sum() / max(close.notna().sum().sum(), 1))}
    for k in ("open", "high", "low", "close", "volume"):
        mats[k] = mats[k].mask(bad)
    return mats, stats


# ------------------------------------------------------------------ helpers
def _load(name: str) -> pd.DataFrame:
    p = RAW / f"{name}.parquet"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing -- run `python -m alphascout.data.download`")
    return pd.read_parquet(p)


def _as_dict(v) -> dict:
    if isinstance(v, dict):
        return v
    if isinstance(v, str):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return {}
    return {}


# ------------------------------------------------------------------ splits
def split_factors(splits: pd.DataFrame, dates: pd.DatetimeIndex,
                  symbols: list[str]) -> pd.DataFrame:
    """Cumulative future split factor per (date, symbol).

    factor(t) = product of ratios for every split with effective_date > t.
    unadjusted_price(t) = adjusted_price(t) * factor(t).
    """
    f = pd.DataFrame(1.0, index=dates, columns=symbols, dtype="float64")
    if splits.empty:
        return f
    s = splits.copy()
    s["effective_date"] = pd.to_datetime(s["effective_date"])
    s["ratio"] = s["split_to"].astype(float) / s["split_from"].astype(float)
    s = s[(s["ratio"] > 0) & s["symbol"].isin(symbols)]

    for sym, grp in s.groupby("symbol"):
        col = np.ones(len(dates), dtype="float64")
        for eff, ratio in zip(grp["effective_date"], grp["ratio"]):
            col[dates < eff] *= ratio     # every date before the split scales up
        f[sym] = col
    return f


# ------------------------------------------------------------------ returns
def total_returns(close_adj: pd.DataFrame, dividends: pd.DataFrame,
                  factors: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """(close_t + div_t) / close_{t-1} - 1, with dividends in adjusted units.

    Two guards, both needed because of real defects in the source:

    * A dividend larger than MAX_DIV_YIELD of the price is dropped. ALT carries a
      $291.00 dividend against a $1.13 unadjusted price; scaled by its 0.033
      reverse-split factor that becomes $8,730 and prints a 26,458% daily return.
    * A surviving return beyond MAX_ABS_RETURN is masked. These are back-adjust-
      ment breaks on heavily reverse-split microcaps (SUNE closes 3.40 then
      670.00 on consecutive days) where the vault's adjusted series disagrees
      with its own splits table. In a liquid universe a >300% day is always bad
      data, never a real move.
    """
    div = pd.DataFrame(0.0, index=close_adj.index, columns=close_adj.columns)
    if not dividends.empty:
        d = dividends.copy()
        d["effective_date"] = pd.to_datetime(d["effective_date"])
        d = d[d["symbol"].isin(close_adj.columns)]
        d = d[d["effective_date"].isin(close_adj.index)]
        d = d.groupby(["effective_date", "symbol"])["dividend_amount"].sum().unstack()
        d = d.reindex(index=close_adj.index, columns=close_adj.columns).fillna(0.0)
        # dividend_amount is as-paid; convert to the split-adjusted price scale.
        div = d / factors
        implausible = div > (MAX_DIV_YIELD * close_adj)
        div = div.mask(implausible, 0.0)
    prev = close_adj.shift(1)
    r = ((close_adj + div) / prev - 1.0).replace([np.inf, -np.inf], np.nan)
    extreme = r.abs() > MAX_ABS_RETURN
    stats = {"dividends_dropped": int(implausible.sum().sum()) if not dividends.empty else 0,
             "returns_masked": int(extreme.sum().sum())}
    return r.mask(extreme), stats


# ------------------------------------------------------------------ fundamentals
def _extract(reports: pd.DataFrame, report_type: str, field: str) -> pd.DataFrame:
    """Long (filing_date, symbol, value) for one line item, keyed on filing_date."""
    r = reports[reports["report_type"] == report_type].copy()
    if r.empty:
        return pd.DataFrame(columns=["known_at", "symbol", "value"])
    r["value"] = [_as_dict(v).get(field) for v in r["data"]]
    r = r[r["value"].notna()]

    fiscal = pd.to_datetime(r["date"], errors="coerce")
    filed = (pd.to_datetime(r["filing_date"], errors="coerce")
             if "filing_date" in r.columns
             else pd.Series(pd.NaT, index=r.index))
    # Fall back to a conservative lag only where the filing date is missing.
    # filing_date is present on only ~28% of rows, and about half of those equal
    # the fiscal period end -- a placeholder, not a filing. Trusting those would
    # make a report readable weeks before it was public. Accept filing_date only
    # when it postdates the period end by a real margin; otherwise fall back to
    # the conservative statutory lag.
    plausible = filed.notna() & ((filed - fiscal).dt.days >= MIN_FILING_GAP_DAYS)
    r["known_at"] = fiscal + pd.Timedelta(days=FUNDAMENTAL_LAG_DAYS)
    r.loc[plausible, "known_at"] = filed[plausible]
    r = r[r["known_at"].notna()]
    return r[["known_at", "symbol", "value"]].astype({"value": "float64"})


def verify_shares_are_split_adjusted(long: pd.DataFrame, splits: pd.DataFrame,
                                     sample: int = 200) -> float:
    """Fraction of split events where the reported share count jumps with the split.

    The vault reports `weightedAverageShsOut` ALREADY restated into current
    split-adjusted terms -- AAPL runs 19.82B (FY2018) -> 18.47B (FY2019) ->
    17.35B (FY2020) across its 4:1 split, a smooth buyback decline with no jump.
    So share counts pair with ADJUSTED close and must NOT be rescaled; doing so
    put AAPL's Oct-2019 market cap at $4.75T against a true ~$1.1T.

    This returns the share of splits where a jump IS visible, so the assumption
    is checked rather than trusted. A high value means the source changed
    convention and market_cap needs restating again.
    """
    if splits.empty or long.empty:
        return 0.0
    sp = splits.copy()
    sp["effective_date"] = pd.to_datetime(sp["effective_date"])
    sp["ratio"] = sp["split_to"].astype(float) / sp["split_from"].astype(float)
    sp = sp[sp["ratio"] >= 2]

    jumped = tested = 0
    for sym, g in long.groupby("symbol"):
        ev = sp[sp["symbol"] == sym]
        if ev.empty:
            continue
        g = g.sort_values("known_at")
        for eff, ratio in zip(ev["effective_date"], ev["ratio"]):
            before = g[g["known_at"] < eff]["value"]
            after = g[g["known_at"] >= eff]["value"]
            if before.empty or after.empty or before.iloc[-1] <= 0:
                continue
            tested += 1
            if after.iloc[0] / before.iloc[-1] > 1 + (ratio - 1) / 2:
                jumped += 1
            if tested >= sample:
                return jumped / tested
    return jumped / tested if tested else 0.0


def fundamental_panel(reports: pd.DataFrame, report_type: str, field: str,
                      dates: pd.DatetimeIndex, symbols: list[str]) -> pd.DataFrame:
    """As-known-on-date matrix: step function forward-filled from filing_date.

    """
    long = _extract(reports, report_type, field)
    long = long[long["symbol"].isin(symbols)]
    if long.empty:
        return pd.DataFrame(np.nan, index=dates, columns=symbols, dtype="float32")
    long = long.sort_values("known_at").drop_duplicates(["known_at", "symbol"], keep="last")
    wide = long.pivot(index="known_at", columns="symbol", values="value")
    # Union the filing dates into the calendar, forward-fill, then restrict back.
    idx = dates.union(pd.DatetimeIndex(wide.index))
    wide = wide.reindex(index=idx).ffill().reindex(index=dates)
    return wide.reindex(columns=symbols).astype("float32")


# ------------------------------------------------------------------ build
def build() -> dict[str, pd.DataFrame]:
    candles = _load("candles")
    candles["ts"] = pd.to_datetime(candles["ts"])
    candles = candles[(candles["ts"] >= WARMUP_START) & (candles["ts"] <= END)]

    # Trading calendar: days where a real cross-section actually traded.
    per_day = candles.groupby("ts")["symbol"].nunique()
    dates = pd.DatetimeIndex(sorted(per_day[per_day >= MIN_SYMBOLS_PER_DAY].index))
    symbols = sorted(candles["symbol"].unique())
    print(f"panel grid: {len(dates)} dates x {len(symbols)} symbols")

    def wide(col: str) -> pd.DataFrame:
        m = candles.pivot_table(index="ts", columns="symbol", values=col, aggfunc="last")
        return m.reindex(index=dates, columns=symbols).astype("float32")

    out: dict[str, pd.DataFrame] = {c: wide(c) for c in
                                    ("open", "high", "low", "close", "volume")}

    out, clean_stats = clean_prices(out)
    print(f"cleaned: {clean_stats['total_masked']:,} cells masked "
          f"({clean_stats['pct']:.3%}) -- {clean_stats['out_of_band']:,} out of band, "
          f"{clean_stats['spikes']:,} spike-and-revert")

    factors = split_factors(_load("stock_splits"), dates, symbols)
    out["close_unadj"] = (out["close"] * factors).astype("float32")

    returns, ret_stats = total_returns(out["close"], _load("dividends"), factors)
    out["returns"] = returns.astype("float32")
    print(f"returns: dropped {ret_stats['dividends_dropped']:,} implausible dividends, "
          f"masked {ret_stats['returns_masked']:,} extreme returns")
    out["vwap"] = ((out["high"] + out["low"] + out["close"]) / 3.0).astype("float32")

    # Liquidity uses UNADJUSTED price against as-traded volume.
    dollar_vol = out["close_unadj"] * out["volume"]
    out["adv20"] = dollar_vol.rolling(20, min_periods=15).mean().astype("float32")

    reports = _load("financial_reports")
    shares = fundamental_panel(reports, "income", "weightedAverageShsOut", dates, symbols)
    # The source restates share counts into current split-adjusted terms, so they
    # pair with ADJUSTED close and must not be rescaled. Checked, not assumed:
    frac = verify_shares_are_split_adjusted(
        _extract(reports, "income", "weightedAverageShsOut"), _load("stock_splits"))
    if frac > 0.25:
        print(f"WARNING: {frac:.0%} of splits show a jump in reported share counts -- "
              "the source may no longer pre-adjust them; market_cap needs restating")
    else:
        print(f"shares: pre-adjusted by source (only {frac:.0%} of splits show a jump)")
    out["market_cap"] = (shares * out["close"]).astype("float32")
    out["operating_income"] = fundamental_panel(reports, "income", "operatingIncome",
                                                dates, symbols)
    out["total_assets"] = fundamental_panel(reports, "balance", "totalAssets", dates, symbols)
    out["total_liabilities"] = fundamental_panel(reports, "balance", "totalLiabilities",
                                                 dates, symbols)

    PANEL.mkdir(parents=True, exist_ok=True)
    for name, m in out.items():
        m.to_parquet(PANEL / f"{name}.parquet")
    _write_sector_map(symbols)
    print(f"wrote {len(out)} matrices to {PANEL}")
    return out


def _write_sector_map(symbols: list[str]) -> None:
    """Static sector/industry map.

    company_profiles is a current snapshot with no date column, so sector here is
    NOT point-in-time. Sectors change rarely, so this is an accepted limitation --
    it is recorded in the README rather than silently ignored. Note that
    market_cap from this table is NOT used anywhere: it is a 2026 value and would
    be a lookahead if applied to historical dates.
    """
    prof = _load("company_profiles")
    keep = [c for c in ("symbol", "sector", "industry", "is_etf", "is_fund", "is_adr")
            if c in prof.columns]
    m = prof[keep].drop_duplicates("symbol")
    m = m[m["symbol"].isin(symbols)].reset_index(drop=True)
    m["sector_id"] = pd.factorize(m["sector"])[0]
    m["subindustry_id"] = pd.factorize(m["industry"])[0]
    m.to_parquet(PANEL / "sector_map.parquet", index=False)
    print(f"sector map: {len(m)} symbols, {m['sector'].nunique()} sectors, "
          f"{m['industry'].nunique()} industries")


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(PANEL / f"{name}.parquet")


def load_market(name: str, mkt: str | None = None) -> pd.DataFrame:
    """Market-agnostic panel read. Defaults to the primary market (NSE)."""
    return pd.read_parquet(market(mkt).panel / f"{name}.parquet")


if __name__ == "__main__":
    build()
