"""NSE bhavcopy -> aligned (date x security) matrices. The primary panel.

Columns are `security_id` from continuity.py, not raw tickers, so a company that
renames stays one continuous column instead of dying and being reborn.

The bhavcopy is a RAW tape. Every price in it is as-traded and nothing in it is
corporate-action adjusted -- including PrvsClsgPric, which is simply the previous
session's traded close. RELIANCE closes 1645.40 then 818.10 across its 2017 1:1
bonus and the file's prev_close on the ex-date row is 1645.40. So the adjustment
is ours to do, in corpactions.py, and it is verified event by event against the
price jump the market actually printed.

One field genuinely is a gift:

  TtlTrfVal   traded value in rupees, as traded. Liquidity needs no split
              un-adjustment at all, which is the single largest source of error
              in the US panel.

Five things happen here, and each is a lookahead or a bias if skipped.

1. IDENTITY.   Rows are keyed by security_id (continuity.py) before anything
               else, so a renamed company stays one column.
2. ADJUSTMENT. Verified bonus/split ratios build a cumulative factor; adjusted
               OHLC = raw x factor. `close_unadj` is kept for liquidity and the
               penny filter, which must see the price a rupee actually bought.
3. RETURNS.    Total return in adjusted units, dividends added on the ex-date.
4. BAD TICKS.  Out-of-band prices and one-day spike-and-revert, INR-scaled.
5. HOLES.      Rights, demergers and schemes are NOT adjusted -- they need an
               issue price or a resulting entity that free text cannot supply.
               Every unexplained one-day collapse is counted and written out, so
               the residual is a measured number and not an unknown.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from alphascout.config import RAW, market
from alphascout.data import continuity, corpactions

CFG = market("nse")

SPIKE_LOG = np.log(4.0)
MAX_STALE_DAYS = 5   # a return spanning a longer no-trade gap is not a daily return
JUMP_THRESHOLD = 0.40   # a one-day collapse past this is an event, not a move


def actions_to_columns(parsed: pd.DataFrame, smap: pd.DataFrame) -> pd.DataFrame:
    """Attach security_id to each corporate action by ticker, NOT by ex-date era.

    This is the opposite of how the candles are resolved, and the difference is
    load-bearing. The bhavcopy is a historical tape: a 2011 row says MUNDRAPORT
    because that is what traded in 2011. NSE's corporate-actions API is a
    CURRENT-view database: it reports Adani Ports' 2011 bonus under ADANIPORTS,
    and there is not one filing in the whole record under MUNDRAPORT. Same for
    PCBL (nothing under PHILIPCARB) and 63MOONS (nothing under FINANTECH).

    Applying the candles' date-aware era filter here therefore drops every action
    a renamed company filed BEFORE its rename -- 4,700 of 31,900 filings, and
    concentrated precisely on the renamed names that continuity.py exists to
    protect. Resolution is by ticker identity instead: the CA ticker is the
    terminal one, which is what security_id already is.

    A ticker held by two companies in turn resolves to the later one, matching
    the API's current-view semantics.
    """
    latest = (smap.sort_values("valid_to")
                  .drop_duplicates("symbol", keep="last")[["symbol", "security_id"]])
    return (parsed.merge(latest, on="symbol", how="left")
                  .rename(columns={"security_id": "column"}))


def clean_prices(mats: dict[str, pd.DataFrame], cfg) -> tuple[dict, dict]:
    """Mask out-of-band prices and one-day spike-and-revert ticks.

    A genuine jump that persists is kept; only a move that reverses the next day
    is treated as a tick. Splits are already handled by prev_close, so a large
    move here is either real or corrupt, never mechanical.
    """
    close = mats["close"]
    out_of_band = (close < cfg.price_floor) | (close > cfg.price_ceil)

    lr = np.log(close.where(close > 0)).diff()
    nxt = lr.shift(-1)
    spike = (lr.abs() > SPIKE_LOG) & (nxt.abs() > SPIKE_LOG) & (np.sign(lr) != np.sign(nxt))
    bad = (out_of_band | spike.fillna(False)) & close.notna()

    stats = {"out_of_band": int(out_of_band.sum().sum()),
             "spikes": int((spike.fillna(False) & close.notna()).sum().sum()),
             "total_masked": int(bad.sum().sum()),
             "pct": float(bad.sum().sum() / max(int(close.notna().sum().sum()), 1))}
    for k in ("open", "high", "low", "close", "prev_close", "volume", "turnover"):
        mats[k] = mats[k].mask(bad)
    return mats, stats


def total_returns(adj_close: pd.DataFrame, adj_div: pd.DataFrame,
                  cfg) -> tuple[pd.DataFrame, dict]:
    """(adj_close_t + adj_div_t) / adj_close_{t-1} - 1.

    Both legs are already in adjusted units, so a bonus ex-date reads as the
    real move (RELIANCE 2017-09-07: -0.6%) rather than the raw -50.3%.

    Two masks, and the second one matters more than it looks:

    * A return beyond +-max_abs_return. NSE runs circuit bands on almost
      everything, so a move that large is a residual unadjusted event -- a
      rights issue or a demerger -- not a price.
    * A return whose previous close is more than MAX_STALE_DAYS of trading
      earlier. That is a multi-week move wearing a daily return's clothes, and
      an illiquid name accumulates hundreds of them. Left in, they land in every
      volatility and reversal signal that reads the series.
    """
    prev = adj_close.ffill().shift(1)
    r = ((adj_close + adj_div) / prev - 1.0).replace([np.inf, -np.inf], np.nan)

    traded = adj_close.notna()
    pos = np.arange(len(adj_close.index))
    last_traded = traded.mul(pd.Series(pos, index=adj_close.index), axis=0) \
                        .where(traded).ffill().shift(1)
    stale = pd.DataFrame(pos[:, None] - last_traded.to_numpy() > MAX_STALE_DAYS,
                         index=adj_close.index, columns=adj_close.columns)

    extreme = r.abs() > cfg.max_abs_return
    drop = (extreme | stale) & r.notna()
    stats = {"extreme": int((extreme & r.notna()).sum().sum()),
             "stale": int((stale & r.notna()).sum().sum()),
             "masked": int(drop.sum().sum())}
    return r.mask(drop), stats


# ------------------------------------------------------------------ build
def build(cfg=CFG) -> dict[str, pd.DataFrame]:
    src = RAW / "nse_candles.parquet"
    if not src.exists():
        raise FileNotFoundError(
            f"{src} missing -- run `python -m alphascout.data.download_nse`")
    candles = pd.read_parquet(src)
    candles["date"] = pd.to_datetime(candles["date"])
    candles = candles[(candles["date"] >= cfg.warmup_start) & (candles["date"] <= cfg.end)]

    # 1. IDENTITY, before anything is pivoted.
    smap = continuity.load()
    candles = continuity.apply_map(candles, smap)
    n_tick, n_sec = candles["symbol"].nunique(), candles["security_id"].nunique()
    print(f"identity: {n_tick:,} tickers -> {n_sec:,} securities")

    # A rename day can carry both the old and the new ticker; keep the row with
    # the larger turnover so one security never gets two values on one date.
    candles = (candles.sort_values("turnover")
                      .drop_duplicates(["date", "security_id"], keep="last"))

    # Trading calendar: days where a real cross-section actually traded.
    per_day = candles.groupby("date")["security_id"].nunique()
    dates = pd.DatetimeIndex(sorted(per_day[per_day >= cfg.min_symbols_per_day].index))
    secs = sorted(candles["security_id"].unique())
    print(f"panel grid: {len(dates):,} dates x {len(secs):,} securities "
          f"({dates[0]:%Y-%m-%d} .. {dates[-1]:%Y-%m-%d})")

    def wide(col: str) -> pd.DataFrame:
        m = candles.pivot(index="date", columns="security_id", values=col)
        return m.reindex(index=dates, columns=secs).astype("float64")

    out = {c: wide(c) for c in
           ("open", "high", "low", "close", "prev_close", "volume", "turnover")}

    out, clean = clean_prices(out, cfg)
    print(f"cleaned: {clean['total_masked']:,} cells masked ({clean['pct']:.3%}) -- "
          f"{clean['out_of_band']:,} out of band, {clean['spikes']:,} spike-and-revert")

    # 2. ADJUSTMENT. Every ratio is checked against the observed ex-date jump
    # before it is allowed to move a price.
    acts = actions_to_columns(corpactions.load(), smap)
    acts = acts[acts["column"].isin(secs)]
    px, vstats = corpactions.verify(acts, out["close"])
    print(f"corporate actions: {vstats['tested']:,} bonus/split ratios tested against "
          f"the observed jump -- {vstats['verified']:,} verified, "
          f"{vstats['rejected']:,} rejected, {vstats['unobserved']:,} outside the panel")

    factors = corpactions.price_factors(px, dates, secs)
    out["close_unadj"] = out["close"].astype("float32")
    for c in ("open", "high", "low", "close"):
        out[c] = out[c] * factors

    holes = corpactions.unexplained_jumps(out["close_unadj"], px, JUMP_THRESHOLD)
    holes.to_parquet(cfg.panel / "unexplained_jumps.parquet", index=False)
    dens = out["close_unadj"].notna().sum().sum()
    print(f"residual: {len(holes):,} one-day drops past {1 - JUMP_THRESHOLD:.0%} with no "
          f"verified action ({len(holes) / max(dens, 1):.4%} of observations) -- "
          "rights issues, demergers and schemes; listed in unexplained_jumps.parquet")

    # 3. RETURNS, total, in adjusted units.
    adj_div, dstats = corpactions.dividend_matrix(acts, out["close"], factors)
    out["returns"], rstats = total_returns(out["close"], adj_div, cfg)
    print(f"dividends: {dstats['applied']:,} ex-dates applied, "
          f"{dstats['dropped']:,} dropped above {corpactions.MAX_DIV_YIELD:.0%} of price")
    print(f"returns: masked {rstats['masked']:,} "
          f"({rstats['extreme']:,} beyond +-{cfg.max_abs_return:.0%}, "
          f"{rstats['stale']:,} spanning a >{MAX_STALE_DAYS}-day no-trade gap)")

    # True VWAP, not an OHLC proxy: the bhavcopy reports both legs.
    vol = out["volume"].where(out["volume"] > 0)
    out["vwap"] = (out["turnover"] / vol * factors).astype("float32")

    # 4. LIQUIDITY. Turnover is already rupees as-traded -- nothing to rebuild.
    out["adv20"] = out["turnover"].rolling(20, min_periods=15).mean().astype("float32")

    for k in ("open", "high", "low", "close", "prev_close",
              "volume", "turnover", "returns"):
        out[k] = out[k].astype("float32")

    for name, m in out.items():
        m.to_parquet(cfg.panel / f"{name}.parquet")
    _write_security_meta(secs, smap, candles, cfg)
    print(f"wrote {len(out)} matrices to {cfg.panel}")
    return out


def _write_security_meta(secs: list[str], smap: pd.DataFrame,
                         candles: pd.DataFrame, cfg) -> None:
    """Per-security identity: ISIN, company name, every ticker it ever traded under.

    `asset_class` comes from the ISIN prefix, which in India is definitional
    rather than heuristic: INE is a company share, INF is a mutual-fund unit
    (every ETF), IN9 is a partly-paid share. This matters because NSE lists ETFs
    in the SAME "EQ" series as equities, so LIQUIDBEES -- a liquid-fund unit that
    by construction barely moves -- ranks into the top 500 by turnover and would
    hand any volatility hypothesis a free, fake, zero-vol name. Matching on
    ticker text would not do: GOLDIAM is a jeweller, not a gold fund.

    There is no sector here. The bhavcopy carries none and EQUITY_L carries none,
    so any sector column would have to come from a current-membership file and
    would be both a survivorship and a lookahead hazard. Recorded as an open
    item rather than faked -- see README.
    """
    span = candles.groupby("security_id")["date"].agg(first_seen="min", last_seen="max")
    ident = (smap.sort_values("valid_from")
                 .groupby("security_id")
                 .agg(isin=("isin", "last"), company=("company", "last"),
                      aliases=("symbol", lambda s: "|".join(dict.fromkeys(s)))))
    meta = (pd.DataFrame({"security_id": secs}).set_index("security_id")
            .join(span).join(ident).reset_index())
    meta["n_aliases"] = meta["aliases"].str.count(r"\|") + 1
    meta["asset_class"] = (meta["isin"].str[:3]
                           .map({"INE": "equity", "INF": "fund", "IN9": "partly_paid"})
                           .fillna("unknown"))
    meta.to_parquet(cfg.panel / "security_meta.parquet", index=False)
    renamed = int((meta["n_aliases"] > 1).sum())
    counts = meta["asset_class"].value_counts().to_dict()
    print(f"security meta: {len(meta):,} securities, {renamed:,} traded under "
          f">1 ticker, ISIN known for {meta['isin'].notna().mean():.1%}")
    print("  asset class: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))


def load(name: str, mkt: str = "nse") -> pd.DataFrame:
    return pd.read_parquet(market(mkt).panel / f"{name}.parquet")


if __name__ == "__main__":
    build()
