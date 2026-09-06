"""Point-in-time universe masks, for either market.

Membership for a month is decided using data available on the LAST TRADING DAY
BEFORE that month starts, then held fixed for the month. Recomputing intra-month,
or ranking on the month's own data, leaks the future into the selection -- and
because selection happens before any signal is computed, that leak would sit
underneath every hypothesis in the project rather than inside one of them.

NSE (primary) supports both top500 and top1000: ~1,600 names carry real turnover
in 2011 rising past 2,500 by 2025, so the universe axis the guide asks for is
genuinely formable here. The US panel supports only top1000 -- ~1,200 names have
deep history -- which is one of the reasons NSE is now primary.
"""
from __future__ import annotations

import pandas as pd

from alphascout.config import MIN_HISTORY_DAYS, market

# NSE lists ETFs in the same "EQ" series as ordinary shares, so they arrive in
# the panel alongside them. They are not equities and must not be ranked with
# them: LIQUIDBEES is a liquid-fund unit whose price barely moves by
# construction, it clears any turnover filter, and it would hand every
# volatility hypothesis a free zero-vol name. `asset_class` in security_meta
# comes from the ISIN prefix, which settles the question definitionally --
# INE is a company share, INF a mutual-fund unit, IN9 a partly-paid share.
#
# "unknown" is excluded too, and that direction is deliberate. 36 securities
# carry no ISIN from any of the three sources; they are delisted names from the
# early years, and they are a MIX -- RELGOLD and IIFLNIFTY are ETFs, RUCHI and
# AGLSL are real companies. At most 10 of the 36 ever rank into a universe. The
# asymmetry decides it: an ETF admitted by mistake is a fake zero-volatility
# name that a hypothesis will actively seek out, while an excluded microcap
# costs one name out of a thousand. They stay in the PANEL either way -- this
# only governs what may be ranked and traded.
TRADABLE = {"equity"}


def _load(name: str, cfg) -> pd.DataFrame:
    return pd.read_parquet(cfg.panel / f"{name}.parquet")


def build(mkt: str | None = None,
          sizes: dict[str, int] | None = None) -> dict[str, pd.DataFrame]:
    cfg = market(mkt)
    sizes = sizes or cfg.universe_sizes
    adv20 = _load("adv20", cfg)
    close = _load("close", cfg)
    close_unadj = _load("close_unadj", cfg)

    dates = adv20.index
    # Eligibility, all as-of-date: enough history, a live price, a real quote.
    # close_unadj is deliberate -- the penny filter must see the price a rupee
    # (or dollar) actually bought on the day, not a back-adjusted one.
    history = close.notna().cumsum() >= MIN_HISTORY_DAYS
    eligible = history & close.notna() & adv20.notna() & (close_unadj > cfg.min_price)

    meta_path = cfg.panel / "security_meta.parquet"
    if meta_path.exists():
        meta = pd.read_parquet(meta_path)
        drop = meta.loc[~meta["asset_class"].isin(TRADABLE), "security_id"]
        drop = [c for c in drop if c in eligible.columns]
        eligible[drop] = False
        print(f"excluded {len(drop):,} non-equity instruments (ETFs, fund units, "
              "partly-paid shares)")

    # Rebalance points: the last trading day of each month.
    month = pd.Series(dates, index=dates).dt.to_period("M")
    rebal = pd.DatetimeIndex(month.groupby(month).tail(1).index)

    out: dict[str, pd.DataFrame] = {}
    for name, n in sizes.items():
        mask = pd.DataFrame(False, index=dates, columns=adv20.columns)
        for i, dt in enumerate(rebal):
            # dropna() before nlargest is NOT redundant. When fewer than n names
            # are eligible, pandas pads the result with the leftover NaN entries
            # in column order -- so a month early in the warm-up, when nothing
            # yet has MIN_HISTORY_DAYS of history, silently admits the
            # alphabetically first n columns: ETFs, penny stocks, names with no
            # price at all. Selection then has nothing to do with liquidity.
            scores = adv20.loc[dt].where(eligible.loc[dt]).dropna()
            chosen = scores.nlargest(n).index
            # Applies from the NEXT trading day until the following rebalance.
            start = dates.searchsorted(dt) + 1
            stop = (dates.searchsorted(rebal[i + 1]) + 1) if i + 1 < len(rebal) else len(dates)
            if start < stop:
                mask.iloc[start:stop, mask.columns.get_indexer(chosen)] = True

        mask.to_parquet(cfg.universe / f"{name}.parquet")
        counts = mask.sum(axis=1)
        live = counts[counts > 0]
        churn = mask.loc[rebal[1:]].astype(int).diff().abs().sum(axis=1) / 2
        print(f"{cfg.name}/{name}: mean {live.mean():.0f} names/day, "
              f"min {live.min():.0f}, max {live.max():.0f}, "
              f"{churn.mean():.0f} names churn per rebalance")
        short = int((live < n).sum())
        if short:
            print(f"  ({short} days hold fewer than {n} names -- warm-up, before "
                  f"{MIN_HISTORY_DAYS} days of history exist)")
        out[name] = mask
    return out


def load_mask(name: str, mkt: str | None = None) -> pd.DataFrame:
    return pd.read_parquet(market(mkt).universe / f"{name}.parquet")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default=None, help="nse (default) or us")
    build(ap.parse_args().market)
