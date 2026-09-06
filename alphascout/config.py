"""Project-wide constants and paths.

AlphaScout runs on two markets. NSE (India) is PRIMARY: the exchange publishes a
bhavcopy per trading day, which is the exchange's own record of everything that
actually traded, so the panel contains delisted names as they existed --
survivorship-free by construction rather than by correction. The US panel is
SECONDARY and is kept as a transfer check; its vendor feed carries effectively no
delisted names, so no absolute claim can rest on it.

Everything that differs between the two lives in a MarketConfig, so downstream
code takes a market name and never hardcodes a path, a date, or a currency.

HOLDOUT_START is the line the guide says you cross exactly once, in Phase 6.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
BENCH = DATA / "bench"

for _d in (RAW, BENCH):
    _d.mkdir(parents=True, exist_ok=True)

PRIMARY_MARKET = "nse"
MARKET = os.environ.get("ALPHASCOUT_MARKET", PRIMARY_MARKET)

HOLDOUT_START = "2023-01-01"  # DO NOT read metrics past this line until Phase 6
END = "2025-12-31"


@dataclass(frozen=True)
class MarketConfig:
    name: str
    currency: str
    warmup_start: str      # +2y before train so ts_* with w=252 is defined at train_start
    train_start: str
    holdout_start: str
    end: str
    folds: list[tuple[str, int]]        # (train_end, test_year); train always from train_start
    universe_sizes: dict[str, int]
    min_price: float                    # in `currency`; penny names dominate rank noise
    cost_bps: tuple[int, ...]           # round-trip cost grid for the config axis
    price_floor: float                  # bad-tick guards, in `currency`
    price_ceil: float
    max_abs_return: float
    min_symbols_per_day: int            # drops partial/holiday rows from the calendar
    fundamentals: bool
    fields: list[str] = field(default_factory=list)

    @property
    def panel(self) -> Path:
        p = DATA / "panel" / self.name
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def universe(self) -> Path:
        p = DATA / "universe" / self.name
        p.mkdir(parents=True, exist_ok=True)
        return p


# ---------------------------------------------------------------- NSE (primary)
# Folds start 2012 because the bhavcopy imposes no fundamentals constraint --
# 2011 is pure operator warm-up and nothing else is waiting on data.
#
# min_price 5 INR: below that a tick is one paisa, ~0.2% of price, so the
# quantisation itself manufactures reversal signal.
# price_ceil 1e7: MRF trades near 150,000 INR, so a US-style 100,000 ceiling
# would mask a real and very liquid name.
# cost_bps {5, 15, 30}: Indian round-trip cost is structurally higher than the
# US -- STT, stamp duty, exchange charges, and impact on a thinner book.
NSE = MarketConfig(
    name="nse",
    currency="INR",
    warmup_start="2011-01-01",
    train_start="2012-01-01",
    holdout_start=HOLDOUT_START,
    end=END,
    folds=[("2015-12-31", 2016), ("2016-12-31", 2017), ("2017-12-31", 2018),
           ("2018-12-31", 2019), ("2019-12-31", 2020), ("2020-12-31", 2021),
           ("2021-12-31", 2022)],
    # NSE carries ~1,600 names with real turnover, so BOTH sizes are formable and
    # the universe axis the guide asks for is genuinely available here.
    universe_sizes={"top500": 500, "top1000": 1000},
    min_price=5.0,
    cost_bps=(5, 15, 30),
    price_floor=0.05,
    price_ceil=10_000_000.0,
    max_abs_return=1.0,      # NSE circuit bands cap a real move well below this
    min_symbols_per_day=200,
    fundamentals=False,      # bhavcopy is price/volume only -- see FAMILIES below
    fields=["open", "high", "low", "close", "close_unadj", "prev_close",
            "volume", "turnover", "vwap", "returns", "adv20"],
)

# ---------------------------------------------------------------- US (secondary)
# Fold 1 starts 2013 rather than 2012: LSE's financial_reports begin 2013-04-30.
US = MarketConfig(
    name="us",
    currency="USD",
    warmup_start="2011-01-01",
    train_start="2013-01-01",
    holdout_start=HOLDOUT_START,
    end=END,
    folds=[("2016-12-31", 2017), ("2017-12-31", 2018), ("2018-12-31", 2019),
           ("2019-12-31", 2020), ("2020-12-31", 2021), ("2021-12-31", 2022)],
    # Only ~1,200 US names have deep history, so top3000 is not formable there.
    universe_sizes={"top1000": 1000},
    min_price=1.0,
    cost_bps=(1, 5, 10),
    price_floor=0.01,
    price_ceil=100_000.0,
    max_abs_return=3.0,
    min_symbols_per_day=100,
    fundamentals=True,
    fields=["open", "high", "low", "close", "close_unadj", "volume",
            "vwap", "returns", "adv20", "market_cap"],
)

MARKETS = {"nse": NSE, "us": US}


def market(name: str | None = None) -> MarketConfig:
    n = (name or MARKET).lower()
    if n not in MARKETS:
        raise SystemExit(f"unknown market {n!r}; expected one of {sorted(MARKETS)}")
    return MARKETS[n]


# ---------------------------------------------------------------- hypotheses
# Six families. VALUE WAS DROPPED and replaced by RANGE_GAP.
#
# The reason is data, and it is the same reason NSE is now primary. Fundamentals
# on both feeds are backloaded -- thin or absent 2011-2017, partial 2018-2022,
# good only from 2023 -- and 2023+ is the locked holdout. A value family would
# therefore be trained on a period where it barely has inputs and tested on the
# one period where it does, which is a coverage mismatch that would confound the
# OOS-survival comparison the whole project is measuring.
#
# The project's contribution is the measurement, not the breadth of the feature
# store: six economically distinct families over 15 years of clean point-in-time
# price/volume beats six families where one rests on guessed filing dates. Range
# and gap behaviour is fully supported by the bhavcopy's OHLC + prev_close.
FAMILIES = ["momentum", "reversal", "volatility", "liquidity", "volume", "range_gap"]

# ---------------------------------------------------------------- shared
ADV_WINDOW = 20          # trailing days for turnover ranking
REBALANCE = "MS"         # month start -- universe recomputed monthly
MIN_HISTORY_DAYS = 252   # a name needs this much history before it can enter

# US fundamentals: aligned to filing_date where the source gives a real one.
FUNDAMENTAL_LAG_DAYS = 45
MIN_FILING_GAP_DAYS = 5

# ---------------------------------------------------------------- api
API_BASE = "https://api.londonstrategicedge.com/vault"


def api_key() -> str:
    key = os.environ.get("LSE_KEY")
    if not key:
        raise SystemExit(
            "LSE_KEY is not set.\n"
            "  export LSE_KEY=lse_live_...   (get one at londonstrategicedge.com/data)"
        )
    return key
