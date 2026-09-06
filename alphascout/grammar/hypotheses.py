"""The 30 base hypotheses, grouped into the 6 families in config.FAMILIES.

Each hypothesis is a TEMPLATE (an AST with free `Param`s) plus a `param_space`
grid over those params -- not a fixed expression. `param_space` covers exactly
the params the template actually uses; `free_params(template) == param_space
.keys()` is checked by the test suite, because a template/grid mismatch here
is silent and wrong in a way that only shows up as NaN downstream.

Fields used are restricted to what the PRIMARY market (NSE) actually has:
open, high, low, close, volume, turnover, vwap, returns, adv20 -- no
market_cap, no fundamentals, no sector. `close`/`open`/`high`/`low` are
corporate-action adjusted; `prev_close` is deliberately never used here
because the raw bhavcopy tape leaves it unadjusted (see panel_nse.py) --
`ts_delay(close, 1)` is the adjusted equivalent and is used instead.

VALUE was dropped as a family (fundamentals are too thin pre-2023, which is
the locked holdout -- see config.py FAMILIES comment) and replaced by
RANGE_GAP, which the bhavcopy's OHLC supports natively.

Held-out-family evaluation (Phase 4) means an entire family is hidden from
training, so keep economically DISTINCT ideas within a family from leaking
into another family under a different name.
"""
from __future__ import annotations

from dataclasses import dataclass

from alphascout.grammar.ast import ASTNode, Op, Param, free_params

C = "close"
O = "open"
H = "high"
L = "low"
V = "volume"
TURN = "turnover"
VWAP = "vwap"
RET = "returns"
ADV = "adv20"


def _f(name: str) -> ASTNode:
    from alphascout.grammar.ast import Field
    return Field(name)


def op(name: str, *args) -> Op:
    return Op(name, tuple(args))


def p(name: str) -> Param:
    return Param(name)


@dataclass(frozen=True)
class Hypothesis:
    id: str
    family: str
    template: ASTNode
    param_space: dict[str, list]
    rationale: str

    def __post_init__(self):
        need = free_params(self.template)
        have = set(self.param_space)
        if need != have:
            raise ValueError(
                f"{self.id}: template needs params {sorted(need)}, "
                f"param_space covers {sorted(have)}"
            )


# ============================================================== reversal
_REVERSAL = [
    Hypothesis(
        id="rev_price_delta",
        family="reversal",
        template=op("neg", op("ts_delta", _f(C), p("w"))),
        param_space={"w": [3, 5, 10, 20, 60]},
        rationale="A price that moved a lot in the last w days tends to partially "
                   "give it back -- short-horizon mean reversion in the raw level.",
    ),
    Hypothesis(
        id="rev_return_zscore",
        family="reversal",
        template=op("neg", op("ts_zscore", _f(RET), p("w"))),
        param_space={"w": [5, 10, 20, 40]},
        rationale="A daily return that is many of its own trailing std devs from "
                   "typical is more likely noise/overreaction than new information.",
    ),
    Hypothesis(
        id="rev_rank_sum_returns",
        family="reversal",
        template=op("neg", op("rank", op("ts_sum", _f(RET), p("w")))),
        param_space={"w": [3, 5, 10, 20]},
        rationale="Cross-sectionally, names with the largest cumulative move over "
                   "the last w days reverse relative to peers, not just to their own history.",
    ),
    Hypothesis(
        id="rev_volume_conditioned",
        family="reversal",
        template=op("trade_when",
                     op("sub", _f(V), op("ts_mean", _f(V), p("wv"))),
                     op("neg", op("ts_delta", _f(C), p("w")))),
        param_space={"w": [3, 5, 10, 20], "wv": [10, 20]},
        rationale="Reversal is only taken when today's volume is above its own "
                   "trailing average -- a move on heavy volume is more likely "
                   "liquidity-driven and mean-reverting than one on thin volume.",
    ),
    Hypothesis(
        id="rev_rank_vs_recent_high",
        family="reversal",
        template=op("neg", op("div", op("sub", _f(C), op("ts_max", _f(C), p("w"))),
                              op("ts_max", _f(C), p("w")))),
        param_space={"w": [10, 20, 40]},
        rationale="Distance below the trailing w-day high, faded: names that just "
                   "made a local top tend to pull back from it.",
    ),
]

# ============================================================== momentum
_MOMENTUM = [
    Hypothesis(
        id="mom_price_delta_long",
        family="momentum",
        template=op("ts_delta", _f(C), p("w")),
        param_space={"w": [60, 120, 180, 252]},
        rationale="Longer-horizon price change, unfaded -- the classic momentum "
                   "premium, distinct from reversal by holding w in a regime where "
                   "trend rather than mean-reversion tends to dominate.",
    ),
    Hypothesis(
        id="mom_return_rank",
        family="momentum",
        template=op("ts_rank", _f(RET), p("w")),
        param_space={"w": [60, 120, 252]},
        rationale="Where today's return sits within its own trailing w-day "
                   "distribution -- persistently high readings mark a name in a "
                   "sustained up-move.",
    ),
    Hypothesis(
        id="mom_skip_month",
        family="momentum",
        template=op("div", op("ts_delay", _f(C), p("skip")),
                    op("ts_delay", _f(C), op("add", p("skip"), p("w")))),
        param_space={"skip": [20], "w": [60, 126, 231]},
        rationale="Skip-month momentum: the return from w+skip days ago to skip "
                   "days ago, excluding the most recent month to avoid capturing "
                   "short-term reversal instead of trend (Jegadeesh & Titman).",
    ),
    Hypothesis(
        id="mom_rank_delta",
        family="momentum",
        template=op("rank", op("ts_delta", _f(C), p("w"))),
        param_space={"w": [90, 126, 189, 252]},
        rationale="Cross-sectional rank of trailing price change -- the same idea "
                   "as mom_price_delta_long but ranked against peers each day "
                   "rather than read in raw currency units.",
    ),
    Hypothesis(
        id="mom_accel",
        family="momentum",
        template=op("sub", op("ts_delta", _f(C), p("w_short")),
                    op("ts_delta", _f(C), p("w_long"))),
        param_space={"w_short": [20, 40], "w_long": [120, 189]},
        rationale="Momentum acceleration: recent trend strength minus longer trend "
                   "strength -- positive when the trend is speeding up.",
    ),
]

# ============================================================== volatility
_VOLATILITY = [
    Hypothesis(
        id="vol_low_vol",
        family="volatility",
        template=op("neg", op("ts_std", _f(RET), p("w"))),
        param_space={"w": [20, 60, 120]},
        rationale="Low-volatility anomaly: names with lower trailing realised vol "
                   "have historically delivered better risk-adjusted returns than "
                   "CAPM would predict.",
    ),
    Hypothesis(
        id="vol_of_vol",
        family="volatility",
        template=op("neg", op("ts_zscore", op("ts_std", _f(RET), p("w")), p("W"))),
        param_space={"w": [10, 20], "W": [60, 120]},
        rationale="A vol spike relative to its own recent history, faded -- vol "
                   "tends to mean-revert faster than price does.",
    ),
    Hypothesis(
        id="vol_range_based",
        family="volatility",
        template=op("neg", op("ts_mean", op("div", op("sub", _f(H), _f(L)), _f(C)), p("w"))),
        param_space={"w": [10, 20, 40]},
        rationale="Average intraday high-low range as a fraction of close, faded -- "
                   "a Parkinson-style range volatility estimator, distinct from "
                   "close-to-close vol because it captures intraday-only variance.",
    ),
    Hypothesis(
        id="vol_rank_std",
        family="volatility",
        template=op("neg", op("rank", op("ts_std", _f(RET), p("w")))),
        param_space={"w": [20, 60]},
        rationale="Cross-sectional rank of trailing vol, faded -- same idea as "
                   "vol_low_vol but scored relative to the day's universe rather "
                   "than an absolute level, which drifts across market regimes.",
    ),
    Hypothesis(
        id="vol_downside",
        family="volatility",
        template=op("neg", op("ts_std", op("trade_when", op("neg", _f(RET)), _f(RET)), p("w"))),
        param_space={"w": [20, 60]},
        rationale="Downside-only volatility (std of return on down days only), "
                   "faded -- distinguishes names whose vol comes from drawdowns "
                   "from names whose vol comes from equally-likely up moves.",
    ),
]

# ============================================================== liquidity
_LIQUIDITY = [
    Hypothesis(
        id="liq_rank_adv",
        family="liquidity",
        template=op("rank", _f(ADV)),
        param_space={},
        rationale="Liquidity premium proxy: more liquid names cross-sectionally, "
                   "ranked by trailing 20-day traded value.",
    ),
    Hypothesis(
        id="liq_adv_change",
        family="liquidity",
        template=op("rank", op("ts_delta", _f(ADV), p("w"))),
        param_space={"w": [10, 20, 40]},
        rationale="A rising trailing dollar-volume marks a name attracting fresh "
                   "attention/flow, ranked against peers.",
    ),
    Hypothesis(
        id="liq_turnover_zscore",
        family="liquidity",
        template=op("ts_zscore", _f(TURN), p("w")),
        param_space={"w": [20, 60]},
        rationale="Today's traded value relative to its own trailing distribution "
                   "-- an unusual-activity signal distinct from the level-based "
                   "liq_rank_adv.",
    ),
    Hypothesis(
        id="liq_illiquidity_reversal",
        family="liquidity",
        template=op("neg", op("mul", op("div", op("abs", _f(RET)), _f(TURN)), 1e9)),
        param_space={},
        rationale="Amihud illiquidity (|return| / traded value), faded -- less "
                   "liquid names show stronger mechanical short-term reversal, so "
                   "this isolates that from the pure price-based reversal family. "
                   "The 1e9 factor is a unit-scale constant (INR traded value), "
                   "not a swept parameter.",
    ),
    Hypothesis(
        id="liq_vwap_vs_close",
        family="liquidity",
        template=op("rank", op("div", op("sub", _f(C), _f(VWAP)), _f(C))),
        param_space={},
        rationale="Close relative to the day's volume-weighted average price -- a "
                   "microstructure signal for where in the day's range buying "
                   "pressure concentrated.",
    ),
]

# ============================================================== volume
_VOLUME = [
    Hypothesis(
        id="vlm_corr_abs_return",
        family="volume",
        template=op("ts_corr", _f(V), op("abs", _f(RET)), p("w")),
        param_space={"w": [20, 40, 60]},
        rationale="Rolling correlation between volume and |return| -- high and "
                   "rising together marks information-driven trading rather than "
                   "routine liquidity noise.",
    ),
    Hypothesis(
        id="vlm_price_volume_trend",
        family="volume",
        template=op("ts_corr", _f(C), _f(V), p("w")),
        param_space={"w": [20, 40]},
        rationale="Rolling correlation between price level and volume -- positive "
                   "when up-moves are volume-confirmed, a classic technical "
                   "corroboration signal.",
    ),
    Hypothesis(
        id="vlm_vwap_corr_lag",
        family="volume",
        template=op("ts_corr", _f(VWAP), op("ts_delay", _f(C), p("k")), p("w")),
        param_space={"k": [1, 5], "w": [20, 40]},
        rationale="Correlation between today's VWAP and a lagged close -- a "
                   "price-volume interaction distinct from same-day corroboration, "
                   "capturing whether volume-weighted trading is catching up to "
                   "or anticipating price.",
    ),
    Hypothesis(
        id="vlm_relative_volume_rank",
        family="volume",
        template=op("rank", op("div", _f(V), op("ts_mean", _f(V), p("w")))),
        param_space={"w": [10, 20]},
        rationale="Today's volume relative to its own recent average, ranked "
                   "cross-sectionally -- isolates unusual activity independent of "
                   "a name's baseline liquidity level.",
    ),
    Hypothesis(
        id="vlm_turnover_momentum",
        family="volume",
        template=op("ts_delta", op("rank", _f(TURN)), p("w")),
        param_space={"w": [20, 60]},
        rationale="Change in a name's traded-value RANK over w days -- names "
                   "climbing the liquidity ranking versus peers, distinct from "
                   "the raw-level liq_adv_change.",
    ),
]

# ============================================================== range_gap
_RANGE_GAP = [
    Hypothesis(
        id="rg_overnight_gap",
        family="range_gap",
        template=op("neg", op("div", op("sub", _f(O), op("ts_delay", _f(C), 1)),
                              op("ts_delay", _f(C), 1))),
        param_space={},
        rationale="Overnight gap (open vs prior close), faded -- gaps driven by "
                   "overnight news/order imbalance tend to partially fill during "
                   "the following session(s).",
    ),
    Hypothesis(
        id="rg_gap_mean_reversion_smoothed",
        family="range_gap",
        template=op("neg", op("ts_mean",
                              op("div", op("sub", _f(O), op("ts_delay", _f(C), 1)),
                                 op("ts_delay", _f(C), 1)),
                              p("w"))),
        param_space={"w": [5, 10, 20]},
        rationale="Average overnight gap over the trailing w days, faded -- a "
                   "persistent gap-and-fade pattern rather than a single-day event.",
    ),
    Hypothesis(
        id="rg_range_expansion",
        family="range_gap",
        template=op("ts_zscore", op("div", op("sub", _f(H), _f(L)), _f(C)), p("w")),
        param_space={"w": [10, 20, 40]},
        rationale="Today's high-low range relative to close, scored against its "
                   "own trailing distribution -- range expansion often precedes a "
                   "continuation move.",
    ),
    Hypothesis(
        id="rg_close_position_in_range",
        family="range_gap",
        template=op("ts_mean",
                    op("div", op("sub", _f(C), _f(L)), op("sub", _f(H), _f(L))),
                    p("w")),
        param_space={"w": [5, 10, 20]},
        rationale="Where the close sits within the day's high-low range, averaged "
                   "over w days -- persistent closes near the high mark "
                   "accumulation, near the low mark distribution.",
    ),
    Hypothesis(
        id="rg_gap_volume_conditioned",
        family="range_gap",
        template=op("trade_when",
                    op("sub", _f(V), op("ts_mean", _f(V), p("wv"))),
                    op("neg", op("div", op("sub", _f(O), op("ts_delay", _f(C), 1)),
                                op("ts_delay", _f(C), 1)))),
        param_space={"wv": [10, 20]},
        rationale="Gap-fade taken only on above-average volume -- a gap on heavy "
                   "volume is more likely an overreaction to fade than one on "
                   "thin volume, mirroring rev_volume_conditioned for the gap family.",
    ),
]

ALL: list[Hypothesis] = _REVERSAL + _MOMENTUM + _VOLATILITY + _LIQUIDITY + _VOLUME + _RANGE_GAP

BY_ID: dict[str, Hypothesis] = {h.id: h for h in ALL}

BY_FAMILY: dict[str, list[Hypothesis]] = {}
for _h in ALL:
    BY_FAMILY.setdefault(_h.family, []).append(_h)


def get(hyp_id: str) -> Hypothesis:
    return BY_ID[hyp_id]
