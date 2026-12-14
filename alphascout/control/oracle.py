"""Build the dense oracle with planted alpha.

The plant is `r'[t] = r[t] + c * w*[t]`, where `w*` is the planted config's
position. A config's daily PnL under the plant is then linear in `c`:

    pnl_j(c)[t] = pnl_j[t] + c * x_j[t],     x_j[t] = sum_i pos_j[t,i] * w*[t,i]

so storing the first and second moments of (pnl, x) per window gives the exact
Sharpe of every config at every plant strength, without re-running a backtest.

    python -m alphascout.control.oracle --market nse
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from alphascout import config
from alphascout.backtest import engine
from alphascout.backtest.walkforward import generate_folds
from alphascout.control import space
from alphascout.grammar.ast import evaluate
from alphascout.grammar.hypotheses import ALL, BY_ID

OUT = config.DATA / "control"
FIELDS = ["close", "open", "high", "low", "volume", "turnover", "vwap", "returns", "adv20"]
COST = 5.0 / 10_000.0
MOMENTS = ["mp", "mx", "vp", "vx", "cov"]
PLANT_SEED = 20261214


def load_market(market: str) -> tuple[dict, dict]:
    """Panel and universe masks, restricted to names that are ever in a universe."""
    mkt = config.market(market)
    masks = {
        u: pd.read_parquet(mkt.universe / f"{u}.parquet")
        for u in space.AXES[market]["universe"]
    }
    panel = {f: pd.read_parquet(mkt.panel / f"{f}.parquet") for f in FIELDS if f != "turnover"}
    turnover = mkt.panel / "turnover.parquet"
    if turnover.exists():
        panel["turnover"] = pd.read_parquet(turnover)
    else:  # the US feed has no rupee-turnover equivalent; traded value is close x volume
        panel["turnover"] = panel["close"] * panel["volume"]

    index, columns = panel["close"].index, panel["close"].columns
    panel = {k: v.reindex(index=index, columns=columns) for k, v in panel.items()}
    masks = {u: m.reindex(index=index, columns=columns).fillna(False).astype(bool)
             for u, m in masks.items()}
    ever = np.logical_or.reduce([m.values.any(axis=0) for m in masks.values()])
    return panel, {u: m.values[:, ever] for u, m in masks.items()} | {"_columns": ever}


def signal_for(hyp_id: str, panel: dict, params: dict) -> np.ndarray:
    smooth = params.get("smooth")
    sig = evaluate(BY_ID[hyp_id].template, panel, {k: v for k, v in params.items() if k != "smooth"})
    if smooth and smooth > 1:
        sig = sig.rolling(smooth, min_periods=smooth).mean()
    return sig.values


def prepare(signal: np.ndarray, truncation: float) -> np.ndarray:
    """winsorize -> normalize -> truncate, exactly as engine.run_backtest does."""
    s = engine.normalize(engine.winsorize(signal, 4.0))
    return engine.truncate(s, truncation)


def decayed_pnl(s: np.ndarray, returns: np.ndarray, decays: list[int],
                planted: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Net PnL (and plant cross-term) of `s` under every decay, in one pass over days.

    Equivalent to engine.decay (ewm, adjust=False, ignore_na=True) followed by a
    one-day delay. Returns (pnl[D,T], x[D,T], positions_of_first_decay[T,N]).
    """
    n_days, n_names = s.shape
    alpha = (1.0 / np.asarray(decays, dtype=float))[:, None]
    state = np.full((len(decays), n_names), np.nan)
    prev = np.zeros((len(decays), n_names))
    pnl = np.zeros((len(decays), n_days))
    cross = np.zeros((len(decays), n_days))
    positions = np.zeros((n_days, n_names), dtype=np.float64)
    r = np.nan_to_num(returns, posinf=0.0, neginf=0.0)

    for t in range(n_days):
        # Position held on day t is the state built from signals up to t-1.
        pos = np.nan_to_num(state)
        positions[t] = pos[0]
        pnl[:, t] = pos @ r[t] - (np.abs(pos - prev).sum(axis=1) / 2.0 * COST if t else 0.0)
        if planted is not None:
            cross[:, t] = pos @ planted[t]
        prev = pos

        x = s[t]
        # engine.decay skips the EWM at d<=1, so a missing signal is flat there
        # rather than carried forward.
        state[alpha[:, 0] >= 1.0] = np.nan
        seen = ~np.isnan(x)
        cur = state[:, seen]
        state[:, seen] = np.where(np.isnan(cur), x[seen], (1 - alpha) * cur + alpha * x[seen])
    return pnl, cross, positions


def moments(pnl: np.ndarray, cross: np.ndarray, mask: np.ndarray) -> np.ndarray:
    p, x = pnl[:, mask], cross[:, mask]
    mp, mx = p.mean(axis=1), x.mean(axis=1)
    dp, dx = p - mp[:, None], x - mx[:, None]
    return np.stack([mp, mx, (dp * dp).mean(1), (dx * dx).mean(1), (dp * dx).mean(1)], axis=1)


def planted_sharpe(m: np.ndarray, c: float) -> np.ndarray:
    """Annualised Sharpe from moments[..., 5] under plant strength c."""
    mp, mx, vp, vx, cov = np.moveaxis(m, -1, 0)
    mean = mp + c * mx
    var = np.maximum(vp + 2 * c * cov + c * c * vx, 0.0)
    std = np.sqrt(var)
    return np.divide(mean, std, out=np.zeros_like(mean), where=std > 0) * np.sqrt(252.0)


def solve_strength(m_star: np.ndarray, uplift: float) -> float:
    """c >= 0 such that the planted config's train Sharpe rises by `uplift`."""
    if uplift == 0:
        return 0.0
    base = planted_sharpe(m_star, 0.0)
    lo, hi = 0.0, 1e-6
    while planted_sharpe(m_star, hi) - base < uplift:
        hi *= 2
        if hi > 1e6:
            raise ValueError(f"cannot reach uplift {uplift}")
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if planted_sharpe(m_star, mid) - base < uplift else (lo, mid)
    return hi


def build_hypothesis(market: str, hyp_id: str, out: Path) -> None:
    target = out / f"{hyp_id}.npz"
    holdout_target = out / f"{hyp_id}.holdout.npz"
    if target.exists() and holdout_target.exists():
        return

    mkt = config.market(market)
    panel, masks = load_market(market)
    ever = masks.pop("_columns")
    dates = panel["close"].index
    returns = panel["returns"].values[:, ever]

    cfgs = space.configs(hyp_id, market)
    rng = np.random.default_rng(
        [PLANT_SEED, int(space.config_hash(hyp_id, {"market": market})[:8], 16)]
    )

    train = np.asarray((dates >= mkt.train_start) & (dates < mkt.holdout_start))
    holdout = np.asarray((dates >= mkt.holdout_start) & (dates <= mkt.end))
    folds = [test for _, _, test in generate_folds(dates, mkt)]

    signals: dict[str, np.ndarray] = {}

    def signal(params: dict) -> np.ndarray:
        key = json.dumps(params, sort_keys=True)
        if key not in signals:
            signals[key] = signal_for(hyp_id, panel, params)[:, ever]
        return signals[key]

    # The planted config must trade: redraw if its train PnL is flat.
    for idx in rng.permutation(len(cfgs)):
        star = cfgs[idx]
        s = prepare(np.where(masks[star["universe"]], signal(star["params"]), np.nan),
                    star["truncate"])
        pnl_star, _, positions = decayed_pnl(s, returns, [star["decay"]], None)
        if pnl_star[0, train].std() > 0 and np.abs(positions[train]).sum() > 0:
            star_idx = int(idx)
            break
    else:
        raise ValueError(f"{hyp_id}: no tradable config to plant")

    n = len(cfgs)
    train_m = np.zeros((n, 5))
    hold_m = np.zeros((n, 5))
    fold_m = np.zeros((n, len(folds), 5))

    groups: dict[tuple, list[int]] = {}
    for i, c in enumerate(cfgs):
        groups.setdefault(
            (json.dumps(c["params"], sort_keys=True), c["universe"], c["truncate"]), []
        ).append(i)

    base_key, base = None, None
    for (p_key, universe, trunc), idxs in groups.items():
        if base_key != (p_key, universe):
            masked = np.where(masks[universe], signal(json.loads(p_key)), np.nan)
            base = engine.normalize(engine.winsorize(masked, 4.0))
            base_key = (p_key, universe)
        s = engine.truncate(base, trunc)
        pnl, cross, _ = decayed_pnl(s, returns, [cfgs[i]["decay"] for i in idxs], positions)
        train_m[idxs] = moments(pnl, cross, train)
        hold_m[idxs] = moments(pnl, cross, holdout)
        for f, test in enumerate(folds):
            fold_m[idxs, f] = moments(pnl, cross, test)

    np.savez_compressed(holdout_target, holdout=hold_m)
    np.savez_compressed(target, train=train_m, folds=fold_m, planted=star_idx,
                        n_days=int(train.sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", choices=sorted(space.AXES), required=True)
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    out = OUT / args.market
    out.mkdir(parents=True, exist_ok=True)
    joblib.Parallel(n_jobs=args.jobs, verbose=10)(
        joblib.delayed(build_hypothesis)(args.market, h.id, out) for h in ALL
    )


if __name__ == "__main__":
    main()
