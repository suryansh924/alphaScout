"""Phase 2 searches on the US TRAIN window (ANALYSIS_PLAN.md). Opens no holdout file.

Two kinds of world:
  current          the Phase 1 return-level plant
  w0 .. w0.50      gain set directly on the Sharpe surface, decaying with distance

Every (strategy, world, uplift, hypothesis) is one checkpoint file, so an
interrupted run resumes where it stopped.

    export OMP_NUM_THREADS=1
    python -m alphascout.control.phase2 sweep --estimate
    python -m alphascout.control.phase2 sweep
    python -m alphascout.control.phase2 baselines --strategies TPE SMAC NEI-BO EI-BO
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import joblib
import numpy as np
import pandas as pd

from alphascout import config
from alphascout.bo.simulator import Oracle, SearchEnvironment
from alphascout.control import oracle, space
from alphascout.control.baselines import STRATEGIES
from alphascout.grammar.hypotheses import ALL

MARKET = "us"
OUT = config.DATA / "control" / "phase2" / MARKET
BUDGET = 100
SEEDS = 5
WIDTHS = [0.0, 0.10, 0.25, 0.50]
SWEEP = ["GP-BO", "Random", "Coarse-grid"]
SWEEP_UPLIFTS = [1.0, 2.0]
BASELINE_UPLIFTS = [0.5, 1.0, 2.0]


def world_name(width: float) -> str:
    return f"w{width:.2f}"


def positions(cfgs: list[dict]) -> np.ndarray:
    """(n_configs, n_axes): each config's position on every ordered axis."""
    if len({c["universe"] for c in cfgs}) > 1:
        raise ValueError("universe is categorical; positions() covers single-universe markets")
    names = list(cfgs[0]["params"])
    table = np.array([[c["params"][n] for n in names] + [c["truncate"], c["decay"]]
                      for c in cfgs])
    return np.stack([np.unique(col, return_inverse=True)[1] for col in table.T], axis=1)


def kernel_gain(pos: np.ndarray, star: int, width: float, uplift: float) -> np.ndarray:
    """U * exp(-d^2 / 2w^2), d the distance from `star` with each axis scaled to [0, 1]."""
    scaled = pos / np.maximum(pos.max(axis=0), 1)
    d2 = ((scaled - scaled[star]) ** 2).sum(axis=1)
    if width == 0:
        return uplift * (d2 == 0).astype(float)
    return uplift * np.exp(-d2 / (2 * width * width))


def world(hyp_id: str, name: str, uplift: float) -> tuple[np.ndarray, np.ndarray]:
    """(train Sharpe of every config, its true gain) in one planted world."""
    data = np.load(oracle.OUT / MARKET / f"{hyp_id}.npz")
    train, star = data["train"], int(data["planted"])
    base = oracle.planted_sharpe(train, 0.0)
    if name == "current":
        sharpe = oracle.planted_sharpe(train, oracle.solve_strength(train[star], uplift))
        return sharpe, sharpe - base
    gain = kernel_gain(positions(space.configs(hyp_id, MARKET)), star, float(name[1:]), uplift)
    return base + gain, gain


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)
    if "torch" in sys.modules:
        sys.modules["torch"].manual_seed(seed)


def make(strategy: str):
    if strategy in STRATEGIES:
        return STRATEGIES[strategy]()
    from alphascout.control import search  # needs torch and sklearn

    return search.strategies()[strategy]


def part_path(job: tuple) -> os.PathLike:
    strategy, name, uplift, hyp_id = job
    return OUT / "parts" / strategy / f"{name}_{uplift}_{hyp_id}.parquet"


def run_job(job: tuple, hyp_df: pd.DataFrame, context: dict, seeds: int = SEEDS,
            checkpoint: bool = True) -> pd.DataFrame:
    strategy, name, uplift, hyp_id = job
    part = part_path(job)
    if checkpoint and part.exists():
        return pd.read_parquet(part)
    if "torch" in sys.modules or strategy not in ("Random", "Coarse-grid"):
        import torch

        torch.set_num_threads(1)
    sharpe, _ = world(hyp_id, name, uplift)
    env_oracle = Oracle(hyp_df.assign(sharpe_full=sharpe))
    hashes = hyp_df["config_hash"].tolist()
    index = {h: i for i, h in enumerate(hashes)}
    # A finished job is one .parquet; a .partial holds the seeds done so far.
    partial = part.with_suffix(".partial")
    done = pd.read_parquet(partial) if checkpoint and partial.exists() else None
    columns = ["hypothesis_id", "world", "uplift", "strategy", "seed", "step", "config",
               "fallbacks"]
    out = done if done is not None else pd.DataFrame(columns=columns)
    for seed in range(seeds):
        if seed in set(out["seed"]):
            continue
        runner = make(strategy)
        seed_all(42 + seed)
        env = SearchEnvironment(env_oracle, hyp_id, BUDGET)
        runner.run(env, {**context, "seed": 42 + seed})
        rows = [(hyp_id, name, uplift, strategy, seed, step, index[h],
                 getattr(runner, "fallbacks", 0))
                for step, (h, _) in enumerate(env.history, 1)]
        new = pd.DataFrame(rows, columns=columns)
        out = new if out.empty else pd.concat([out, new], ignore_index=True)
        if checkpoint:
            part.parent.mkdir(parents=True, exist_ok=True)
            tmp = part.with_suffix(".tmp")
            out.to_parquet(tmp, index=False)
            os.replace(tmp, partial)
    if checkpoint:
        os.replace(partial, part)
    return out


def inputs(need_features: bool) -> dict[str, tuple[pd.DataFrame, dict]]:
    """Per hypothesis: the config table and the strategy context."""
    frames = []
    for h in ALL:
        cfgs = space.configs(h.id, MARKET)
        frames.append(pd.DataFrame({
            "hypothesis_id": h.id,
            "config_hash": [space.config_hash(h.id, c) for c in cfgs],
            "params": [json.dumps(c["params"]) for c in cfgs],
            "decay": [c["decay"] for c in cfgs],
            "truncation": [c["truncate"] for c in cfgs],
            "neutralization": [c["neutralization"] for c in cfgs],
            "universe": [c["universe"] for c in cfgs],
        }))
    df = pd.concat(frames, ignore_index=True)
    features = None
    if need_features:  # the same features Phase 1's GP-BO saw
        from alphascout.surrogate.features import extract_tabular_features

        tabular = extract_tabular_features(df)
        cols = [c for c in tabular.columns if not (c.startswith("op_") or c == "ast_depth")]
        features = tabular[cols].values.astype(float)

    out = {}
    for h in ALL:
        idx = np.flatnonzero(df["hypothesis_id"].values == h.id)
        hyp_df = df.iloc[idx].reset_index(drop=True)
        hashes = hyp_df["config_hash"].tolist()
        context = {"hashes": hashes, "positions": positions(space.configs(h.id, MARKET))}
        if features is not None:
            context["config_features"] = {x: features[i] for x, i in zip(hashes, idx)}
        out[h.id] = (hyp_df, context)
    return out


def plan_jobs(kind: str, strategies: list[str]) -> list[tuple]:
    if kind == "sweep":
        return [(s, world_name(w), u, h.id) for s in strategies for w in WIDTHS
                for u in SWEEP_UPLIFTS for h in ALL]
    return [(s, "current", u, h.id) for s in strategies for u in BASELINE_UPLIFTS for h in ALL]


def estimate(jobs: list[tuple], data: dict, n_jobs: int) -> None:
    """Time one seed of one job per strategy and extrapolate."""
    total = 0.0
    for strategy in dict.fromkeys(j[0] for j in jobs):
        mine = [j for j in jobs if j[0] == strategy]
        todo = sum(not part_path(j).exists() for j in mine)
        start = time.time()
        run_job(mine[len(mine) // 2], *data[mine[len(mine) // 2][3]], seeds=1, checkpoint=False)
        each = time.time() - start
        total += each * SEEDS * todo
        print(f"{strategy:12s} {each:7.1f} s per seed, {todo} jobs left", flush=True)
    print(f"estimate: {total / n_jobs / 60:.0f} min on {n_jobs} workers "
          f"(timed on an idle machine; allow about 1.5x)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["sweep", "baselines"])
    ap.add_argument("--strategies", nargs="+")
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--estimate", action="store_true")
    args = ap.parse_args()
    if os.environ.get("OMP_NUM_THREADS") != "1":
        raise SystemExit("set OMP_NUM_THREADS=1 first")

    strategies = args.strategies or (SWEEP if args.kind == "sweep" else None)
    if not strategies:
        raise SystemExit("baselines needs --strategies")
    jobs = plan_jobs(args.kind, strategies)
    data = inputs(need_features=bool({"GP-BO", "NEI-BO", "EI-BO"} & set(strategies)))
    if args.estimate:
        estimate(jobs, data, args.jobs)
        return
    todo = [j for j in jobs if not part_path(j).exists()]
    print(f"{len(todo)} of {len(jobs)} jobs to run", flush=True)
    joblib.Parallel(n_jobs=args.jobs, verbose=5)(
        joblib.delayed(run_job)(j, *data[j[3]]) for j in todo)


if __name__ == "__main__":
    main()
