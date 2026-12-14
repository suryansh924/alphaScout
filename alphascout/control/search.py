"""Run every strategy on every planted arm and log the full per-step trace.

Search only ever sees train-window Sharpes. The holdout moments are not opened
here; `analyze.py` joins them to the finished traces.

    python -m alphascout.control.search --market nse
"""
from __future__ import annotations

import argparse
import copy
import json
import random

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from alphascout.bo.neighbors import build_neighbor_map
from alphascout.bo.simulator import Oracle, SearchEnvironment
from alphascout.bo.strategies import (
    BaseStrategy,
    GaussianProcessBO,
    NeuralBO,
    RandomSearch,
    RobustAcquisitionBO,
)
from alphascout.control import oracle, space
from alphascout.grammar.hypotheses import ALL
from alphascout.surrogate.dataset import SurrogateDataset
from alphascout.surrogate.features import (
    build_vocab,
    extract_tabular_features,
    prepare_neural_features,
)
from alphascout.surrogate.model import NeuralSurrogate
from alphascout.surrogate.train import train_neural_surrogate

UPLIFTS = [0.0, 0.5, 1.0, 2.0]
BUDGET = 100
SEEDS = 5


class LexicographicGrid(BaseStrategy):
    """A real grid sweep: configs in the order `space.configs` lists them."""

    def __init__(self):
        super().__init__("Grid")

    def run(self, env, context):
        for chash in env.candidate_space["config_hash"]:
            if env.is_done():
                break
            env.evaluate(chash)


def axis_levels(n: int) -> np.ndarray:
    """Refinement level of each position 0..n-1: ends first, then bisect the gaps."""
    level = np.zeros(n, dtype=int)
    gaps, depth = [(0, n - 1)], 1
    while gaps:
        split = []
        for lo, hi in gaps:
            if hi - lo > 1:
                mid = (lo + hi) // 2
                level[mid] = depth
                split += [(lo, mid), (mid, hi)]
        gaps, depth = split, depth + 1
    return level


def config_levels(space_df: pd.DataFrame) -> np.ndarray:
    """A config's level is the finest level among its ordered axes."""
    params = pd.DataFrame([json.loads(p) for p in space_df["params"]])
    ordered = pd.concat([params, space_df[["decay", "truncation"]].reset_index(drop=True)], axis=1)
    per_axis = []
    for name in ordered:
        values, position = np.unique(ordered[name].to_numpy(), return_inverse=True)
        per_axis.append(axis_levels(len(values))[position])
    return np.max(per_axis, axis=0)


class CoarseToFineGrid(BaseStrategy):
    """Level by level, shuffled within a level (ANALYSIS_PLAN.md, amendment 1)."""

    def __init__(self):
        super().__init__("Coarse-grid")

    def run(self, env, context):
        levels = config_levels(env.candidate_space)
        order = np.lexsort((np.random.random(len(levels)), levels))
        for chash in env.candidate_space["config_hash"].to_numpy()[order]:
            if env.is_done():
                break
            env.evaluate(chash)


def strategies() -> dict[str, BaseStrategy]:
    return {
        "Random": RandomSearch(),
        "Grid": LexicographicGrid(),
        "Coarse-grid": CoarseToFineGrid(),
        "GP-BO": GaussianProcessBO(),
        "Neural-BO": NeuralBO(beta=1.0),
        "Robust-BO": RobustAcquisitionBO(beta=1.0, lam=0.5),
    }


def frame(market: str) -> pd.DataFrame:
    """One row per config, in grid order, with its real (unplanted) train Sharpe."""
    parts = []
    for h in ALL:
        cfgs = space.configs(h.id, market)
        train = np.load(oracle.OUT / market / f"{h.id}.npz")["train"]
        parts.append(pd.DataFrame({
            "hypothesis_id": h.id,
            "family": h.family,
            "config_hash": [space.config_hash(h.id, c) for c in cfgs],
            "params": [json.dumps(c["params"]) for c in cfgs],
            "decay": [c["decay"] for c in cfgs],
            "truncation": [c["truncate"] for c in cfgs],
            "neutralization": [c["neutralization"] for c in cfgs],
            "universe": [c["universe"] for c in cfgs],
            "sharpe_full": oracle.planted_sharpe(train, 0.0),
        }))
    return pd.concat(parts, ignore_index=True)


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)


def pretrain(df, tabular, neural, vocab, train_idx, config_cols):
    """Surrogate prior from OTHER hypotheses' real (unplanted) results."""
    seed_all(0)
    scaler = StandardScaler().fit(tabular.iloc[train_idx][config_cols].values)
    scaled = scaler.transform(tabular[config_cols].values).astype(np.float32)
    feats = [{**neural[i], "config": scaled[i]} for i in train_idx]
    loader = DataLoader(SurrogateDataset(df.iloc[train_idx], feats), batch_size=256, shuffle=True)
    model = NeuralSurrogate(len(vocab), len(config_cols))
    return train_neural_surrogate(model, loader, loader, epochs=5, lr=1e-3), scaled


def run_hypothesis(market, hyp_id, hyp_df, context, checkpoint=True) -> pd.DataFrame:
    part = oracle.OUT / market / "parts" / f"{hyp_id}.parquet"
    # Resume: only strategies missing from the checkpoint are run. Each is seeded on
    # its own, so adding one cannot change another. Delete parts/ after changing one.
    done = pd.read_parquet(part) if checkpoint and part.exists() else None
    todo = set(strategies()) - set(done["strategy"] if done is not None else [])
    if not todo:
        return done
    torch.set_num_threads(1)
    data = np.load(oracle.OUT / market / f"{hyp_id}.npz")
    train, star = data["train"], int(data["planted"])
    hashes = hyp_df["config_hash"].tolist()
    index = {h: i for i, h in enumerate(hashes)}
    rows = []
    for uplift in UPLIFTS:
        c = oracle.solve_strength(train[star], uplift)
        sharpes = oracle.planted_sharpe(train, c)
        world = Oracle(hyp_df.assign(sharpe_full=sharpes))
        for seed in range(SEEDS):
            for name, strategy in strategies().items():
                if name not in todo:
                    continue
                # The grid sweep is deterministic: run it once and repeat it.
                seed_all(42 + (0 if name == "Grid" else seed))
                env = SearchEnvironment(world, hyp_id, BUDGET)
                strategy.run(env, copy.copy(context))
                rows += [(hyp_id, uplift, name, seed, step, index[h])
                         for step, (h, _) in enumerate(env.history, 1)]
    out = pd.DataFrame(rows, columns=["hypothesis_id", "uplift", "strategy", "seed", "step",
                                      "config"])
    out = pd.concat([done, out], ignore_index=True)
    if checkpoint:
        part.parent.mkdir(exist_ok=True)
        out.to_parquet(part, index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", choices=sorted(space.AXES), required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--verify", nargs="+", metavar="HYPOTHESIS",
                    help="rerun these from scratch and compare with traces.parquet; writes nothing")
    args = ap.parse_args()

    df = frame(args.market)
    tabular = extract_tabular_features(df)
    vocab = build_vocab(df)
    neural = prepare_neural_features(df, tabular, vocab)
    config_cols = [c for c in tabular.columns if not (c.startswith("op_") or c == "ast_depth")]

    jobs = []
    for train_idx, test_idx in GroupKFold(n_splits=5).split(df, groups=df["hypothesis_id"]):
        model, scaled = pretrain(df, tabular, neural, vocab, train_idx, config_cols)
        raw = tabular[config_cols].values.astype(float)
        for hyp_id in df.iloc[test_idx]["hypothesis_id"].unique():
            idx = np.flatnonzero(df["hypothesis_id"].values == hyp_id)
            hyp_df = df.iloc[idx].reset_index(drop=True)
            hashes = hyp_df["config_hash"]
            context = {
                "pretrained_neural_model": model,
                "neighbor_map": build_neighbor_map(hyp_df),
                "config_features": {h: raw[i] for h, i in zip(hashes, idx)},
                "ast_features": {
                    h: {"ast_seq": neural[i]["ast_seq"], "config": scaled[i]}
                    for h, i in zip(hashes, idx)
                },
            }
            jobs.append((hyp_id, hyp_df, context))
    if args.verify:
        unknown = set(args.verify) - {j[0] for j in jobs}
        if unknown:
            raise SystemExit(f"unknown hypotheses: {sorted(unknown)}")
        jobs = [j for j in jobs if j[0] in args.verify]

    parts = joblib.Parallel(n_jobs=args.jobs, verbose=10)(
        joblib.delayed(run_hypothesis)(args.market, h, d, ctx, checkpoint=not args.verify)
        for h, d, ctx in jobs
    )
    traces = pd.concat(parts, ignore_index=True)
    out = oracle.OUT / args.market / "traces.parquet"
    if args.verify:
        keys = ["hypothesis_id", "uplift", "strategy", "seed", "step"]
        saved = pd.read_parquet(out)
        saved = saved[saved["hypothesis_id"].isin(args.verify)]
        both = saved.merge(traces, on=keys, how="outer", suffixes=("_saved", "_new"))
        differ = int((both["config_saved"] != both["config_new"]).sum())
        print(f"{len(both)} rows compared, {differ} differ")
        raise SystemExit(1 if differ else 0)
    traces.to_parquet(out, index=False, compression="zstd")
    print(f"{len(traces)} trace rows -> {out}")


if __name__ == "__main__":
    main()
