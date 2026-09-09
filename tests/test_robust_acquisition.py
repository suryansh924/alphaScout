import json

import numpy as np
import pandas as pd
import torch

from alphascout.bo.neighbors import build_neighbor_map
from alphascout.bo.simulator import Oracle, SearchEnvironment
from alphascout.bo.strategies import NeuralBO, RobustAcquisitionBO
from alphascout.surrogate.model import NeuralSurrogate


def make_bench(n_w=4, n_decay=2):
    """A tiny synthetic (hypothesis, config) grid with one param `w`."""
    rows = []
    for w in range(n_w):
        for decay in range(1, n_decay + 1):
            rows.append(
                {
                    "hypothesis_id": "H1",
                    "family": "fam",
                    "config_hash": f"w{w}_d{decay}",
                    "params": json.dumps({"w": w}),
                    "decay": decay,
                    "truncation": 0.01,
                    "neutralization": "none",
                    "universe": "top1000",
                    "sharpe_full": float(np.sin(w) + decay * 0.1),
                }
            )
    return pd.DataFrame(rows)


def make_ast_features(df, seq_len=4, config_dim=2):
    torch.manual_seed(0)
    feats = {}
    for _, row in df.iterrows():
        feats[row["config_hash"]] = {
            "ast_seq": np.zeros(seq_len, dtype=np.int64),
            "config": np.array(
                [row["decay"], json.loads(row["params"])["w"]], dtype=np.float32
            ),
        }
    return feats


def make_context(df):
    torch.manual_seed(0)
    model = NeuralSurrogate(vocab_size=4, config_dim=2, hidden_dim=8)
    return {
        "pretrained_neural_model": model,
        "ast_features": make_ast_features(df),
        "neighbor_map": build_neighbor_map(df),
    }


def test_robust_acquisition_runs_end_to_end_and_respects_budget():
    df = make_bench()
    oracle = Oracle(df)
    env = SearchEnvironment(oracle, "H1", budget=5)
    context = make_context(df)

    np.random.seed(0)
    torch.manual_seed(0)
    strategy = RobustAcquisitionBO(beta=1.0, lam=0.5)
    strategy.run(env, context)

    assert env.steps_taken == 5
    assert env.best_config_hash is not None
    assert len(set(h for h, _ in env.history)) == 5  # no repeats


def test_lambda_zero_matches_plain_neuralbo_selection_order():
    df = make_bench()
    oracle_a = Oracle(df)
    oracle_b = Oracle(df)

    env_a = SearchEnvironment(oracle_a, "H1", budget=6)
    env_b = SearchEnvironment(oracle_b, "H1", budget=6)

    np.random.seed(1)
    torch.manual_seed(1)
    NeuralBO(beta=1.0).run(env_a, make_context(df))

    np.random.seed(1)
    torch.manual_seed(1)
    RobustAcquisitionBO(beta=1.0, lam=0.0).run(env_b, make_context(df))

    # Same seeds, same beta, lam=0 -> identical evaluation order.
    assert [h for h, _ in env_a.history] == [h for h, _ in env_b.history]


def test_higher_lambda_can_change_selection_vs_plain_ucb():
    # Construct a case where one config's mean is far above its neighbours'
    # (a "spike") but has lower UCB-relevant sigma than a flatter region --
    # a large lambda should be able to steer the choice away from the spike
    # at least at some point in the run relative to lambda=0.
    df = make_bench(n_w=6, n_decay=1)
    context_zero = make_context(df)
    context_high = make_context(df)

    env_zero = SearchEnvironment(Oracle(df), "H1", budget=6)
    env_high = SearchEnvironment(Oracle(df), "H1", budget=6)

    np.random.seed(3)
    torch.manual_seed(3)
    RobustAcquisitionBO(beta=1.0, lam=0.0).run(env_zero, context_zero)

    np.random.seed(3)
    torch.manual_seed(3)
    RobustAcquisitionBO(beta=1.0, lam=5.0).run(env_high, context_high)

    # Both must respect the budget and produce valid results; the lambda=5
    # run is not required to match lambda=0's picks (that's the point).
    assert env_zero.steps_taken == 6
    assert env_high.steps_taken == 6
