import os
import json
import pandas as pd
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import copy

from alphascout.bo.simulator import Oracle, SearchEnvironment
from alphascout.bo.strategies import RandomSearch, GridSearch, GaussianProcessBO, ConfigOnlyBO, NeuralBO, RobustAcquisitionBO
from alphascout.bo.neighbors import build_neighbor_map
from alphascout.surrogate.dataset import SurrogateDataset
from alphascout.surrogate.features import extract_tabular_features, prepare_neural_features, build_vocab
from alphascout.surrogate.model import NeuralSurrogate
from alphascout.surrogate.train import train_neural_surrogate

def get_pretrained_neural(df, tabular_df, vocab, train_idx, config_cols, max_len=32):
    train_df = df.iloc[train_idx].copy().reset_index(drop=True)
    
    feat_all = prepare_neural_features(df, tabular_df, vocab, max_len=max_len)
    
    X_train_config = tabular_df.iloc[train_idx][config_cols].values
    scaler_config = StandardScaler().fit(X_train_config)
    X_train_config_scaled = scaler_config.transform(X_train_config)
    
    feat_train = []
    for i, idx in enumerate(train_idx):
        f = copy.deepcopy(feat_all[idx])
        f["config"] = X_train_config_scaled[i].astype(np.float32)
        feat_train.append(f)
        
    ds_train = SurrogateDataset(train_df, feat_train, "sharpe_full")
    train_loader = DataLoader(ds_train, batch_size=256, shuffle=True)
    
    vocab_size = len(vocab)
    config_dim = X_train_config.shape[1]
    
    model = NeuralSurrogate(vocab_size, config_dim)
    model = train_neural_surrogate(model, train_loader, val_loader=train_loader, epochs=5, lr=1e-3)
    return model, scaler_config


def main():
    print("Loading data...")
    bench_path = "data/bench/bench_v2.parquet"
    holdout_path = "data/bench/bench_holdout_v2.parquet"
    
    df = pd.read_parquet(bench_path)
    oracle = Oracle(df)
    
    holdout_df = pd.read_parquet(holdout_path)
    holdout_lookup = holdout_df.set_index("config_hash")["sharpe_holdout"].to_dict()
    
    print("Extracting tabular and neural features...")
    tabular_df = extract_tabular_features(df)
    vocab = build_vocab(df)
    neural_feats = prepare_neural_features(df, tabular_df, vocab, max_len=32)
    
    ast_cols = [c for c in tabular_df.columns if c.startswith("op_") or c == "ast_depth"]
    config_cols = [c for c in tabular_df.columns if c not in ast_cols]
    
    gkf = GroupKFold(n_splits=5)
    results = []
    
    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(df, groups=df["hypothesis_id"])):
        print(f"\n--- Starting Fold {fold_idx + 1}/5 ---")
        
        print("Training Neural Surrogate prior...")
        pretrained_neural, neural_scaler = get_pretrained_neural(df, tabular_df, vocab, train_idx, config_cols)
        
        prior_X_config = tabular_df.iloc[train_idx][config_cols].values
        prior_y = df.iloc[train_idx]["sharpe_full"].values
        
        test_hypotheses = df.iloc[test_idx]["hypothesis_id"].unique()
        
        for hyp in test_hypotheses:
            print(f"  Evaluating hypothesis: {hyp}")
            
            hyp_mask = df["hypothesis_id"] == hyp
            hyp_indices = df.index[hyp_mask].tolist()

            context = {
                "prior_X_config": prior_X_config,
                "prior_y": prior_y,
                "pretrained_neural_model": pretrained_neural,
                "config_features": {},
                "ast_features": {},
                "neighbor_map": build_neighbor_map(df.loc[hyp_indices]),
            }

            for i in hyp_indices:
                chash = df.at[i, "config_hash"]
                raw_cfg = tabular_df.iloc[i][config_cols].values.astype(float).reshape(1, -1)
                scaled_cfg = neural_scaler.transform(raw_cfg)[0]
                
                context["ast_features"][chash] = {
                    "ast_seq": neural_feats[i]["ast_seq"],
                    "config": scaled_cfg
                }
                context["config_features"][chash] = raw_cfg[0]

            strategies = [
                RandomSearch(),
                GridSearch(),
                GaussianProcessBO(),
                ConfigOnlyBO(epsilon=0.1),
                NeuralBO(beta=0.5),
                NeuralBO(beta=1.0),
                NeuralBO(beta=2.0),
                NeuralBO(beta=4.0),
                RobustAcquisitionBO(beta=1.0, lam=0.0),
                RobustAcquisitionBO(beta=1.0, lam=0.25),
                RobustAcquisitionBO(beta=1.0, lam=0.5),
                RobustAcquisitionBO(beta=1.0, lam=1.0),
            ]
            
            budgets = [5, 10, 20, 50]
            
            for strategy in strategies:
                for budget in budgets:
                    env = SearchEnvironment(oracle, hyp, budget)
                    
                    try:
                        strategy.run(env, context)
                    except Exception as e:
                        print(f"    Error running {strategy.name} on {hyp} (budget {budget}): {e}")
                        continue
                        
                    best_hash = env.best_config_hash
                    if best_hash is None:
                        continue
                        
                    sharpe_is = env.best_sharpe
                    sharpe_oos = holdout_lookup.get(best_hash, np.nan)
                    gap = sharpe_is - sharpe_oos
                    
                    results.append({
                        "hypothesis_id": hyp,
                        "strategy": strategy.name,
                        "budget": budget,
                        "best_config_hash": best_hash,
                        "sharpe_is": float(sharpe_is),
                        "sharpe_oos": float(sharpe_oos),
                        "efficiency_honesty_gap": float(gap),
                        "regret": float(env.get_regret())
                    })

    os.makedirs("data/bo", exist_ok=True)
    with open("data/bo/results.json", "w") as f:
        json.dump(results, f, indent=2)
        
    print("\nExperiment complete. Results saved to data/bo/results.json")

if __name__ == "__main__":
    main()
