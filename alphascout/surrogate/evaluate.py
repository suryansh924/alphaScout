import json
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from alphascout.surrogate.dataset import load_benchmark, get_splits, SurrogateDataset
from alphascout.surrogate.features import extract_tabular_features, prepare_neural_features, build_vocab
from alphascout.surrogate.model import NeuralSurrogate, MeanBaseline, get_gbdt_model, get_lgbm_model
from alphascout.surrogate.train import train_neural_surrogate, evaluate_neural_surrogate

def precision_at_k(y_true, y_pred, k_fraction):
    k = max(1, int(len(y_true) * k_fraction))
    true_top_k_indices = set(np.argsort(y_true)[-k:])
    pred_top_k_indices = set(np.argsort(y_pred)[-k:])
    intersection = true_top_k_indices.intersection(pred_top_k_indices)
    return len(intersection) / k

def regret_at_budget(y_true, y_pred, budget=20):
    """
    Simulate a search where we evaluate the 'budget' number of configs
    that the surrogate predicted as best. 
    Return the regret: max(y_true) - max(y_true[selected])
    """
    if budget >= len(y_true):
        return 0.0
    # sort by prediction descending
    selected_indices = np.argsort(y_pred)[-budget:]
    best_found = np.max(y_true[selected_indices])
    return np.max(y_true) - best_found

def evaluate_regime(df: pd.DataFrame, tabular_df: pd.DataFrame, vocab: dict, splits, regime_name: str):
    results = []
    
    ast_cols = [c for c in tabular_df.columns if c.startswith("op_") or c == "ast_depth"]
    config_cols = [c for c in tabular_df.columns if c not in ast_cols]
    
    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        print(f"Running {regime_name} - Fold {fold_idx + 1}/{len(splits)}")
        
        y_train = df.iloc[train_idx]["sharpe_full"].values
        y_val = df.iloc[val_idx]["sharpe_full"].values
        
        X_train_full = tabular_df.iloc[train_idx].values
        X_val_full = tabular_df.iloc[val_idx].values
        
        X_train_config = tabular_df.iloc[train_idx][config_cols].values
        X_val_config = tabular_df.iloc[val_idx][config_cols].values
        
        scaler_full = StandardScaler().fit(X_train_full)
        X_train_full_scaled = scaler_full.transform(X_train_full)
        X_val_full_scaled = scaler_full.transform(X_val_full)
        
        scaler_config = StandardScaler().fit(X_train_config)
        X_train_config_scaled = scaler_config.transform(X_train_config)
        X_val_config_scaled = scaler_config.transform(X_val_config)
        
        feat_all = prepare_neural_features(df, tabular_df, vocab, max_len=32)
        
        # update configs with scaled versions
        feat_train = []
        for i, idx in enumerate(train_idx):
            f = feat_all[idx].copy()
            f["config"] = X_train_config_scaled[i].astype(np.float32)
            feat_train.append(f)
            
        feat_val = []
        for i, idx in enumerate(val_idx):
            f = feat_all[idx].copy()
            f["config"] = X_val_config_scaled[i].astype(np.float32)
            feat_val.append(f)
        
        ds_train = SurrogateDataset(df.iloc[train_idx], feat_train, "sharpe_full")
        ds_val = SurrogateDataset(df.iloc[val_idx], feat_val, "sharpe_full")
        
        train_loader = DataLoader(ds_train, batch_size=64, shuffle=True)
        val_loader = DataLoader(ds_val, batch_size=64, shuffle=False)
        
        # 1. Mean Baseline
        mean_model = MeanBaseline()
        mean_model.fit(y_train)
        preds_mean = mean_model.predict(X_val_full_scaled)
        
        # 2. Config-Only LGBM
        config_lgbm = get_lgbm_model()
        config_lgbm.fit(X_train_config_scaled, y_train)
        preds_config_lgbm = config_lgbm.predict(X_val_config_scaled)
        
        # 3. Full LGBM
        full_lgbm = get_lgbm_model()
        full_lgbm.fit(X_train_full_scaled, y_train)
        preds_full_lgbm = full_lgbm.predict(X_val_full_scaled)
        
        # 4. Neural Surrogate (Sequence Encoder)
        vocab_size = len(vocab)
        config_dim = X_train_config_scaled.shape[1]
        neural_model = NeuralSurrogate(vocab_size, config_dim)
        neural_model = train_neural_surrogate(neural_model, train_loader, val_loader, epochs=50, lr=1e-3)
        preds_neural, sigmas_neural, _ = evaluate_neural_surrogate(neural_model, val_loader)
        
        models = {
            "Mean": preds_mean,
            "LGBM_ConfigOnly": preds_config_lgbm,
            "LGBM_Full": preds_full_lgbm,
            "Neural": preds_neural
        }
        
        # Add a Random search baseline for Regret calculation
        # We simulate this by random shuffling
        np.random.seed(42)
        preds_random = np.random.randn(len(y_val))
        models["Random"] = preds_random
        
        fold_results = {"fold": fold_idx, "metrics": {}}
        
        for name, preds in models.items():
            mae = mean_absolute_error(y_val, preds)
            rmse = np.sqrt(mean_squared_error(y_val, preds))
            
            if name == "Mean":
                spearman = 0.0
            else:
                spearman, _ = spearmanr(y_val, preds)
                if np.isnan(spearman):
                    spearman = 0.0
                    
            p1 = precision_at_k(y_val, preds, 0.01)
            p5 = precision_at_k(y_val, preds, 0.05)
            p10 = precision_at_k(y_val, preds, 0.10)
            
            regret_10 = regret_at_budget(y_val, preds, 10)
            regret_20 = regret_at_budget(y_val, preds, 20)
            regret_50 = regret_at_budget(y_val, preds, 50)
            
            model_metrics = {
                "MAE": mae,
                "RMSE": rmse,
                "Spearman": spearman,
                "Precision@1%": p1,
                "Precision@5%": p5,
                "Precision@10%": p10,
                "Regret@10": regret_10,
                "Regret@20": regret_20,
                "Regret@50": regret_50
            }
            
            if name == "Neural":
                nll = 0.5 * np.mean(np.log(sigmas_neural**2) + ((y_val - preds)**2) / (sigmas_neural**2))
                
                # Check coverage of prediction intervals
                errors = np.abs(y_val - preds)
                # 50% coverage corresponds to approx 0.674 standard deviations
                cov_50 = np.mean(errors < 0.674 * sigmas_neural)
                # 80% coverage corresponds to approx 1.28 standard deviations
                cov_80 = np.mean(errors < 1.28 * sigmas_neural)
                # 90% coverage corresponds to approx 1.645 standard deviations
                cov_90 = np.mean(errors < 1.645 * sigmas_neural)
                
                # Correlation between uncertainty and absolute error
                unc_err_corr, _ = spearmanr(sigmas_neural, errors)
                
                model_metrics["NLL"] = float(nll)
                model_metrics["Coverage_50%"] = float(cov_50)
                model_metrics["Coverage_80%"] = float(cov_80)
                model_metrics["Coverage_90%"] = float(cov_90)
                model_metrics["Uncertainty_Error_Corr"] = float(unc_err_corr)
                
            fold_results["metrics"][name] = {k: float(v) for k, v in model_metrics.items()}
            
        results.append(fold_results)
        
    return results

def main():
    print("Loading data...")
    df = load_benchmark("data/bench/bench_v2.parquet")
    print(f"Loaded {len(df)} configurations.")
    
    print("Building vocabulary and extracting tabular features...")
    vocab = build_vocab(df)
    tabular_df = extract_tabular_features(df)
    
    regimes = ["config_interpolation", "hypothesis_cold_start", "family_cold_start"]
    all_results = {}
    
    for regime in regimes:
        print(f"\n--- Starting Regime: {regime} ---")
        splits = get_splits(df, regime)
        res = evaluate_regime(df, tabular_df, vocab, splits, regime)
        
        avg_metrics = {}
        for fold in res:
            for model_name, metrics in fold["metrics"].items():
                if model_name not in avg_metrics:
                    avg_metrics[model_name] = {}
                for metric_name, val in metrics.items():
                    avg_metrics[model_name][metric_name] = avg_metrics[model_name].get(metric_name, 0.0) + val / len(res)
        
        all_results[regime] = {
            "folds": res,
            "average": avg_metrics
        }
        
    os.makedirs("data/surrogate", exist_ok=True)
    with open("data/surrogate/results.json", "w") as f:
        json.dump(all_results, f, indent=2)
        
    print("\nEvaluation complete. Results saved to data/surrogate/results.json")
    
    for regime in regimes:
        print(f"\n=== Average Results: {regime} ===")
        avg_metrics = all_results[regime]["average"]
        for model, metrics in avg_metrics.items():
            print(f"Model: {model}")
            for k, v in metrics.items():
                print(f"  {k}: {v:.4f}")

if __name__ == "__main__":
    main()
