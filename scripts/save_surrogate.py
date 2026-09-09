import os
import json
import torch
import pandas as pd
import joblib

from alphascout.surrogate.features import extract_tabular_features, prepare_neural_features, build_vocab
from alphascout.bo.experiment import get_pretrained_neural

def main():
    print("Loading benchmark data...")
    df = pd.read_parquet("data/bench/bench_v2.parquet")
    
    print("Extracting features...")
    tabular_df = extract_tabular_features(df)
    vocab = build_vocab(df)
    
    ast_cols = [c for c in tabular_df.columns if c.startswith("op_") or c == "ast_depth"]
    config_cols = [c for c in tabular_df.columns if c not in ast_cols]
    
    os.makedirs("data/surrogate", exist_ok=True)
    
    # Save vocab
    with open("data/surrogate/vocab.json", "w") as f:
        json.dump(vocab, f)
        
    families = df["family"].unique()
    
    for held_out_family in families:
        print(f"Training model holding out {held_out_family}...")
        train_idx = df[df["family"] != held_out_family].index.tolist()
        
        model, scaler = get_pretrained_neural(df, tabular_df, vocab, train_idx, config_cols)
        
        # Save model and scaler
        torch.save(model.state_dict(), f"data/surrogate/model_no_{held_out_family}.pt")
        joblib.dump(scaler, f"data/surrogate/scaler_no_{held_out_family}.joblib")
        
    print("Done pre-training all leave-one-family-out models.")

if __name__ == "__main__":
    main()

