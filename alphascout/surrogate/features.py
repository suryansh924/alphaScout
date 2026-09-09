import json
import numpy as np
import pandas as pd
from typing import Dict, Any, List

from alphascout.grammar.ast import ASTNode, Field, Const, Param, Op
from alphascout.grammar.hypotheses import BY_ID

def get_ast_depth(node: ASTNode) -> int:
    if isinstance(node, Op):
        return 1 + max([get_ast_depth(a) for a in node.args] + [0])
    return 1

def count_ops(node: ASTNode, counts: Dict[str, int]):
    if isinstance(node, Op):
        counts[node.name] = counts.get(node.name, 0) + 1
        for a in node.args:
            count_ops(a, counts)
    elif isinstance(node, Field):
        counts[f"field_{node.name}"] = counts.get(f"field_{node.name}", 0) + 1

def extract_tabular_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts tabular features for GBDT.
    - decay (numeric)
    - truncation (numeric)
    - universe (one-hot)
    - AST structure (depth, op counts)
    - params (w, k, etc.) filled with -1 or mean.
    """
    rows = []
    
    # Track all seen parameters and ops across the dataset
    all_params = set()
    all_ops = set()
    
    # First pass to find all unique ops/fields and params
    for _, row in df.iterrows():
        hyp = BY_ID[row["hypothesis_id"]]
        params = json.loads(row["params"])
        all_params.update(params.keys())
        
        counts = {}
        count_ops(hyp.template, counts)
        all_ops.update(counts.keys())
        
    all_params = sorted(list(all_params))
    all_ops = sorted(list(all_ops))
    
    for _, row in df.iterrows():
        hyp = BY_ID[row["hypothesis_id"]]
        params = json.loads(row["params"])
        
        feat = {
            "decay": float(row["decay"]),
            "truncation": float(row["truncation"]),
            "universe_top1000": 1 if row["universe"] == "top1000" else 0,
            "universe_top3000": 1 if row["universe"] == "top3000" else 0,
            "universe_top500": 1 if row["universe"] == "top500" else 0, # just in case
            "neutralization_none": 1 if row["neutralization"] == "none" else 0,
            "neutralization_sector": 1 if row["neutralization"] == "sector" else 0,
            "neutralization_subindustry": 1 if row["neutralization"] == "subindustry" else 0,
            "ast_depth": get_ast_depth(hyp.template)
        }
        
        # Op counts
        counts = {}
        count_ops(hyp.template, counts)
        for op in all_ops:
            feat[f"op_{op}"] = counts.get(op, 0)
            
        # Params
        for p in all_params:
            feat[f"param_{p}"] = float(params.get(p, -1.0))
            
        rows.append(feat)
        
    return pd.DataFrame(rows)

def get_ast_sequence(node: ASTNode) -> List[str]:
    """Pre-order traversal of AST to generate token sequence."""
    if isinstance(node, Op):
        seq = [f"op_{node.name}"]
        for a in node.args:
            seq.extend(get_ast_sequence(a))
        return seq
    elif isinstance(node, Field):
        return [f"field_{node.name}"]
    elif isinstance(node, Param):
        return ["param"]
    elif isinstance(node, Const):
        return ["const"]
    return ["unknown"]

def build_vocab(df: pd.DataFrame) -> Dict[str, int]:
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for _, row in df.iterrows():
        hyp = BY_ID[row["hypothesis_id"]]
        seq = get_ast_sequence(hyp.template)
        for token in seq:
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab

def prepare_neural_features(df: pd.DataFrame, tabular_df: pd.DataFrame, vocab: Dict[str, int], max_len: int = 32) -> List[Dict[str, Any]]:
    """
    Returns a list of dicts for each row, containing tensors for the Neural Surrogate.
    For simplicity, we use the tabular features as the 'config' (and AST bag-of-words).
    A more advanced version would encode AST separately.
    Includes the tokenized AST sequence.
    """
    # For AST + Config model, we can simply use the tabular features.
    # To properly separate AST and config, we can split the columns.
    
    ast_cols = [c for c in tabular_df.columns if c.startswith("op_") or c == "ast_depth"]
    config_cols = [c for c in tabular_df.columns if c not in ast_cols]
    
    # We should return a list of dicts: {"ast": tensor, "config": tensor}
    features = []
    
    for idx, (_, row) in enumerate(df.iterrows()):
        hyp = BY_ID[row["hypothesis_id"]]
        seq = get_ast_sequence(hyp.template)
        
        token_ids = [vocab.get(t, vocab["<UNK>"]) for t in seq]
        if len(token_ids) > max_len:
            token_ids = token_ids[:max_len]
        else:
            token_ids = token_ids + [vocab["<PAD>"]] * (max_len - len(token_ids))
            
        ast_tensor = tabular_df.iloc[idx][ast_cols].values.astype(np.float32)
        config_tensor = tabular_df.iloc[idx][config_cols].values.astype(np.float32)
        
        features.append({
            "ast_seq": np.array(token_ids, dtype=np.int64),
            "ast": ast_tensor,
            "config": config_tensor,
            "all_tabular": tabular_df.iloc[idx].values.astype(np.float32)
        })
        
    return features

