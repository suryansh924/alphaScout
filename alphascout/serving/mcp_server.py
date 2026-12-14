import os
import json
import torch
import pandas as pd
import numpy as np
import joblib
from mcp.server.mcpserver import MCPServer
from typing import Dict, Any, Literal

from alphascout.surrogate.features import prepare_neural_features
from alphascout.surrogate.model import NeuralSurrogate
from alphascout.robustness.deflate import compute_dsr, compute_pbo
from alphascout.grammar.hypotheses import get as get_hypothesis
from alphascout.grammar.ast import evaluate
from alphascout.backtest.engine import run_backtest as run_engine_backtest
from alphascout.backtest.metrics import sharpe

# Initialize MCP Server
mcp = MCPServer("AlphaScout Research")

# Globals for caching
BENCH_DF = None
AGENT_HISTORY_FILE = os.environ.get("ALPHASCOUT_HISTORY", "data/agent_history.json")
MARKET_DATA = None # Will load lazily for stress_by_state

def _load_history() -> dict:
    if os.path.exists(AGENT_HISTORY_FILE):
        with open(AGENT_HISTORY_FILE, "r") as f:
            return json.load(f)
    return {}

def _save_history(history: dict):
    os.makedirs(os.path.dirname(AGENT_HISTORY_FILE), exist_ok=True)
    with open(AGENT_HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)

def _get_bench():
    global BENCH_DF
    if BENCH_DF is None:
        BENCH_DF = pd.read_parquet("data/bench/bench_v2.parquet")
    return BENCH_DF

@mcp.tool()
def get_research_history(hypothesis_id: str) -> str:
    """Get the history of configs evaluated by the agent for a specific hypothesis."""
    history = _load_history()
    hyp_hist = history.get(hypothesis_id, {"experiments": [], "best_so_far": None})
    return json.dumps(hyp_hist, indent=2)


def _find_config(rows: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Exact match only: by `config_hash`, or by every field the caller names.

    A request that names no grid field, or a value the grid does not hold,
    matches nothing -- never the nearest config.
    """
    if config.get("config_hash"):
        return rows[rows["config_hash"] == config["config_hash"]]
    columns = {"decay": "decay", "truncate": "truncation",
               "neutralization": "neutralization", "universe": "universe"}
    given = [k for k in columns if k in config]
    if not given and "params" not in config:
        return rows.iloc[0:0]
    for key in given:
        rows = rows[rows[columns[key]] == config[key]]
    return rows[rows["params"].map(json.loads) == config.get("params", {})]


@mcp.tool()
def run_backtest(hypothesis_id: str, config: str, mode: Literal["benchmark", "recompute"] = "benchmark") -> str:
    """Evaluate a config by either looking it up in the benchmark or recomputing from raw data."""
    # We expect config to be a JSON string, since dict arguments can sometimes be finicky in some clients
    # but FastMCP handles dicts too. We'll accept JSON string.
    try:
        config_dict = json.loads(config)
    except:
        return json.dumps({"error": "config must be a valid JSON string"})
        
    if mode == "recompute":
        from alphascout import config as asc_config
        from alphascout.data.panel_nse import load as load_panel
        from alphascout.backtest.metrics import sharpe, ic, max_drawdown
        from alphascout.backtest.engine import run_backtest as run_engine_backtest
        from alphascout.grammar.hypotheses import get as get_hypothesis
        from alphascout.grammar.ast import evaluate
        import hashlib
        
        global MARKET_DATA
        if MARKET_DATA is None:
            MARKET_DATA = {}
            for p in ["close", "open", "high", "low", "volume", "turnover", "vwap", "returns", "adv20"]:
                MARKET_DATA[p] = load_panel(p, "nse")
                
        dates = MARKET_DATA["close"].index
        returns = MARKET_DATA["returns"].values
        
        hyp = get_hypothesis(hypothesis_id)
        
        sig_df = evaluate(hyp.template, MARKET_DATA, config_dict.get("params", {}))
        signal = sig_df.values
        
        c = config_dict
        if "decay" not in c: c["decay"] = 4
        if "truncate" not in c: c["truncate"] = 0.01
        if "neutralization" not in c: c["neutralization"] = "none"
        if "costs_bps" not in c: c["costs_bps"] = 5.0
        if "delay" not in c: c["delay"] = 1
        if "winsorize_mad" not in c: c["winsorize_mad"] = 4.0
        if "universe" not in c: c["universe"] = "top1000"
        
        u_path = asc_config.market("nse").universe / f"{c['universe']}.parquet"
        if os.path.exists(u_path):
            univ_mask = pd.read_parquet(u_path).values
            signal = np.where(univ_mask, signal, np.nan)
            
        groups = None
        if c["neutralization"] == "sector":
            # Assuming sectors are in data_dir, if not we ignore
            pass
        elif c["neutralization"] == "market":
            groups = np.ones_like(signal)
            
        res = run_engine_backtest(signal, returns, c, groups=groups)
        
        fwd_returns = np.full_like(returns, np.nan)
        fwd_returns[:-1] = returns[1:]
        
        mkt_config = asc_config.market("nse")
        train_start = pd.Timestamp(mkt_config.train_start)
        holdout_start = pd.Timestamp(mkt_config.holdout_start)
        
        mask = (dates >= train_start) & (dates < holdout_start)
        # The last train day's forward return is the first holdout day: drop it.
        ic_mask = mask & np.append(mask[1:], False)
        ic_res = ic(res["raw_signal"][ic_mask], fwd_returns[ic_mask])
        pnl = res["pnl"][mask]
        turnover_daily = res["turnover"][mask]
        
        sharpe_val = float(sharpe(pnl))
        drawdown_val = float(max_drawdown(pnl))
        turn_valid = turnover_daily[~np.isnan(turnover_daily)]
        turnover_val = float(np.mean(turn_valid)) if len(turn_valid) > 0 else 0.0
        
        n_days = len(pnl)
        if n_days > 0:
            # Approx standard error for annualized Sharpe ratio
            se_sr = np.sqrt(252.0 / n_days * (1.0 + 0.5 * (sharpe_val**2) / 252.0))
            ci_margin = 1.96 * se_sr
        else:
            ci_margin = 0.0
            
        config_hash = c.get("config_hash")
        if not config_hash:
            config_hash = hashlib.md5(f"{hypothesis_id}_{json.dumps(c, sort_keys=True)}".encode()).hexdigest()
        
        output_res = {
            "sharpe": sharpe_val,
            "ic": float(ic_res["ic_mean"]),
            "turnover": turnover_val,
            "drawdown": drawdown_val,
            "ci_95": [sharpe_val - ci_margin, sharpe_val + ci_margin],
            "n_days": n_days,
            "config_hash": config_hash,
            "mode": "recompute"
        }
        
        hist = _load_history()
        if hypothesis_id not in hist:
            hist[hypothesis_id] = {"experiments": [], "best_so_far": None}
            
        existing = [e for e in hist[hypothesis_id]["experiments"] if e["config_hash"] == config_hash]
        if not existing:
            hist[hypothesis_id]["experiments"].append(output_res)
            best = hist[hypothesis_id]["best_so_far"]
            if best is None or output_res["sharpe"] > best["sharpe"]:
                hist[hypothesis_id]["best_so_far"] = output_res
            _save_history(hist)
            
        return json.dumps(output_res, indent=2)
        
    df = _get_bench()
    row = _find_config(df[df["hypothesis_id"] == hypothesis_id], config_dict)
    if len(row) == 0:
        return json.dumps({"error": f"Configuration {config_dict} not found in the grid."})
    if len(row) > 1:
        return json.dumps({"error": f"Configuration {config_dict} is ambiguous: "
                                    f"{len(row)} grid rows match. Give every field."})

    row = row.iloc[0]
    config_hash = row["config_hash"]
    
    # Calculate empirical CI based on folds
    fold_sharpes = [row[f"sharpe_fold_{i}"] for i in range(1, 7)]
    fold_sharpes = [x for x in fold_sharpes if not np.isnan(x)]
    mean_s = np.mean(fold_sharpes) if fold_sharpes else row["sharpe_full"]
    std_s = np.std(fold_sharpes) if fold_sharpes and len(fold_sharpes) > 1 else 0.5 # fallback noise
    
    # 95% CI roughly 1.96 * std / sqrt(N)
    ci_margin = 1.96 * (std_s / np.sqrt(max(1, len(fold_sharpes))))
    
    res = {
        "sharpe": float(row["sharpe_full"]),
        "ic": float(row["ic_mean"]),
        "turnover": float(row["turnover"]),
        "ci_95": [float(row["sharpe_full"] - ci_margin), float(row["sharpe_full"] + ci_margin)],
        "n_days": int(row["n_days"]),
        "config_hash": config_hash
    }
    
    # Save to history
    hist = _load_history()
    if hypothesis_id not in hist:
        hist[hypothesis_id] = {"experiments": [], "best_so_far": None}
        
    # Check if already in experiments
    existing = [e for e in hist[hypothesis_id]["experiments"] if e["config_hash"] == config_hash]
    if not existing:
        hist[hypothesis_id]["experiments"].append(res)
        
        best = hist[hypothesis_id]["best_so_far"]
        if best is None or res["sharpe"] > best["sharpe"]:
            hist[hypothesis_id]["best_so_far"] = res
            
        _save_history(hist)
        
    return json.dumps(res, indent=2)


@mcp.tool()
def propose_next_experiment(hypothesis_id: str, budget: int, lambda_robust: float = 0.5) -> str:
    """Propose the next experiment using the Neural Surrogate and Robustness-aware EI."""
    df = _get_bench()
    
    hyp_mask = df["hypothesis_id"] == hypothesis_id
    if not hyp_mask.any():
        return json.dumps({"error": "Unknown hypothesis"})
        
    family = df[hyp_mask].iloc[0]["family"]
    
    model_path = f"data/surrogate/model_no_{family}.pt"
    scaler_path = f"data/surrogate/scaler_no_{family}.joblib"
    vocab_path = "data/surrogate/vocab.json"
    
    if not os.path.exists(model_path):
        return json.dumps({"error": f"No pretrained model found for holding out {family}. Run scripts/save_surrogate.py first."})
        
    vocab = json.load(open(vocab_path))
    scaler = joblib.load(scaler_path)
    
    model = NeuralSurrogate(len(vocab), len(scaler.mean_))
    model.load_state_dict(torch.load(model_path))
    model.eval()
    
    # Load history to find unseen
    hist = _load_history().get(hypothesis_id, {"experiments": []})
    seen_hashes = set(e["config_hash"] for e in hist["experiments"])

    hyp_df = df[hyp_mask].copy()
    unseen_hashes = set(hyp_df["config_hash"]) - seen_hashes
    if not unseen_hashes:
        return json.dumps({"error": "No unexplored configurations remaining."})

    # Extract tabular features on full df to keep dimension matching
    from alphascout.surrogate.features import extract_tabular_features
    from alphascout.bo.neighbors import build_neighbor_map, robust_acquisition_scores

    # We only need to extract features once globally, but since we didn't cache it,
    # we do it on the full df to match scaler dimensions, then subset
    full_tabular_df = extract_tabular_features(df)
    tabular_df = full_tabular_df.loc[hyp_df.index]

    ast_cols = [c for c in tabular_df.columns if c.startswith("op_") or c == "ast_depth"]
    config_cols = [c for c in tabular_df.columns if c not in ast_cols]

    neural_feats = prepare_neural_features(hyp_df, tabular_df, vocab, max_len=32)

    # Predict mu/sigma for the WHOLE candidate space, not just the unseen
    # configs -- the spike penalty needs predicted means for neighbours too,
    # some of which may already be in `history`.
    with torch.no_grad():
        ast_seqs = torch.from_numpy(np.stack([f["ast_seq"] for f in neural_feats])).long()
        X_config = tabular_df[config_cols].values
        X_config_scaled = scaler.transform(X_config)
        configs = torch.from_numpy(X_config_scaled).float()

        mu, log_var = model(ast_seqs, configs)
        mu = mu.numpy()
        sigma = np.exp(0.5 * log_var.numpy())

    hashes = hyp_df["config_hash"].tolist()
    mu_map = dict(zip(hashes, mu))
    sigma_map = dict(zip(hashes, sigma))

    # spike_penalty(c) = predicted_mean(c) - mean(predicted_mean(neighbours(c))),
    # where neighbours are one grid step away on any axis (BUILD_AlphaScout.md
    # Phase 5). score(c) = UCB(c) - lambda_robust * spike_penalty(c).
    neighbor_map = build_neighbor_map(hyp_df)
    unseen_list = list(unseen_hashes)
    scores = robust_acquisition_scores(
        unseen_list, mu_map, sigma_map, neighbor_map, beta=2.0, lam=lambda_robust
    )

    best_hash = max(scores, key=scores.get)
    best_row = hyp_df[hyp_df["config_hash"] == best_hash].iloc[0]
    best_mu, best_sigma = mu_map[best_hash], sigma_map[best_hash]
    neighbor_mus = [mu_map[n] for n in neighbor_map.get(best_hash, ()) if n in mu_map]
    spike_penalty = (best_mu - sum(neighbor_mus) / len(neighbor_mus)) if neighbor_mus else 0.0
    ucb = best_mu + 2.0 * best_sigma

    return json.dumps({
        "config": json.loads(best_row["params"]),
        "full_config": {
            "config_hash": best_row["config_hash"],
            "params": json.loads(best_row["params"]),
            "decay": float(best_row["decay"]),
            "truncate": float(best_row["truncation"]),
            "neutralization": best_row["neutralization"],
            "universe": best_row["universe"],
            "costs_bps": 5.0,
            "delay": 1,
            "winsorize_mad": 4.0
        },
        "predicted": {
            "mu": float(best_mu),
            "sigma": float(best_sigma)
        },
        "rationale": f"Selected via NeuralBO with UCB={ucb:.2f} and robust penalty={spike_penalty:.2f} (n_neighbors={len(neighbor_mus)})"
    }, indent=2)


@mcp.tool()
def robustness_report(hypothesis_id: str) -> str:
    """Assess whether the best discovered config is robust or a spike."""
    hist = _load_history().get(hypothesis_id, {"experiments": []})
    exps = hist["experiments"]
    
    n_configs = len(exps)
    if n_configs < 5:
        return json.dumps({
            "verdict": "insufficient_evidence",
            "reason": f"Only {n_configs} configs tested. Need more to assess robustness."
        })
        
    df = _get_bench()
    hyp_mask = df["hypothesis_id"] == hypothesis_id
    full_hyp_df = df[hyp_mask]
    
    # We need fold sharpes matrix to compute PBO
    # shape (N_configs, S_folds)
    # But we only use the ones the agent actually evaluated!
    evaluated_hashes = [e["config_hash"] for e in exps]
    eval_df = full_hyp_df[full_hyp_df["config_hash"].isin(evaluated_hashes)]
    
    fold_cols = [f"sharpe_fold_{i}" for i in range(1, 7)]
    fold_matrix = eval_df[fold_cols].values
    
    pbo = compute_pbo(fold_matrix)
    
    best = max(exps, key=lambda x: x["sharpe"])
    sharpes = eval_df["sharpe_full"].values
    dsr = compute_dsr(best["sharpe"], sharpes, best["n_days"])
    
    verdict = "robust"
    if pbo > 0.3:
        verdict = "spike"
    if dsr < 0.95:
        verdict = "spike"
        
    return json.dumps({
        "plateau_score": 1.0 - pbo,
        "dsr": dsr,
        "pbo": pbo,
        "n_configs_tried": n_configs,
        "verdict": verdict
    }, indent=2)


@mcp.tool()
def stress_by_state(hypothesis_id: str, config: str) -> str:
    """Stress test the config by evaluating performance across market states (volatility terciles)."""
    try:
        config_dict = json.loads(config)
    except:
        return json.dumps({"error": "config must be a valid JSON string"})
        
    from alphascout import config as asc_config
    from alphascout.data.panel_nse import load as load_panel
    from alphascout.backtest.metrics import sharpe
    
    global MARKET_DATA
    if MARKET_DATA is None:
        MARKET_DATA = {}
        for p in ["close", "open", "high", "low", "volume", "turnover", "vwap", "returns", "adv20"]:
            MARKET_DATA[p] = load_panel(p, "nse")
            
    dates = MARKET_DATA["close"].index
    returns = MARKET_DATA["returns"].values
    
    hyp = get_hypothesis(hypothesis_id)
    
    try:
        # Evaluate AST to get signal
        sig_df = evaluate(hyp.template, MARKET_DATA, config_dict["params"])
        signal = sig_df.values
        
        # We need universe mask. Let's just use a dummy or load top1000
        # For a quick stress test, we'll just run backtest on the signal directly without universe mask
        # or load universe top1000
        u_path = asc_config.market("nse").universe / f"{config_dict.get('universe', 'top1000')}.parquet"
        if os.path.exists(u_path):
            univ_mask = pd.read_parquet(u_path).values
            signal = np.where(univ_mask, signal, np.nan)
            
        c = {"decay": 4, "truncate": 0.01, "neutralization": "none", "costs_bps": 5.0,
             "delay": 1, "winsorize_mad": 4.0, **config_dict}
            
        res = run_engine_backtest(signal, returns, c)
        pnl = res["pnl"]
        
        # Calculate market volatility (e.g. rolling 20d std of cross-sectional mean return)
        # or just cross-sectional dispersion
        market_returns = np.nanmean(returns, axis=1)
        rolling_vol = pd.Series(market_returns).rolling(20).std().values
        
        # Calculate dispersion (cross-sectional std)
        dispersion = np.nanstd(returns, axis=1)
        
        # Trim dates to full mask (train)
        mkt_config = asc_config.market("nse")
        train_start = pd.Timestamp(mkt_config.train_start)
        holdout_start = pd.Timestamp(mkt_config.holdout_start)
        full_mask = (dates >= train_start) & (dates < holdout_start)
        
        pnl_full = pnl[full_mask]
        vol_full = rolling_vol[full_mask]
        disp_full = dispersion[full_mask]
        
        def calc_terciles(metric, pnl_array):
            valid = ~np.isnan(metric)
            if not np.any(valid):
                return []
            q33 = np.nanpercentile(metric, 33)
            q67 = np.nanpercentile(metric, 67)
            
            t1 = pnl_array[metric <= q33]
            t2 = pnl_array[(metric > q33) & (metric <= q67)]
            t3 = pnl_array[metric > q67]
            
            return [
                {"tercile": "low", "sharpe": float(sharpe(t1)), "n_days": len(t1)},
                {"tercile": "mid", "sharpe": float(sharpe(t2)), "n_days": len(t2)},
                {"tercile": "high", "sharpe": float(sharpe(t3)), "n_days": len(t3)},
            ]
            
        by_vol = calc_terciles(vol_full, pnl_full)
        by_disp = calc_terciles(disp_full, pnl_full)
        
        # Approx CI 95 for each
        def add_ci(terciles):
            for t in terciles:
                if t["n_days"] > 0:
                    ci = 1.96 * (1.0 / np.sqrt(t["n_days"] / 252.0))
                    t["ci_95"] = [t["sharpe"] - ci, t["sharpe"] + ci]
                else:
                    t["ci_95"] = [0, 0]
            return terciles
            
        return json.dumps({
            "by_vol_tercile": add_ci(by_vol),
            "by_dispersion": add_ci(by_disp)
        }, indent=2)
    except Exception as e:
        return json.dumps({"error": str(e)})

if __name__ == "__main__":
    mcp.run()
