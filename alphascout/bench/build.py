import hashlib
import json
import time
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

from alphascout import config
from alphascout.backtest.engine import run_backtest
from alphascout.backtest.metrics import ic, max_drawdown, sharpe, turnover_mean
from alphascout.backtest.walkforward import generate_folds, get_holdout_mask
from alphascout.bench.grid import generate_grid
from alphascout.data.panel_nse import load as load_panel
from alphascout.grammar.ast import evaluate
from alphascout.grammar.hypotheses import ALL as HYPOTHESES


def compute_hash(hyp_id: str, cfg: dict) -> str:
    s = f"{hyp_id}_{json.dumps(cfg, sort_keys=True)}"
    return hashlib.md5(s.encode()).hexdigest()

def process_config(h_id, h_family, c, raw_signal, returns, dates, mkt_config, univ_mask, groups_sector, groups_subind):
    start_time = time.time()
    try:
        # Apply universe mask to signal (set non-universe to NaN)
        signal = np.where(univ_mask, raw_signal, np.nan)
        
        # Neutralization groups
        neut = c["neutralization"]
        groups = None
        if neut == "sector" and groups_sector is not None:
            groups = groups_sector
        elif neut == "subindustry" and groups_subind is not None:
            groups = groups_subind
        elif neut == "market":
            groups = np.ones_like(signal)

        # Run backtest
        res = run_backtest(signal, returns, c, groups=groups)
        pnl = res["pnl"]
        
        # Masks
        train_start = pd.Timestamp(mkt_config.train_start)
        holdout_start = pd.Timestamp(mkt_config.holdout_start)
        full_mask = (dates >= train_start) & (dates < holdout_start)
        holdout_mask = (dates >= holdout_start) & (dates <= pd.Timestamp(mkt_config.end))
        
        pnl_full = pnl[full_mask]
        pnl_holdout = pnl[holdout_mask]
        
        sharpe_f = sharpe(pnl_full)
        sharpe_h = sharpe(pnl_holdout)
        
        # Folds
        folds = list(generate_folds(dates, mkt_config))
        fold_sharpes = {}
        for f_name, f_train, f_test in folds:
            fold_sharpes[f_name] = sharpe(pnl[f_test])
        
        # IC
        fwd_returns = np.full_like(returns, np.nan)
        fwd_returns[:-1] = returns[1:]
        ic_res = ic(signal[full_mask], fwd_returns[full_mask])
        
        turnover = turnover_mean(res["turnover"][full_mask])
        mdd = max_drawdown(pnl_full)
        
        run_sec = time.time() - start_time
        
        row = {
            "hypothesis_id": h_id,
            "family": h_family,
            "config_hash": compute_hash(h_id, c),
            "params": json.dumps(c["params"]),
            "decay": c["decay"],
            "truncation": c["truncate"],
            "neutralization": c["neutralization"],
            "universe": c["universe"],
            "sharpe_full": sharpe_f,
            "ic_mean": ic_res["ic_mean"],
            "ic_ir": ic_res["ic_ir"],
            "turnover": turnover,
            "max_dd": mdd,
            "sharpe_holdout": sharpe_h,
            "n_days": len(pnl_full),
            "run_seconds": run_sec,
        }
        for i in range(1, 7):
            fname = f"fold_{i}"
            row[f"sharpe_fold_{i}"] = fold_sharpes.get(fname, np.nan)
            
        return row
    except Exception as e:
        print(f"Error in backtest {h_id} {c}: {e}", file=sys.stderr)
        return None


def main():
    mkt_config = config.market("nse")
    
    panel_names = ["close", "open", "high", "low", "volume", "turnover", "vwap", "returns", "adv20"]
    panel = {}
    print("Loading panels...")
    for p in panel_names:
        panel[p] = load_panel(p, "nse")
        
    dates = panel["close"].index
    returns = panel["returns"].values
    
    # Load universe masks
    print("Loading universes...")
    univ_masks = {}
    for u in ["top1000", "top500"]:
        u_path = mkt_config.universe / f"{u}.parquet"
        if u_path.exists():
            univ_masks[u] = pd.read_parquet(u_path).values
        else:
            print(f"Warning: universe {u} not found.")
            univ_masks[u] = np.zeros_like(returns, dtype=bool)

    groups_sector = panel.get("sector").values if "sector" in panel else None
    groups_subind = panel.get("subindustry").values if "subindustry" in panel else None
    
    # Precompute signals for each unique hypothesis param combination
    jobs = []
    print("Precomputing hypothesis signals...")
    for h in tqdm(HYPOTHESES, desc="Hypotheses"):
        # Unique parameter configs
        configs = list(generate_grid(h))
        # Find unique params dict strings
        unique_params = {}
        for c in configs:
            p_str = json.dumps(c["params"], sort_keys=True)
            if p_str not in unique_params:
                try:
                    sig_df = evaluate(h.template, panel, c["params"])
                    unique_params[p_str] = sig_df.values
                except Exception as e:
                    print(f"Error evaluating {h.id} params={p_str}: {e}")
                    unique_params[p_str] = None
        
        for c in configs:
            p_str = json.dumps(c["params"], sort_keys=True)
            sig = unique_params.get(p_str)
            if sig is not None:
                jobs.append((h, c, sig))

    print(f"Total configurations to backtest: {len(jobs)}")
    
    # We can parallelize the backtest evaluation
    # To reduce memory overhead, we'll iterate locally or use joblib with threading
    # because passing `sig` arrays across processes might be slow, but numpy arrays 
    # can be memory mapped if they are passed.
    
    results = joblib.Parallel(n_jobs=-1, prefer="threads")(
        joblib.delayed(process_config)(
            h.id, h.family, c, sig, returns, dates, mkt_config, 
            univ_masks[c["universe"]], groups_sector, groups_subind
        )
        for h, c, sig in tqdm(jobs, desc="Running Backtests")
    )
    
    valid_results = [r for r in results if r is not None]
    
    df = pd.DataFrame(valid_results)
    
    # Split the holdout performance into a separate file as per the "locked holdout rule"
    holdout_df = df[['config_hash', 'sharpe_holdout']].copy()
    holdout_path = config.BENCH / "bench_holdout.parquet"
    holdout_path = config.BENCH / "bench_holdout_v2.parquet"
    print(f"Saving holdout data to {holdout_path}")
    holdout_df.to_parquet(holdout_path, index=False)
    
    df = df.drop(columns=['sharpe_holdout'])
    out_path = config.BENCH / "bench.parquet"
    out_path = config.BENCH / "bench_v2.parquet"
    print(f"Saving {len(df)} rows to {out_path}")
    df.to_parquet(out_path, index=False)

if __name__ == "__main__":
    main()
