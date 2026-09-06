import hashlib
import json
import time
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

def process_config(h, c, panel, dates, mkt_config):
    start_time = time.time()
    try:
        # evaluate AST
        raw_signal_df = evaluate(h.template, panel, c["params"])
        raw_signal = raw_signal_df.values

        # Get returns matrix
        returns = panel["returns"].values
        
        # Determine universe mask
        universe_name = c["universe"]
        univ_path = mkt_config.universe / f"{universe_name}.parquet"
        if not univ_path.exists():
            return None
        univ_df = pd.read_parquet(univ_path)
        # Reindex univ_df to match dates if necessary. Actually the rows match dates.
        univ_mask = univ_df.values
        
        # Apply universe mask to signal (set non-universe to NaN)
        # Note: univ_mask is boolean.
        raw_signal = np.where(univ_mask, raw_signal, np.nan)
        
        # Neutralization groups
        neut = c["neutralization"]
        groups = None
        if neut == "sector" and "sector" in panel:
            groups = panel["sector"].values
        elif neut == "subindustry" and "subindustry" in panel:
            groups = panel["subindustry"].values
        elif neut == "market":
            groups = np.ones_like(raw_signal)

        # Run backtest
        res = run_backtest(raw_signal, returns, c, groups=groups)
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
            fold_sharpes[f"{f_name}"] = sharpe(pnl[f_test])
        
        # IC
        # Forward returns: shift returns by -1
        fwd_returns = np.full_like(returns, np.nan)
        fwd_returns[:-1] = returns[1:]
        
        ic_res = ic(raw_signal[full_mask], fwd_returns[full_mask])
        
        turnover = turnover_mean(res["turnover"][full_mask])
        mdd = max_drawdown(pnl_full)
        
        run_sec = time.time() - start_time
        
        row = {
            "hypothesis_id": h.id,
            "family": h.family,
            "config_hash": compute_hash(h.id, c),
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
        print(f"Error {h.id} {c}: {e}")
        return None

def main():
    mkt_config = config.market("nse")
    
    # Load required panels
    panel_names = ["close", "open", "high", "low", "volume", "turnover", "vwap", "returns", "adv20"]
    panel = {}
    print("Loading panels...")
    for p in panel_names:
        panel[p] = load_panel(p, "nse")
    
    dates = panel["close"].index
    
    print("Generating jobs...")
    jobs = []
    for h in HYPOTHESES:
        for c in generate_grid(h):
            jobs.append((h, c))
            
    print(f"Total configurations: {len(jobs)}")
    
    # Run in parallel
    results = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(process_config)(h, c, panel, dates, mkt_config)
        for h, c in tqdm(jobs, desc="Evaluating configurations")
    )
    
    valid_results = [r for r in results if r is not None]
    
    df = pd.DataFrame(valid_results)
    out_path = config.BENCH / "bench.parquet"
    print(f"Saving {len(df)} rows to {out_path}")
    df.to_parquet(out_path, index=False)

if __name__ == "__main__":
    main()
