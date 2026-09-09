import pandas as pd
from typing import List, Tuple

class Oracle:
    def __init__(self, bench_df: pd.DataFrame, target_col: str = "sharpe_full"):
        self.df = bench_df.copy()
        self.target_col = target_col
        if "config_hash" not in self.df.columns:
            raise ValueError("Expected 'config_hash' in oracle dataframe.")
        self._lookup = self.df.set_index("config_hash")
        
    def get_candidate_space(self, hypothesis_id: str) -> pd.DataFrame:
        space = self.df[self.df["hypothesis_id"] == hypothesis_id].copy()
        perf_cols = ["sharpe_full", "ic_mean", "ic_ir", "turnover", "max_dd", "n_days", "run_seconds"]
        perf_cols += [c for c in space.columns if c.startswith("sharpe_fold_")]
        perf_cols += ["sharpe_holdout"]
        return space.drop(columns=[c for c in perf_cols if c in space.columns])

    def get_true_label(self, config_hash: str) -> float:
        return self._lookup.at[config_hash, self.target_col]


class SearchEnvironment:
    def __init__(self, oracle: Oracle, hypothesis_id: str, budget: int):
        self.oracle = oracle
        self.hypothesis_id = hypothesis_id
        self.budget = budget
        
        self.candidate_space = self.oracle.get_candidate_space(hypothesis_id)
        if len(self.candidate_space) == 0:
            raise ValueError(f"No candidates found for hypothesis {hypothesis_id}")
            
        self.history: List[Tuple[str, float]] = []
        self.best_sharpe = float("-inf")
        self.best_config_hash = None
        self.steps_taken = 0
        
        all_configs = self.candidate_space["config_hash"].values
        all_sharpes = [self.oracle.get_true_label(c) for c in all_configs]
        self.true_best_sharpe = max(all_sharpes)
        
    def evaluate(self, config_hash: str) -> float:
        if self.steps_taken >= self.budget:
            raise RuntimeError("Budget exhausted")
            
        if config_hash not in self.candidate_space["config_hash"].values:
            raise ValueError(f"config_hash {config_hash} is not in the candidate space.")
            
        sharpe = self.oracle.get_true_label(config_hash)
        self.history.append((config_hash, sharpe))
        self.steps_taken += 1
        
        if sharpe > self.best_sharpe:
            self.best_sharpe = sharpe
            self.best_config_hash = config_hash
            
        return sharpe

    def is_done(self) -> bool:
        return self.steps_taken >= self.budget
        
    def get_regret(self) -> float:
        if self.steps_taken == 0:
            return float("inf")
        return self.true_best_sharpe - self.best_sharpe
