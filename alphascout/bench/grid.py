import itertools
from typing import Iterator

from alphascout.grammar.hypotheses import Hypothesis

# Backtest grid options
DECAY_VALUES = [1, 2, 4, 8]
TRUNCATION_VALUES = [0.005, 0.01, 0.05, 0.08]
NEUTRALIZATION_VALUES = ['none', 'sector', 'subindustry']
TRUNCATION_VALUES = [0.001, 0.0025, 0.005, 0.01]  # Calibrated to actual signal weight distribution
NEUTRALIZATION_VALUES = ['none']  # 'sector', 'subindustry' removed until PIT data exists for NSE
UNIVERSE_VALUES = ['top1000', 'top500']

def generate_grid(hypothesis: Hypothesis) -> Iterator[dict]:
    """Generates all configurations for a given hypothesis."""
    # Generate param combinations
    param_names = list(hypothesis.param_space.keys())
    param_values = [hypothesis.param_space[p] for p in param_names]
    
    if not param_values:
        param_combinations = [{}]
    else:
        param_combinations = [
            dict(zip(param_names, prod)) 
            for prod in itertools.product(*param_values)
        ]

    for p_combo, dec, trunc, neut, uni in itertools.product(
        param_combinations,
        DECAY_VALUES,
        TRUNCATION_VALUES,
        NEUTRALIZATION_VALUES,
        UNIVERSE_VALUES
    ):
        yield {
            "params": p_combo,
            "decay": dec,
            "truncate": trunc,
            "neutralization": neut,
            "universe": uni,
            "costs_bps": 5.0,  # Fixed as per spec
            "delay": 1,        # Fixed as per spec
            "winsorize_mad": 4.0 # Fixed as per spec
        }
