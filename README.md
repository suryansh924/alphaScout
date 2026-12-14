# AlphaScout

[![CI](https://github.com/suryansh924/alphaScout/actions/workflows/ci.yml/badge.svg)](https://github.com/suryansh924/alphaScout/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Dashboard](https://img.shields.io/badge/results-dashboard-2ea44f.svg)](https://suryansh924.github.io/alphaScout/)

### Can smart search find a trading edge faster than random guessing?

**Only when the edge leaves a trail to follow.** I hid edges of known size in real
market data, then measured how many backtests each search method needed to find them.

Built around a survivorship-free NSE (India) panel made from raw exchange files:
3,162 securities over 15 years, including 693 that stopped trading. A US panel is the
second market.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/edge_shape_dark.svg">
  <img alt="Bayesian optimisation beats random search when settings near the edge also gain; with no trail the two are equal" src="docs/img/edge_shape_light.svg">
</picture>

**[Open the interactive dashboard →](https://suryansh924.github.io/alphaScout/)**

## Four findings

| | Finding | Evidence |
| --- | --- | --- |
| 1 | **A trail is what makes smart search work.** When nearby settings share the edge, Bayesian optimisation needs far fewer backtests. | 37 vs 94 backtests (+2 Sharpe, clear trail) |
| 2 | **On a realistic edge its lead is small and unproven.** | 23 vs 31 backtests at best; not statistically significant |
| 3 | **TPE was the strongest off-the-shelf alternative.** | Beats random at 2 of 3 edge sizes, one only just |
| 4 | **Finding faster was not shown to mean earning more.** | No method's picks beat random's on unseen data |

## How the test works

1. **Plant** an edge of known size in one setting of a trading strategy.
2. **Search** up to 100 of 512+ settings with each method, seeing training data only.
3. **Score** how soon it finds the edge, across 30 strategy ideas × 5 random seeds.

The answer is known in advance, so a lucky or overfitted result cannot pass as a discovery.

## Why the numbers can be trusted

- **Prices checked against the market:** 852 of 859 NSE corporate actions are verified
  against the price jump actually printed.
- **Plans written down:** the [analysis plan](docs/ANALYSIS_PLAN.md) fixes metrics and
  tests, and marks every later change.
- **Proper statistics:** paired bootstrap, sign-flip tests, Holm correction and a power analysis.
- **Lookahead guarded:** a canary test fails if future data leaks into a signal.

## Limits

- The trail experiments add the edge directly to scores, a shape that favours Bayesian optimisation.
- The trail and method comparisons use US data, which is survivorship-biased.
- The first experiment could only detect gaps of 13+ backtests, so "not significant"
  there does not mean "no difference".

## Go deeper

| | |
| --- | --- |
| [Results in detail](docs/RESULTS.md) | Every table, test and reference |
| [Data pipeline](docs/DATA.md) | Renames, corporate actions, point-in-time universes |
| [Reproduce and run](docs/REPRODUCE.md) | Rebuild from scratch, or use the MCP server |
| [Analysis plan](docs/ANALYSIS_PLAN.md) | Hypotheses and decision rules |

## Quickstart

```bash
uv venv --python 3.12 .venv && uv pip install -e ".[dev,surrogate,serve,bench]"
.venv/bin/pytest
```

**Built with** Python, NumPy, pandas, PyTorch, scikit-learn, BoTorch, Optuna and SMAC ·
[MIT license](LICENSE) · [Cite](CITATION.cff)
