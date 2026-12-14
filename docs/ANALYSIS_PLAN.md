# Analysis plan: positive-control experiment

Written before any result of this experiment was computed.

## Claim under test

> When a hypothesis has a real edge of known size, sequential search finds it in
> fewer experiments than grid or random search, and what it finds survives
> out of sample. When nothing is planted, faster search does not create survival.

## Design

* **Arms.** Planted uplift of 0.0 (real returns), +0.5, +1.0, +2.0 annualised
  train-window Sharpe at one randomly chosen config per hypothesis (fixed seed).
* **Planting.** `r'[t] = r[t] + c * w*[t]`, where `w*` is the planted config's
  position on day `t`. Each hypothesis gets its own world. Signals are computed
  from the unperturbed panel. `c` is solved on the train window only, and the same
  `c` applies out of sample, so the edge is persistent by construction.
* **Space.** At least 512 configs per hypothesis.
* **Strategies.** Random, Grid (lexicographic sweep), GP-BO, Neural-BO (β=1),
  Robust-BO (β=1, λ=0.5). 30 hypotheses × 5 seeds, traces to 100 evaluations.
* **Markets.** NSE: the 2023+ window was already read by the earlier experiment,
  so it is **not** an untouched test. US: 2023+ has not been read by any search
  experiment in this repo, and is the fresh test (survivorship caveat applies).

## Metrics

1. **Discovery** (planted arms): the selected config has at least 90% of the
   largest true uplift in the grid.
2. **Experiments to discovery**, censored at 100.
3. **Captured uplift out of sample**: holdout Sharpe of the selected config with
   the plant, minus its holdout Sharpe without it.
4. **OOS Sharpe** and **IS − OOS gap** of the selected config.

## Primary comparisons

At budget 50, in each market and arm: GP-BO vs Grid, GP-BO vs Random,
Neural-BO vs Random, Neural-BO vs GP-BO, Robust-BO vs Neural-BO.
Primary metrics: experiments to discovery (planted arms) and OOS Sharpe.
Other budgets and metrics are descriptive.

## Significance

Seeds are averaged within a hypothesis, so the unit of analysis is the
hypothesis (n=30), not the run (n=150). Paired bootstrap 95% CI over hypotheses,
paired sign-flip test, Holm correction within each (market, metric) family.
A difference is claimed only if its Holm-adjusted p < 0.05.

## Amendment 1 (post hoc: written after the results above were seen)

The lexicographic grid turned out to be a weak baseline: 100 experiments cover
only the first few parameter values. One strategy is added, specified here before
it was run.

* **Coarse grid.** Every axis gets refinement levels: level 0 is its two ends,
  each later level bisects the remaining gaps (on the value's position in the
  axis). `universe` is categorical and all level 0. A config's level is the
  largest level among its axes. Configs are visited level by level, in random
  order within a level. 5 seeds.
* **Added primary comparisons.** GP-BO vs Coarse grid, Coarse grid vs Random.
* **Correction.** They join the same Holm family per (market, metric) as the
  original five, so the original adjusted p-values can only rise.
