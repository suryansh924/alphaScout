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

## Phase 2 plan (2026-12-14)

Written after all Phase 1 results had been seen, and before any Phase 2 search,
timing run or power calculation. It is committed before any of them run.
Background and references: [literature-notes.md](literature-notes.md).

### What is already known, and one correction

The current plant is **not** a needle. Measured on the US train window, a config
one grid step from the planted one gets a median 96% of the planted gain, and four
steps away 69%; about 6% of configs reach 90% of the largest gain. The
literature notes assume the edge sits in one config; it does not. The current
world is therefore kept as a reference arm, and a true needle is added to the
sweep. Phase 1's "GP-BO" is GP with an upper-confidence-bound rule (beta = 2),
not expected improvement.

### Data

US train window only for search and for the primary metric. **No NSE file that
holds 2023-2025 results is opened or scored.** The power analysis recomputes NSE
experiments-to-find from the search traces and train-window moments alone.

### Hypotheses

* **H1 (needle).** With the edge in one config only, GP-BO does not find it in
  fewer experiments than Random.
* **H2 (structure).** When neighbouring configs share the edge, GP-BO finds it in
  fewer experiments than Random at some width.
* **H3 (surrogates).** TPE, SMAC and HEBO each find the current plant in fewer
  experiments than Random.
* **H4 (noise).** A noise-aware acquisition finds the +0.5 plant in fewer
  experiments than Random, and than GP-BO.

### Structure sweep (US, +1.0 and +2.0)

The gain is set directly on each config's train-window Sharpe (not through
returns): `sharpe_j = base_j + U * exp(-d_j^2 / (2 w^2))`, where `base_j` is the
unplanted Sharpe, `U` the planted uplift, and `d_j` the Euclidean distance from
the planted config, with each ordered axis (every parameter, truncation, decay)
scaled to [0, 1] by position. The planted config is the same one as in Phase 1.

* Widths `w`: **0** (needle: only the planted config gains), **0.10** (small),
  **0.25** (medium), **0.50** (large). One step on an 8-value axis is d = 0.14.
* **current**: the Phase 1 return-level plant, reused from the existing traces.
* Strategies: GP-BO, Random, Coarse grid. 30 hypotheses x 5 seeds, 100
  experiments, seeds as in Phase 1.

### Extra baselines and noisy EI (US, current plant, +0.5 / +1.0 / +2.0)

* **TPE** (optuna `TPESampler`), **SMAC** (`HyperparameterOptimizationFacade`,
  random-forest surrogate), **HEBO**. Each sees one integer per ordered axis (the
  value's position). Library defaults, except the seed. A suggestion that was
  already evaluated costs no experiment: the known value is reported back and a
  new suggestion requested; after 20 repeats in a row a random unseen config is
  evaluated, and the number of such fallbacks is reported.
* **NEI-BO**: BoTorch GP with learned noise on GP-BO's features,
  `qLogNoisyExpectedImprovement`, 2 random initial points.
* **EI-BO** (descriptive ablation, to separate the acquisition rule from noise
  handling): the same GP with `qLogExpectedImprovement` on the best observed value.

The evaluations are deterministic: "noise" means a config's in-sample Sharpe
differing from what its neighbours suggest, which the GP may treat as noise.

### Metrics

* **Primary:** experiments to discovery, censored at 100, with discovery as in
  Phase 1 (current pick has at least 90% of the largest true gain in the grid).
* **Secondary:** OOS Sharpe at 50 experiments for the current-plant baselines.
  This is a second read of US 2023+, on a survivorship-biased panel, so it is used
  only to compare methods.
* **Descriptive:** share found by 50 experiments, convergence curves, share of
  configs that qualify at each width, fallback counts, all other comparisons
  (including against Coarse grid).

### Tests

As in Phase 1: seeds averaged within a hypothesis (n = 30), paired bootstrap 95%
CI, two-sided paired sign-flip test, Holm correction per (market, metric) family.
Phase 2 is its own family and does not change Phase 1's adjusted p-values.

Primary family, US experiments to discovery, **19 comparisons**:

* GP-BO vs Random at w = 0, 0.10, 0.25, 0.50, for +1.0 and +2.0 (8)
* TPE, SMAC, HEBO, each vs Random, at +0.5, +1.0, +2.0 (9)
* NEI-BO vs Random and NEI-BO vs GP-BO at +0.5 (2)

Secondary family, US OOS Sharpe: the 11 baseline and NEI-BO comparisons.

### Decision rule

* "A is faster than B" is claimed only if the Holm-adjusted p < 0.05 and A's mean
  is lower. Anything else is reported as "not established", never as "equal".
* **Structure:** for each uplift, GP-BO's advantage "appears at width w" only if
  it is claimed at w and at every larger width. Any other pattern is reported as
  it is.
* **Noise:** noise-aware acquisition "closes the gap at +0.5" only if NEI-BO is
  claimed faster than Random there. "Noise was the reason" additionally needs
  NEI-BO claimed faster than GP-BO, and is read beside the EI-BO ablation.
* **H1** is not proven by a non-significant result; it is reported with the
  detectable effect size.
* No further strategy, width or setting is added or tuned after results are seen.
  Any change forced by a bug is recorded here as an amendment.

### Power analysis (existing Phase 1 results, no new runs)

For each market and uplift, the per-hypothesis (seed-averaged) differences in
experiments-to-find are centred, shifted by a gap, and resampled 30 at a time.
The minimum detectable gap is the smallest shift at which the sign-flip test
rejects in 80% of resamples at alpha = 0.05 / 21 (the strictest Holm step of
Phase 1's family: 7 pairs x 3 uplifts). The uncorrected alpha = 0.05 value and
a normal-theory check are reported beside it.

### Phase 2, amendment 1 (2026-12-14): HEBO dropped

Made after the sweep had run but before any Phase 2 result had been analysed, and
before any HEBO search had completed. HEBO was timed at 2,361 s per seed on the
loaded machine, about 42 hours for its registered runs. It is removed for cost,
not for anything it found.

* H3 covers TPE and SMAC only.
* Primary family: **16 comparisons** (8 sweep, 6 baseline, 2 NEI-BO).
* Secondary family: **8 comparisons** (TPE and SMAC at three uplifts, NEI-BO at
  +0.5 against Random and GP-BO). The 11 registered above included NEI-BO's two.
* What is lost: the noise-robust state-of-the-art baseline. "BO does or does not
  beat Random" here says nothing about HEBO.
