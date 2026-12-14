# Results in detail

The full experiment write-up: design, tables, significance tests, limits and references.

[← Back to the overview](../README.md)

## Positive control

[Analysis plan](ANALYSIS_PLAN.md) (written before the results; the coarse
grid was added afterwards, as amendment 1) ·
[dashboard](https://suryansh924.github.io/alphaScout/) ([source](dashboard.html)) ·
[data/control/results/](../data/control/results/)

**Reproducing these numbers.** Code and committed results are at `6f076b9`. From a
clean checkout of it, the oracle for both markets was rebuilt from the panels and
matched, and a fresh search on six hypotheses per market gave identical traces
(72,000 rows each, 0 differ). The panels are not in git, so a re-download that
differs at source would change the numbers. After building the oracle:

```bash
OMP_NUM_THREADS=1 python -m alphascout.control.search --market us \
  --verify rev_price_delta mom_skip_month vol_low_vol liq_rank_adv vlm_vwap_corr_lag rg_overnight_gap
```

**Setup.** One config per hypothesis is chosen at random, and returns are changed to
`r'[t] = r[t] + c * w*[t]`, where `w*` is that config's position. `c` is solved on
the train window so that config gains +0.5, +1.0 or +2.0 annualised Sharpe.
Correlated configs gain part of it, and the true gain of every config is known.
Each hypothesis has 512+ configs; 30 hypotheses × 5 seeds; every one of 100
experiments is logged. A run has **found** the edge when its current best in-sample
pick has at least 90% of the largest true gain (about 6% of configs qualify).

**The control works.** At 50 experiments, the out-of-sample Sharpe gained by GP-BO's
pick, against the same config without the plant:

| Planted (in-sample) | +0.5 | +1.0 | +2.0 |
| ------------------- | ---- | ---- | ---- |
| NSE, 2023–2025      | 0.34 | 0.74 | 2.10 |
| US, 2023–2025       | 0.26 | 0.62 | 1.42 |

**Experiments to find the edge** (mean; a run that never finds it counts as 100):

| Market | Planted | GP-BO | Random | Coarse grid | Neural-BO | Robust-BO | Grid |
| ------ | ------- | ----- | ------ | ----------- | --------- | --------- | ---- |
| NSE    | +0.5    | 69    | 74     | 85          | 82        | 82        | 97   |
| NSE    | +1.0    | 61    | 68     | 77          | 78        | 78        | 96   |
| NSE    | +2.0    | 42    | 48     | 56          | 68        | 68        | 96   |
| US     | +0.5    | 60    | 66     | 63          | 67        | 67        | 82   |
| US     | +1.0    | 44    | 46     | 52          | 55        | 55        | 81   |
| US     | +2.0    | 23    | 31     | 37          | 51        | 51        | 81   |

**Grid** sweeps in a fixed axis order. **Coarse grid** visits the ends of every
axis first, then keeps bisecting, in random order within each level.

![US convergence](../data/control/results/us_convergence.png)
![NSE convergence](../data/control/results/nse_convergence.png)

**Which differences hold up.** Paired over 30 hypotheses, bootstrap CI and
sign-flip test, Holm-corrected per market and metric; a claim needs adjusted
p < 0.05.

| Experiments to find         | +0.5 NSE / US | +1.0 NSE / US | +2.0 NSE / US |
| --------------------------- | ------------- | ------------- | ------------- |
| GP-BO faster than Grid      | yes / no      | yes / yes     | yes / yes     |
| GP-BO faster than Coarse grid | no / no     | no / no       | no / no       |
| Coarse grid differs from Random | no / no   | no / no       | no / no       |
| GP-BO faster than Random    | no / no       | no / no       | no / no       |
| Neural-BO slower than Random | no / no      | no / no       | yes / no      |
| Neural-BO slower than GP-BO | no / no       | yes / no      | yes / yes     |
| Robust-BO differs from Neural-BO | no / no  | no / no       | no / no       |

For out-of-sample Sharpe at 50 experiments, GP-BO beats Grid on NSE at all three
plant sizes and on US at none. On NSE at +2.0, Neural-BO is worse than both Random
and GP-BO. With nothing planted, no comparison is significant on either market.

**What this does and does not show.**

- Beating the fixed-order grid is a low bar: 100 experiments cover only the first
  few parameter values.
- Against the coarse grid, GP-BO's mean is lower in all six planted arms (by 3 to
  16 experiments), but no gap survives correction (smallest adjusted p = 0.13).
  That is "not established", not "no difference": several raw p-values are near
  0.01, and 30 hypotheses is a small sample.
- The test was weak. At 80% power after Holm correction it could only detect a
  GP-BO vs Random gap of 13 to 20 experiments, larger than any gap observed
  ([Phase 2](#phase-2-what-makes-search-work)). "Not established" above must not
  be read as "no difference".
- With about 6% of configs qualifying, 50 random draws would almost always include
  one. Random search finds it far less often than that because the pick is the best
  *in-sample* config. Noise in the estimate, more than coverage, limits discovery.
- The edge is persistent and linear by construction. This says nothing about edges
  that decay, and signals are computed from the unperturbed panel.
- NSE's 2023+ window had already been used. US 2023+ had not been read by any
  search experiment here, but the US panel is survivorship-biased.
- One planted config per hypothesis, one random draw of which config.

---

## Phase 2: what makes search work

[Plan](ANALYSIS_PLAN.md#phase-2-plan-2026-12-14), committed before these runs.
US **train window only** for search and the primary metric. No NSE 2023–2025 data
was opened or scored.

### Power of the Phase 1 test

Smallest true mean gap in experiments-to-find that 30 hypotheses × 5 seeds detect
with 80% power, using Phase 1's per-hypothesis differences and its strictest Holm
step (α = 0.05 / 21). All comparisons: [power.csv](../data/control/results/power.csv).

| GP-BO vs Random | +0.5 NSE / US | +1.0 NSE / US | +2.0 NSE / US |
| --- | --- | --- | --- |
| Observed gap | 4.6 / 5.4 | 6.3 / 1.4 | 6.1 / 8.3 |
| Detectable, Holm | 13 / 17 | 13 / 20 | 17 / 13 |
| Detectable, uncorrected | 9 / 12 | 9 / 14 | 12 / 10 |

### Structure sweep

The planted config is the Phase 1 one. In the `w` worlds the gain is added
directly to each config's Sharpe, `U * exp(-d² / 2w²)`, where `d` is distance in
config space with every axis scaled to [0, 1]. "Current" is the Phase 1 plant
through returns. Mean experiments to find (lower is better, censored at 100):

| World | Configs with ≥ half the gain | +1.0 GP-BO / Random / Coarse | +2.0 GP-BO / Random / Coarse |
| --- | --- | --- | --- |
| needle, w = 0 | 1 | 94 / 95 / 92 | 94 / 94 / 90 |
| small, 0.10 | 1 | **80** / 95 / 92 | **75** / 94 / 90 |
| medium, 0.25 | 22 | **57** / 95 / 92 | **37** / 94 / 90 |
| large, 0.50 | 116 | **36** / 52 / 61 | **17** / 40 / 42 |
| current | ~295 | 44 / 46 / 52 | 23 / 31 / 37 |

Bold: GP-BO faster than Random, Holm p < 0.05. By the plan's rule, GP-BO's
advantage **appears at w = 0.10** at both uplifts and holds at every larger width.

![Structure sweep](../data/control/results/us_sweep.png)

- At w = 0, 0.10 and 0.25 only the planted config counts as found. What changes is
  the slope around it, and the slope alone takes GP-BO from 94 to 57 (+1.0) and
  37 (+2.0).
- The needle result is "not established" (difference −0.4 and +0.6 experiments,
  95% intervals within ±5.4). Most runs hit the 100 cap there.
- The current plant is broad by the half-gain count, yet GP-BO's gap to Random is
  not established on it. Gain that comes through correlated returns is less regular
  than a smooth bump; that explanation was not tested.

### Other optimisers and noise-aware GP

Current plant, US train window, mean experiments to find:

| Strategy | +0.5 | +1.0 | +2.0 |
| --- | --- | --- | --- |
| Random | 66 | 46 | 31 |
| Coarse grid | 63 | 52 | 37 |
| GP-BO (UCB, β = 2) | 60 | 44 | 23 |
| SMAC (random forest) | 59 | 40 | 24 |
| TPE (optuna) | **53** | 41 | **19** |
| NEI-BO (noisy EI) | 55 | 37 | 20 |
| EI-BO (plain EI, ablation) | 54 | 38 | 20 |

Bold: claimed faster than Random in the 16-comparison primary family.

- **TPE** beats Random at +2.0 (Holm p = 0.002) and at +0.5 (p = 0.048, close to
  the line), not at +1.0. **SMAC** is not established at any uplift (smallest
  p = 0.056).
- **Noisy EI does not close the gap at +0.5.** NEI-BO is 11 experiments faster
  than Random on average, but Holm p = 0.17; against GP-BO, 5.7 faster, p = 0.29.
- **Noise handling is not shown to matter.** EI-BO does about as well as NEI-BO. Both
  are a few experiments ahead of GP-BO (descriptive, uncorrected), which points at
  the acquisition rule or GP setup more than at noise. Note the deterministic
  evaluations: there is no run-to-run noise to average, only rough neighbouring
  values.
- **Out of sample** (a second read of US 2023+, for comparing methods only): no
  difference is established. TPE's picks averaged 0.05 lower holdout Sharpe than
  Random's at +0.5 (Holm p = 0.35).
- **HEBO was planned and dropped** for cost (about 42 hours;
  [amendment](ANALYSIS_PLAN.md#phase-2-amendment-1-2026-12-14-hebo-dropped)).

![US baselines](../data/control/results/us_baselines.png)

### Limits

- The sweep plants a smooth Gaussian bump directly on the Sharpe surface. That
  shape suits a GP with a Matérn kernel, and real edges need not look like it.
- "Found" means the planted region is also the current in-sample best. In some
  hypotheses another config scores higher anyway (the best config qualifies in 18
  to 29 of 30, depending on world and uplift), which caps what any method can do.
- One market (survivorship-biased US), one planted config per hypothesis, train
  window.
- Phase 1's GP-BO is an upper-confidence-bound rule, not expected improvement, and
  none of the library baselines was tuned.

### References

The overfitting checks used here follow Bailey & López de Prado,
[Deflated Sharpe Ratio](https://papers.ssrn.com/abstract=2460551) (2014), and
Bailey et al., [Probability of Backtest Overfitting](https://papers.ssrn.com/abstract=2326253)
(2017). Harvey, Liu & Zhu, [… and the Cross-Section of Expected Returns](https://papers.ssrn.com/abstract=2513152)
(2016) argue for much stricter significance hurdles in this field.

- **Random search as a baseline:** Bergstra & Bengio,
  [Random Search for Hyper-Parameter Optimization](https://jmlr.csail.mit.edu/papers/v13/bergstra12a.html)
  (2012); Li et al., [Hyperband](https://jmlr.org/papers/v18/16-558.html) (2018).
- **Where BO wins:** Turner et al.,
  [the NeurIPS 2020 BBO Challenge](https://arxiv.org/abs/2104.10201) (2021);
  Cowen-Rivers et al., [HEBO](https://arxiv.org/abs/2012.03826).
- **Noise and needles:** Letham et al.,
  [Constrained BO with Noisy Experiments](https://arxiv.org/abs/1706.07094) (2019);
  Siemenn et al., [ZoMBI](https://arxiv.org/abs/2208.13771) (2022).
- **Strategy tuning:** Deng, [AutoQuant](https://arxiv.org/abs/2512.22476) (2025);
  Sheppert, [GT-Score](https://arxiv.org/abs/2602.00080) (2026).
- **Benchmarks not used here:** Eggensperger et al.,
  [HPOBench](https://arxiv.org/abs/2109.06716) (2021).

Fuller notes: [docs/literature-notes.md](literature-notes.md). Its premise
that the Phase 1 plant is a single-config needle turned out to be wrong.

---

## Earlier experiment (Phase 6, NSE, no positive control)

Populated from `data/bo/phase6_results.json`: 30 held-out hypotheses (5-fold
`GroupKFold` by `hypothesis_id`, so every test hypothesis is cold-start for its
fold's surrogate) × 5 seeds × budgets {20, 50}, replayed against `bench_v2.parquet`
— 150 runs per (strategy, budget) cell. `sharpe_oos` reads `sharpe_holdout`, the
locked 2023+ file, exactly once, per the rule below.

Exhaustively searching ~95 configs per hypothesis and keeping the best in-sample
Sharpe gave a mean in-sample Sharpe of 0.89 and a mean holdout Sharpe of −0.02.

| Strategy                             | Budget | OOS survival (mean holdout Sharpe) | Efficiency–honesty gap (IS − OOS) | Mean DSR | Mean PBO | Median regret vs. full grid |
| -------------------------------------- | ------ | ------------------------------------ | ----------------------------------- | -------- | -------- | ---------------------------- |
| **Full grid** (~95 configs)            | ~95    | **−0.020**                           | **0.909**                           | —        | —        | 0.000 (by definition)         |
| Random                                 | 20     | −0.058                               | 0.839                                | 0.321    | 0.188    | 0.033                         |
| Random                                 | 50     | −0.011                               | 0.853                                | 0.232    | 0.180    | 0.000                         |
| BO (GP, per-hypothesis)                | 20     | **−0.002**                           | 0.842                                | 0.190    | 0.270    | 0.000                         |
| BO (GP, per-hypothesis)                | 50     | −0.024                               | 0.905                                | 0.192    | 0.223    | 0.000                         |
| BO (neural, β=0.0 — pure exploit)      | 20     | −0.088                               | 0.616                                | 0.361    | 0.251    | 0.039                         |
| BO (neural, β=0.0 — pure exploit)      | 50     | −0.076                               | 0.872                                | 0.236    | 0.221    | 0.000                         |
| BO (neural, β=0.25)                    | 20     | −0.147                               | 0.621                                | 0.335    | 0.269    | 0.039                         |
| BO (neural, β=0.25)                    | 50     | −0.082                               | 0.875                                | 0.228    | 0.217    | 0.000                         |
| BO (neural, β=0.5)                     | 20     | −0.038                               | 0.646                                | 0.315    | 0.245    | 0.033                         |
| BO (neural, β=0.5)                     | 50     | −0.083                               | 0.912                                | 0.221    | 0.220    | 0.000                         |
| BO (neural, β=1.0)                     | 20     | −0.096                               | 0.758                                | 0.287    | 0.190    | 0.006                         |
| BO (neural, β=1.0)                     | 50     | −0.080                               | 0.901                                | 0.186    | 0.213    | 0.000                         |
| BO (neural, β=2.0)                     | 20     | −0.176                               | 0.784                                | 0.299    | 0.167    | 0.001                         |
| BO (neural, β=2.0)                     | 50     | −0.054                               | 0.871                                | 0.168    | 0.205    | 0.000                         |
| BO (neural, β=4.0)                     | 20     | −0.148                               | 0.775                                | 0.327    | 0.161    | 0.028                         |
| BO (neural, β=4.0)                     | 50     | −0.006                               | 0.860                                | 0.182    | 0.201    | 0.000                         |
| BO (neural, β=8.0 — pure explore)      | 20     | −0.163                               | 0.772                                | 0.322    | 0.174    | 0.067                         |
| BO (neural, β=8.0 — pure explore)      | 50     | −0.026                               | 0.855                                | 0.188    | 0.194    | 0.000                         |
| BO (robustness-aware, β=1, λ=0.0)      | 20     | −0.063                               | 0.744                                | 0.286    | 0.198    | 0.000                         |
| BO (robustness-aware, β=1, λ=0.0)      | 50     | −0.069                               | 0.886                                | 0.177    | 0.216    | 0.000                         |
| BO (robustness-aware, β=1, λ=0.25)     | 20     | −0.107                               | 0.774                                | 0.285    | 0.201    | 0.000                         |
| BO (robustness-aware, β=1, λ=0.25)     | 50     | −0.093                               | 0.907                                | 0.183    | 0.210    | 0.000                         |
| BO (robustness-aware, β=1, λ=0.5)      | 20     | **−0.058**                           | 0.763                                | 0.292    | 0.192    | 0.000                         |
| BO (robustness-aware, β=1, λ=0.5)      | 50     | −0.095                               | 0.931                                | 0.183    | 0.209    | 0.000                         |
| BO (robustness-aware, β=1, λ=1.0)      | 20     | −0.090                               | 0.747                                | 0.267    | **0.183**| 0.000                         |
| BO (robustness-aware, β=1, λ=1.0)      | 50     | −0.096                               | **0.946**                            | 0.186    | 0.200    | 0.000                         |

**None of the differences between strategies in this table is established.**
Seeds are averaged within a hypothesis (n=30, not 150), and four comparisons at
each budget were tested with a paired bootstrap and sign-flip test
([data/bo/phase6_significance.csv](../data/bo/phase6_significance.csv)): GP vs
random, neural (β=0.5) vs random, neural vs GP, and λ=1.0 vs λ=0. After Holm
correction none is significant (smallest adjusted p = 0.27). The earlier reading
of this table, that the GP is the strongest baseline and that the robustness
penalty hurts, is withdrawn. It also could not separate "search overfits" from
"these hypotheses have no edge", which is what the positive control is for.

This table used about 95 configs per hypothesis and computed PBO from six of the
seven NSE folds (2022 was not saved).

**The NSE holdout is used up.** 2023-01-01 to 2025-12-31 was meant to be read
once, in Phase 6. It was, and the table above has been looked at and acted on
since. Any later NSE number on that window is a re-use, not an out-of-sample
test, and is labelled so here. A new NSE claim needs data from 2026 onward.
