# AlphaScout: where the result sits, what to run next, what to cite
_Notes compiled 14 Dec 2026. Reading only, no code was run._

## 1. Is "GP-BO ≈ random search" expected? Yes, and you can cite it

**The short answer:** BO only beats random search when the objective has structure that a surrogate can learn, meaning nearby configs score alike. Your planted-edge design puts the edge into **one** config per hypothesis. If neighbouring configs get none of that edge, the target is a needle in a haystack, and no surrogate can do better than random in expectation. BO beating only the fixed-order grid is what you would predict. The fixed-order grid is the one baseline that is *worse* than random, because its fixed order can put the needle late.

Supporting literature:
- **Bergstra & Bengio (2012), JMLR.** Random search matches or beats grid search because few dimensions matter (low effective dimensionality). Your "coarse grid ≈ random" result fits this.
- **Li et al. (2018), Hyperband, JMLR.** On real HPO benchmarks, BO methods gave modest gains over random search, and random search with twice the budget often matched them.
- **Turner et al. (2021), NeurIPS 2020 BBO Challenge.** This is the honest counterpoint: BO *did* beat random search on ML hyperparameter tuning. Those objectives are fairly smooth, and the margin came from strong, tuned BO (HEBO, ensembles), not from vanilla GP-EI. Cite it to show you know where BO wins.
- **Cowen-Rivers et al., HEBO (JAIR).** The challenge winner. Its gains came from handling heteroscedastic, non-stationary noise. Backtest Sharpe noise looks like that.
- **Siemenn et al. (2022), ZoMBI.** Needle-in-a-haystack objectives are a known failure case for standard BO and need special treatment.
- **Recent finance work:** AutoQuant (Deng, arXiv 2512.22476) tunes strategies with Optuna TPE and still finds substantial PBO-measured overfitting. GT-Score (Sheppert, arXiv 2602.00080, 2026) uses plain random search and reports that TPE gave the same conclusions. Practitioners are not finding big wins from BO-type search either.
- **Overfitting framing:** Bailey & López de Prado DSR (2014), Bailey/Borwein/López de Prado/Zhu PBO (J. Comp. Finance 2017), Harvey-Liu-Zhu (RFS 2016, t > 3.0 hurdle). Your Holm + DSR + PBO stack already matches this standard.

**How to frame it:** a careful null. "Under realistic noise and a needle-like edge, sample-efficient search gives no reliable advantage over random search. That is what theory predicts, and the evaluation stack is strong enough to show it instead of overclaiming."

## 2. Ranked improvements: stronger and more credible, not "until BO wins"

| # | What | Why | Rough cost |
|---|------|-----|-----------|
| 1 | **Structure sweep (synthetic).** Plant the edge as a bump that spills into neighbouring configs with width ℓ ∈ {0 (needle), small, medium, large}. Rerun BO vs random. | Turns the null into a *characterisation*: "BO's advantage appears once the edge spans ≥ k neighbours." This is the most publishable figure, and it never touches real holdout data. | About 3–4× one current run. The harness already exists. |
| 2 | **Add TPE (Optuna), SMAC (random-forest surrogate) and HEBO as baselines.** | Reviewers will ask "why only GP?" TPE and SMAC handle categorical and conditional spaces better than a GP. HEBO is the noise-robust state of the art. Without them, "BO ≈ random" really means "GP-EI ≈ random". | Low. Library calls through the same ask/tell loop, 1–2 days. |
| 3 | **Noise-aware acquisition (noisy EI / qNEI in BoTorch, Letham et al. 2019).** | Plain EI on noisy Sharpe chases lucky draws. At +0.5 the noise likely swamps the edge. Noisy EI is the principled fix and directly tests "is noise the reason?" | Medium. A swap in BoTorch, plus GP noise hyperparameter checks. |
| 4 | **Power analysis and anytime curves.** Report the minimum detectable gap at 30 × 5 runs, full experiments-to-find curves, and a "random at 2× budget" line (as in Li et al.). | Shows whether the null means "no difference" or "underpowered". Cheap credibility win. | Low. Analysis only, no new runs. |
| 5 | **Multi-fidelity on sub-periods (Hyperband / BOHB, fidelity = years of history or universe subsample).** | The one family that could cut cost in the real setting. Caveat: at small edges, short-window Sharpe correlates weakly with full-window Sharpe, so the low fidelities may mislead. That caveat is itself worth measuring. | Medium-high. Needs a fidelity axis in the backtester. |

Leave out: more tuning of GP kernels or the neural surrogate against the same results. That is method-snooping.

## 3. Data-snooping guardrail

- The **NSE 2023–25 holdout is used up.** Any variant from the list above that you score on it becomes another selected trial and inflates the effective N in your DSR. Don't report new real-data numbers from it.
- **Synthetic experiments (#1–#4) are clean**, because the planted edge is known and the data can be regenerated.
- New **real-data claims** need one of these: (a) **2026 NSE data** as a fresh holdout; (b) the **US panel**, labelled survivorship-biased and used only for *relative* method comparisons, not absolute Sharpe; or (c) a **pre-registration** (a dated commit or OSF entry listing methods, metrics, tests and holdout) made *before* the 2026 data is touched.

## 4. References for the README

1. Bergstra, J. & Bengio, Y. (2012). Random Search for Hyper-Parameter Optimization. *JMLR* 13. https://jmlr.csail.mit.edu/papers/v13/bergstra12a.html
2. Li, L., Jamieson, K., et al. (2018). Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization. *JMLR* 18. https://jmlr.org/papers/v18/16-558.html
3. Turner, R., et al. (2021). Bayesian Optimization is Superior to Random Search for ML Hyperparameter Tuning: Analysis of the BBO Challenge 2020. *PMLR* 133. https://arxiv.org/abs/2104.10201
4. Cowen-Rivers, A., et al. HEBO: Pushing the Limits of Sample-Efficient Hyperparameter Optimisation. *JAIR*. https://arxiv.org/abs/2012.03826
5. Eggensperger, K., et al. (2021). HPOBench: Reproducible Multi-Fidelity Benchmark Problems for HPO. *NeurIPS D&B*. https://arxiv.org/abs/2109.06716
6. Letham, B., Karrer, B., Ottoni, G., Bakshy, E. (2019). Constrained Bayesian Optimization with Noisy Experiments. *Bayesian Analysis*. https://arxiv.org/abs/1706.07094
7. Siemenn, A., et al. (2022). ZoMBI: Fast BO of Needle-in-a-Haystack Problems. https://arxiv.org/abs/2208.13771
8. Bailey, D. & López de Prado, M. (2014). The Deflated Sharpe Ratio. *J. Portfolio Management*. https://papers.ssrn.com/abstract=2460551
9. Bailey, D., Borwein, J., López de Prado, M., Zhu, Q. (2017). The Probability of Backtest Overfitting. *J. Computational Finance*. https://papers.ssrn.com/abstract=2326253
10. Harvey, C., Liu, Y., Zhu, H. (2016). …and the Cross-Section of Expected Returns. *RFS* 29(1). https://papers.ssrn.com/abstract=2513152
11. Deng, K. (2025). AutoQuant: Execution-Constrained Auto-Tuning in Crypto Perpetuals (TPE + PBO). arXiv:2512.22476
12. Sheppert, A. P. (2026). The GT-Score: A Robust Objective Function for Reducing Overfitting in Trading Strategies. arXiv:2602.00080

Optional: YAHPO Gym (Pfisterer et al., AutoML Conf 2022) as a second HPO benchmark suite.
