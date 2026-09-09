# AlphaScout

**Sequential alpha research engine — does search efficiency buy you overfitting?**

Grid search over alpha configurations is expensive and dumb. Bayesian optimisation
finds a good configuration in a fraction of the experiments. This project asks
whether the configuration BO finds is _more overfit_ — and measures the tradeoff
instead of assuming it.

## Agent Tool Interactions (Phase 7 Demo)

Below are two sample transcripts demonstrating the agent interacting with the MCP server to search and evaluate configurations interactively.

### Demo 1: Proposing the Next Experiment
```text
User: I've been exploring short-horizon reversal (rev_price_delta) — what should I test next?

Agent: Let me check the history and propose the next experiment using the neural surrogate.
[Tool Call: propose_next_experiment(hypothesis_id='rev_price_delta', budget=10, lambda_robust=0.5)]
[Tool Result: Selected config {"w": 5} with UCB 1.35 and robust penalty 0.12]

Agent: The surrogate suggests a 5-day reversal config. Let's backtest it.
[Tool Call: run_backtest(hypothesis_id='rev_price_delta', config={"w": 5, "decay": 4, ...})]
[Tool Result: {"sharpe": 1.25, "ic": 0.02, "ci_95": [0.95, 1.55]}]

Agent: The backtest is complete. The configuration achieved a Sharpe of 1.25 (95% CI: 0.95 - 1.55).
```

### Demo 2: Robustness Check
```text
User: Is this Sharpe 1.25 real, or did I tune my way into it?

Agent: Let's check the robustness report for this hypothesis to see if it's overfit.
[Tool Call: robustness_report(hypothesis_id='rev_price_delta')]
[Tool Result: {"dsr": 0.85, "pbo": 0.35, "verdict": "spike"}]

Agent: The report indicates a Probability of Backtest Overfitting (PBO) of 35% and Deflated Sharpe Ratio (DSR) of 0.85. The verdict is a "spike". Let's stress test it across market regimes.
[Tool Call: stress_by_state(hypothesis_id='rev_price_delta', config={"w": 5, "decay": 4, ...})]
[Tool Result: {"by_vol_tercile": [{"tercile": "low", "sharpe": 1.8}, {"tercile": "high", "sharpe": -0.5}]}]

Agent: The stress test shows the Sharpe drops to -0.5 in high volatility environments, confirming this is likely an overfit spike rather than a robust signal.
```

---

## Results

Populated from `data/bo/phase6_results.json`: 30 held-out hypotheses (5-fold
`GroupKFold` by `hypothesis_id`, so every test hypothesis is cold-start for its
fold's surrogate) × 5 seeds × budgets {20, 50}, replayed against `bench_v2.parquet`
— 150 runs per (strategy, budget) cell. `sharpe_oos` reads `sharpe_holdout`, the
locked 2023+ file, exactly once, per the rule below.

**Headline finding — the selection bias is the whole story.** Exhaustively
grid-searching every configuration (~95 per hypothesis on average) and keeping
the best in-sample Sharpe gives a mean **in-sample Sharpe of 0.89** and a mean
**holdout Sharpe of −0.02**. Picking the best of ~95 noisy draws finds noise,
not edge — and every search strategy below inherits roughly the same gap,
regardless of how it does the picking.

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

**Reading it honestly, not just the flattering parts:**

- **At budget 50 (~53% of the average grid), median regret is ~0.000 for every
  strategy.** There's little headroom left to lose by then, so budget=20 is
  where strategies actually separate — and that's the column worth reading.
- **The per-hypothesis GP is the strongest baseline at budget 20**, not the
  neural surrogate: `−0.002` OOS survival vs. `−0.038` to `−0.176` for the
  plain `NeuralBO` variants. The transfer advantage the surrogate is supposed
  to buy (§3b of the spec) is not showing up in this run. Reporting this
  rather than hiding it is the point of the project.
- **The robustness-aware acquisition — the actual λ-penalty from
  BUILD_AlphaScout.md Phase 5, not a proxy — does not clearly help, and at
  larger budgets it looks slightly worse.** At budget 20 the effect vs. λ=0
  is small and non-monotonic (λ=0.5 is marginally best at −0.058, λ=0.25 is
  worse at −0.107) — consistent with noise at n=150 runs per cell. At
  **budget 50 the pattern is unambiguous and unhelpful**: OOS survival gets
  monotonically worse (−0.069 → −0.096) and the efficiency–honesty gap gets
  monotonically *worse* (0.886 → 0.946) as λ increases from 0 to 1. Penalizing
  isolated spikes did not buy back the survival the spec's hypothesis
  predicted, at least at this acquisition budget and grid granularity. This
  is a real, reportable negative result, not a bug to be explained away — see
  "Known gaps" for what's left unexplored (a finer grid, higher λ, or more
  seeds might change this).
- **Higher exploration (β) generally makes OOS survival worse, not better**,
  across both the plain and robustness-aware acquisitions — spending more of
  a small budget on uncertainty rather than exploitation doesn't buy back
  enough regret reduction to compensate at these budget sizes.
- **DSR falls and PBO stays roughly flat (~0.16–0.27) as budget grows.**
  Neither collapses to zero for any strategy — none of these searches
  reliably picks a config that survives out-of-sample.
- **"Experiments to target" isn't in this table** because the per-step
  convergence trace isn't currently logged, only the result at the fixed
  budgets {20, 50}; median regret at fixed budget is reported instead as the
  efficiency proxy.

**The locked holdout rule:** 2023-01-01 onward is read exactly once, in Phase 6.
`sharpe_holdout` is written to a separate file that must be consciously loaded.
Every number above the holdout column comes from 2012–2022 only.

---

## Markets

**NSE (India) is primary. US is secondary.**

The reason is survivorship. NSE publishes a _bhavcopy_ — the exchange's own
end-of-day record of everything that actually traded — for every trading day
since well before 2011. Ingesting one file per trading day yields a panel that
contains delisted names as they existed, survivorship-free by construction rather
than by correction. The US vendor feed carries effectively no delisted names at
all, so no absolute claim can rest on it; it is kept as a transfer check.

|                         | NSE (primary)                                              | US (secondary)                  |
| ----------------------- | ---------------------------------------------------------- | ------------------------------- |
| Source                  | NSE bhavcopy archive, one file per trading day             | London Strategic Edge vault API |
| Window                  | 2011-01-03 → 2025-12-31 (2011 is warm-up; folds from 2012) | 2011 → 2025 (folds from 2013)   |
| Panel                   | **3,700 trading days × 3,162 securities**                  | 3,918 × 2,524                   |
| Cross-section           | 1,420 live names (2011) → 2,136 (2025)                     | 1,140 → 2,442                   |
| Universe                | top-500 and top-1000 by trailing 20d turnover, monthly     | top-1000 only                   |
| Delisted names retained | **693 (21.9%), spread across all 15 years**                | ~0                              |
| Fundamentals            | none (price/volume only, by choice — see below)            | yes, backloaded                 |

---

## Phase 0 for NSE: the three things that had to be true

### 1. Symbol continuity — a company must be ONE column

Tickers move. Adani Ports traded as `MUNDRAPORT` until 2012-01-17. Andhra Paper
ran `APPAPER → IPAPPM → ANDPAPER → ANDHRAPAP` between 2014 and 2020. Keyed on the
raw ticker, each of those reads as a **delisting plus an IPO** — which corrupts
delisting statistics, universe membership, and every return series that spans the
change. Until this is fixed, "survivorship-free by construction" is not a claim
you have earned.

Two independent sources, unioned, each checking the other:

| Source                 | What it is                                                                                                        | Edges         |
| ---------------------- | ----------------------------------------------------------------------------------------------------------------- | ------------- |
| `symbolchange.csv`     | NSE's own rename master                                                                                           | 456 in-window |
| **prev_close handoff** | on a renamed ticker's first day, NSE prints the OLD ticker's last close as its `PrvsClsgPric`, exact to the paisa | 411           |

The master is **incomplete**: it records `WABCO-TVS → WABCOINDIA` in 2011 but not
`WABCOINDIA → ZFCVINDIA` in 2022, and has nothing for `PHILIPCARB → PCBL` or
`BURGERKING → RBA`. Maintenance appears to thin out after 2021.

The handoff rule fills that in, and its credibility is measured rather than
asserted: it independently recovers **395 of the master's 456 edges (87%)**,
**contradicts the master on zero**, and finds **16 renames the master never
recorded**. Two independent sources with no disagreements is what makes the 87%
a measurement instead of a hope. `continuity.audit()` re-runs it on every build.

Resolution is **date-aware**, because a freed ticker gets reassigned: a row is
only pushed through renames effective _after_ its own date. A date-blind
union-find would weld two unrelated companies into one column.

Result: **3,630 tickers collapse to 3,162 securities**; 403 traded under more
than one ticker. ISIN is carried as an attribute, not the key — 89 tickers carry
more than one ISIN because a face-value change reissues it, so ISIN is not a
stable identity either. Neither field alone is one; the chain is.

### 2. Corporate actions — the bhavcopy does not adjust, and does not say so

`PrvsClsgPric` looks like an adjusted previous close. It is not. RELIANCE closes
1645.40 on 2017-09-06 and 818.10 on 2017-09-07, its 1:1 bonus ex-date, and the
file's `prev_close` on that row is **1645.40**. A return built from it prints
**−50.3%** for a day on which a holder lost nothing. This is the single largest
error the feed can inject and it is completely silent.

So the adjustment is sourced from NSE's corporate-actions record (31,864 filings,
2011–2025 → 528 bonuses, 491 splits, 300 rights, 18,480 dividends) and — because
a free-text `subject` field is a weak thing to rest a panel on — **every ratio is
verified against the price jump the market actually printed** before it is
allowed to move a price. **852 of 859** in-panel events verify; the other 7 are
dropped, not forced. A wrong ratio is worse than a missing one: it puts a
permanent level break in the adjusted series.

Three things had to be right for that 99.2% verification rate, and each was
initially wrong:

- **Legs compound.** ONGC went ex _"Bonus 1:1 **And** Face Value Split From
  Rs.10 To Rs.5"_ on one date — a true ratio of 0.5 × 0.5 = 0.25 against an
  observed 0.236. Checked leg by leg, 0.5 fails against 0.236 _twice_ and both
  are discarded, leaving one of the market's largest names with a raw −76% print.
  The product is what gets verified.
- **`subject` spelling varies.** JSWSTEEL's 2017 split is filed as
  `"Fv Splt Frm Rs 10 To Re 1"`, not `"Face Value Split From..."`. Each
  unmatched spelling is a large-cap price break left in the panel.
- **The CA record is a current-view database.** It reports Adani Ports' 2011
  bonus under `ADANIPORTS`; there is not one filing in the whole record under
  `MUNDRAPORT`. Actions must therefore be joined by ticker identity, _not_ by
  the date-aware era used for the candles — the era filter dropped 4,700 of
  31,900 filings, concentrated precisely on the renamed names that continuity
  exists to protect.

The evidence, from `scripts/data_quality_nse.py`:

| implied price ratio   | n   | RAW ex-date return | ADJUSTED ex-date return |
| --------------------- | --- | ------------------ | ----------------------- |
| ≤ 0.15                | 111 | −89.8%             | +2.5%                   |
| 0.15–0.30             | 213 | −79.8%             | +1.7%                   |
| 0.30–0.45             | 45  | −65.0%             | +2.5%                   |
| 0.45–0.55 (1:1 bonus) | 358 | −49.9%             | +1.3%                   |
| 0.55–0.80             | 128 | −30.0%             | +2.4%                   |

`corr(price ratio, ex-date return)`: **+0.93 raw → −0.04 adjusted**. Raw, the
"return" _is_ the ratio. Adjusted, an ex-date carries no information about the
ratio at all — which is what an ordinary day looks like.

Returns are **total return**: dividends are added on the ex-date in adjusted
units (17,943 applied). Rights issues, demergers and schemes are **not** adjusted
— a rights ratio needs the issue price and a scheme needs the resulting entity,
neither of which free text supplies reliably. The residual is measured rather
than assumed away: **238 one-day drops past 60% with no verified action behind
them (0.004% of observations)**, written to `unexplained_jumps.parquet`. See
"What the 238 residual jumps are" below — roughly half of them are not errors at
all.

### 3. Point-in-time universe — and two bugs found building it

Membership for a month is decided on the **last trading day before** it starts and
held fixed. Two defects were found and fixed here, both of which sit _underneath_
every hypothesis rather than inside one:

**ETFs are listed in the same `EQ` series as shares.** `LIQUIDBEES` is a
liquid-fund unit whose price barely moves by construction, it clears any turnover
filter, and it ranks into the top 500 — a free zero-volatility name that every
volatility hypothesis would actively seek out. Classification is definitional,
not heuristic: the ISIN prefix (`INE` share / `INF` fund unit / `IN9` partly
paid). Matching on ticker text would not do — `GOLDIAM` is a jeweller, not a gold
fund. 347 instruments excluded from ranking (they remain in the panel).

**`pandas.Series.nlargest` pads a short result.** When fewer than _n_ names clear
the eligibility filter, `nlargest(n)` returns the eligible ones plus enough
leftover `NaN` entries, _in column order_, to reach _n_. Every warm-up month was
therefore admitting the alphabetically-first 500 names — unpriced names, ETFs,
anything — and selection had nothing to do with liquidity. Fixed with an explicit
`dropna()`, and pinned by a regression test that also asserts the pandas
behaviour still exists.

|                                       | top500              | top1000             |
| ------------------------------------- | ------------------- | ------------------- |
| price density                         | 99.7%               | 99.3%               |
| daily return std (in-universe, train) | 0.0278 (44.1% ann.) | 0.0298 (47.3% ann.) |
| median daily turnover                 | ₹13.1 crore         | ₹2.7 crore          |
| churn per rebalance                   | 63 names            | 62 names            |

### Survivorship, stated plainly

**693 of 3,162 securities (21.9%) stop trading before the end of the window, and
every one of them is retained with its real history.** Of the 1,556 securities
trading in 2011, **35% no longer trade at the end**. Delistings spread across
every single year (22–76 per year) — a cluster in one or two months would mean a
feed gap and no delisted coverage, which is exactly what the US panel shows.

---

## Hypothesis families: Value dropped, Range/Gap added

The six families are `momentum`, `reversal`, `volatility`, `liquidity`, `volume`,
`range_gap`. **Value was dropped.**

Fundamentals on both feeds are backloaded — thin or absent 2011–2017, partial
2018–2022, good only from 2023. And 2023+ is the locked holdout. A value family
would therefore be trained on the period where it barely has inputs and tested on
the one period where it does; that coverage mismatch would confound the very
OOS-survival comparison the project exists to measure.

The contribution here is the _measurement_, not the breadth of the feature store.
Six economically distinct families over 15 years of clean point-in-time
price/volume is a stronger experiment than six families where one rests on
guessed filing dates and a different coverage window. Range and gap behaviour
(overnight gap, close-location-in-range, high–low range, range volatility,
gap-fill reversal) is fully supported by the bhavcopy's OHLC.

---

## What the 238 residual jumps are

A one-day fall past 60% with no verified corporate action behind it is _not_
automatically a data error, and treating it as one would be its own mistake. GTL
Ltd fell 60%+ on 2011-06-20 on promoter margin calls, with volume 942x its
10-day median; 63 Moons (then Financial Technologies) fell 64% on 2013-08-01 when
the NSEL scam broke. Those are the largest true returns in the panel and
adjusting them away would be fabricating data.

So the 238 separate into three groups:

|                                | n                  | What it is                                                                                                                                                                                             |
| ------------------------------ | ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Identified event, unadjustable | 13                 | rights issues, demergers, schemes of arrangement — 2 of them large (ADANIENT 2015, ARVIND 2018). A rights ratio needs the issue price; a scheme needs the resulting entity. Neither is in the record.  |
| No filing, **split signature** | ~46 of 88 testable | share volume scales by 1/ratio while rupee turnover stays flat — the mechanical fingerprint of a split. These are genuine **missing corporate actions** (LTFOODS 2017, AEGISLOG 2015, ZYDUSLIFE 2015). |
| No filing, **crash signature** | ~42 of 88 testable | volume and turnover both explode, or both collapse — no share-count rescaling. These are **real returns** and are correctly left alone (GTL, 63MOONS, VAKRANGEE).                                      |

The discriminator is the share-count signature, because that is what physically
distinguishes the two: a split multiplies shares and leaves rupee turnover
roughly unchanged, while a crash does neither.

**What it costs where it matters.** Of the 238, only **18 land on a day the name
was in top500** and 11 of those survive into the returns matrix — **0.0006% of
in-universe return observations**. Worst case, a single such event moves an
equal-weight top500 book by 0.20% for one day. That is small enough to be a
documented residual rather than a blocker, and it is written to
`unexplained_jumps.parquet` so any result can be re-checked against it.

The honest limit: I have not hand-verified all 238, and the split/crash
discriminator is a signature test, not proof. The ~46 with a split signature are
a known, bounded source of spurious large negative returns.

---

## Known gaps

| Gap                                                      | Status                                                                                                                                                                                                                                                                     |
| -------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **No sector classification**                             | The bhavcopy and `EQUITY_L` both carry none. Any sector column would have to come from a current index-membership file, which is both a survivorship and a lookahead hazard. Not faked. Sector-neutralisation operators are blocked until a point-in-time source is found. |
| Rights / demergers / schemes unadjusted                  | 13 identified events; see the residual section above                                                                                                                                                                                                                       |
| ~46 likely-missing splits with no filing in NSE's record | Bounded and listed; 0.0006% of in-universe observations                                                                                                                                                                                                                    |
| 36 securities carry no ISIN                              | Excluded from ranking (a mix of delisted ETFs and real microcaps); the asymmetry favours exclusion. They stay in the panel.                                                                                                                                                |
| Returns exclude the 61 renames the handoff misses        | Where the old ticker's last close was not carried forward, the master alone must cover it                                                                                                                                                                                  |
| US panel is survivorship-biased                          | Documented, unresolved; it is a transfer check, not a source of absolute claims                                                                                                                                                                                            |

---

## Reproduce

```bash
uv venv --python 3.12 .venv && uv pip install -e ".[dev]"

# --- NSE (primary) --------------------------------------------------------
python -m alphascout.data.download_nse    # ~3,700 bhavcopies; paced, resumable
python -m alphascout.data.corpactions      # NSE corporate actions, 2011-2025
python -m alphascout.data.continuity       # rename graph -> security_id
python -m alphascout.data.panel_nse        # raw -> (date x security) matrices
python -m alphascout.data.universe         # point-in-time top500 / top1000
python scripts/data_quality_nse.py         # read this before trusting any of it

# --- US (secondary) -------------------------------------------------------
export LSE_KEY=lse_live_...
python -m alphascout.data.download
python -m alphascout.data.panel
python -m alphascout.data.universe --market us
python scripts/data_quality.py

pytest                                     # Phase 0 acceptance tests, both markets
```

`corpactions` must run before `continuity`: its filing record is the only source
that carries an ISIN for names that later delisted, and it lifts ISIN coverage
from 79% to 99%.

## Status

- [x] **Phase 0** — data foundation (NSE primary, US secondary)
- [x] Phase 1 — grammar and 30 hypotheses across the six families
- [x] Phase 2 — backtester (+ the lookahead canary test)
- [x] Phase 3 — `bench.parquet`
- [x] Phase 4 — surrogate and cold-start curve
- [x] Phase 5 — sequential search
- [x] Phase 6 — DSR / PBO
- [x] Phase 7 — MCP server
- [ ] Phase 8 — serving and observability

## Testing the MCP Server (Phase 7)

To run the MCP server interactively, you can use the MCP CLI provided by the `mcp` Python package:

```bash
# Make sure you are in the virtual environment
source .venv/bin/activate

# Use the MCP CLI to interactively call tools on the server
mcp run alphascout/serving/mcp_server.py
```

The server exposes the following tools to the agent:
- `get_research_history`: Retrieves past experiments for a hypothesis.
- `propose_next_experiment`: Uses NeuralBO to suggest a robust config.
- `run_backtest`: Fast lookups against the precomputed benchmark with CI bounds.
- `robustness_report`: Computes DSR and PBO.
- `stress_by_state`: Tests the config across high, mid, and low volatility regimes.
