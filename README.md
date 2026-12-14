# AlphaScout

**Sequential alpha research engine — does search efficiency buy you overfitting?**

Grid search over alpha configurations is expensive. Bayesian optimisation is meant
to find a good configuration in fewer experiments. This project tests that against
a known answer: plant an edge of known size, then see which search strategy finds
it and whether it survives out of sample.

**Result.** **GP-based BO does not reliably beat random search**, or a
shuffled coarse-to-fine grid. It finds a planted +1.0 or +2.0 Sharpe edge in fewer
experiments than a fixed-order grid sweep on both markets, which is a weak
baseline. The neural surrogate is slower than the plain GP at +2.0. No difference
between strategies in out-of-sample Sharpe holds on both markets.

---

## Positive control

[Analysis plan](docs/ANALYSIS_PLAN.md) (written before the results; the coarse
grid was added afterwards, as amendment 1) ·
[dashboard](docs/dashboard.html) (open the file in a browser) ·
[data/control/results/](data/control/results/)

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

![US convergence](data/control/results/us_convergence.png)
![NSE convergence](data/control/results/nse_convergence.png)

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
- With about 6% of configs qualifying, 50 random draws would almost always include
  one. Random search finds it far less often than that because the pick is the best
  *in-sample* config. Noise in the estimate, more than coverage, limits discovery.
- The edge is persistent and linear by construction. This says nothing about edges
  that decay, and signals are computed from the unperturbed panel.
- NSE's 2023+ window had already been used. US 2023+ had not been read by any
  search experiment here, but the US panel is survivorship-biased.
- One planted config per hypothesis, one random draw of which config.

---

## MCP session

[docs/mcp_session.md](docs/mcp_session.md) is a real session over stdio, recorded
verbatim by `scripts/record_mcp_session.py`: six rounds of propose and backtest,
then a robustness report and a stress test. The client is a script, not a
language model.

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
([data/bo/phase6_significance.csv](data/bo/phase6_significance.csv)): GP vs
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

pytest

# --- Positive control (after both panels are built) ------------------------
uv pip install -e ".[dev,surrogate,serve]"
export OMP_NUM_THREADS=1
for m in nse us; do
  python -m alphascout.control.oracle  --market $m   # ~20 min each, 8 cores
  python -m alphascout.control.search  --market $m   # hours; resumes if interrupted
  python -m alphascout.control.analyze --market $m
done
python -m alphascout.control.stats                   # re-test the Phase 6 table
python scripts/build_dashboard.py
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
- [x] Phase 8 — Docker image and results dashboard

## Running the MCP server

```bash
docker build -t alphascout-mcp .      # needs data/bench/bench_v2.parquet
docker run -i --rm alphascout-mcp     # stdio

# or without Docker
python alphascout/serving/mcp_server.py
```

`recompute` mode and `stress_by_state` also need `data/panel` and `data/universe`
mounted; see the [Dockerfile](Dockerfile). The server uses the original ~95-config
NSE bench, not the positive-control space.

The server exposes the following tools to the agent:
- `get_research_history`: Retrieves past experiments for a hypothesis.
- `propose_next_experiment`: Uses NeuralBO to suggest a robust config.
- `run_backtest`: Fast lookups against the precomputed benchmark with CI bounds.
- `robustness_report`: Computes DSR and PBO.
- `stress_by_state`: Tests the config across high, mid, and low volatility regimes.
