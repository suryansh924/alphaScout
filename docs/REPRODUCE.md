# Reproduce and run

Rebuild the data and results from scratch, or run the MCP server.

[← Back to the overview](../README.md)

## MCP session

[docs/mcp_session.md](mcp_session.md) is a real session over stdio, recorded
verbatim by `scripts/record_mcp_session.py`: six rounds of propose and backtest,
then a robustness report and a stress test. The client is a script, not a
language model.

---

## Reproduce

```bash
uv venv --python 3.12 .venv && uv pip install -e ".[dev,surrogate,serve,bench]"   # pytest needs torch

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

# --- Phase 2 (US train window; after the US positive control) --------------
uv pip install -e ".[dev,surrogate,serve,bench]"
python -m alphascout.control.power
python -m alphascout.control.phase2 sweep                                   # ~45 min
python -m alphascout.control.phase2 baselines --strategies TPE SMAC NEI-BO EI-BO  # ~2 h
python -m alphascout.control.phase2_analyze
python scripts/build_dashboard.py
python scripts/plot_readme.py
```

`corpactions` must run before `continuity`: its filing record is the only source
that carries an ISIN for names that later delisted, and it lifts ISIN coverage
from 79% to 99%.

## Build status

The build stages below are separate from the research phases above (Phase 2 there
is the follow-up study; stage 2 here is the backtester).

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
mounted; see the [Dockerfile](../Dockerfile). The server uses the original ~95-config
NSE bench, not the positive-control space.

The server exposes the following tools to the agent:
- `get_research_history`: Retrieves past experiments for a hypothesis.
- `propose_next_experiment`: Uses NeuralBO to suggest a robust config.
- `run_backtest`: Fast lookups against the precomputed benchmark with CI bounds.
- `robustness_report`: Computes DSR and PBO.
- `stress_by_state`: Tests the config across high, mid, and low volatility regimes.
