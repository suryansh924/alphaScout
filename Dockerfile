# AlphaScout MCP server (stdio).
#   docker build -t alphascout-mcp .
#   docker run -i --rm alphascout-mcp
# `recompute` mode and `stress_by_state` also need the price panel:
#   docker run -i --rm -v "$PWD/data/panel:/app/data/panel:ro" \
#              -v "$PWD/data/universe:/app/data/universe:ro" alphascout-mcp
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY alphascout ./alphascout
RUN pip install --no-cache-dir -e ".[serve,surrogate]"

COPY data/surrogate ./data/surrogate
COPY data/bench/bench_v2.parquet ./data/bench/

ENV ALPHASCOUT_HISTORY=/tmp/agent_history.json
RUN useradd --system scout && mkdir -p data/raw && chown -R scout /app/data
USER scout
CMD ["python", "alphascout/serving/mcp_server.py"]
