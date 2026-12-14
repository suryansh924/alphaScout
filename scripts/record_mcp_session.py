"""Record a real MCP session over stdio and write it out verbatim.

Every request and response in docs/mcp_session.md came off the wire; nothing is
elided or paraphrased. The client is this script, not a language model: each next
call is built from the previous response by the code below.

    python scripts/record_mcp_session.py
"""
import asyncio
import json
import os
import sys
import tempfile
from datetime import date
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "mcp_session.md"
HYPOTHESIS = "rev_price_delta"
ROUNDS = 6


async def main() -> None:
    log: list[tuple[str, dict, str]] = []
    with tempfile.TemporaryDirectory() as tmp:
        server = StdioServerParameters(
            command=sys.executable,
            args=["alphascout/serving/mcp_server.py"],
            cwd=str(ROOT),
            env={**os.environ, "ALPHASCOUT_HISTORY": f"{tmp}/history.json",
                 "PYTHONPATH": str(ROOT)},
        )
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                async def call(name: str, **arguments) -> dict:
                    result = await session.call_tool(name, arguments=arguments)
                    text = "".join(c.text for c in result.content if c.type == "text")
                    log.append((name, arguments, text))
                    return json.loads(text)

                await call("get_research_history", hypothesis_id=HYPOTHESIS)
                best = None
                for _ in range(ROUNDS):
                    proposal = await call("propose_next_experiment", hypothesis_id=HYPOTHESIS,
                                          budget=ROUNDS, lambda_robust=0.5)
                    cfg = json.dumps(proposal["full_config"])
                    outcome = await call("run_backtest", hypothesis_id=HYPOTHESIS, config=cfg)
                    if best is None or outcome["sharpe"] > best[0]:
                        best = (outcome["sharpe"], cfg)
                await call("robustness_report", hypothesis_id=HYPOTHESIS)
                await call("stress_by_state", hypothesis_id=HYPOTHESIS, config=best[1])

    lines = [
        "# Recorded MCP session",
        "",
        f"Recorded {date.today().isoformat()} by `scripts/record_mcp_session.py` over stdio "
        "against `alphascout/serving/mcp_server.py`, starting from an empty history. "
        "Requests and responses are verbatim. The client is a script, not a language model.",
    ]
    for i, (name, arguments, text) in enumerate(log, 1):
        lines += ["", f"## {i}. `{name}`", "", "Request:", "", "```json",
                  json.dumps(arguments, indent=2), "```", "", "Response:", "", "```json",
                  text, "```"]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{len(log)} calls -> {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
