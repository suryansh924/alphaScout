"""Call the containerised MCP server over stdio. Usage: python scripts/docker_smoke_test.py"""
import asyncio
import json

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main() -> None:
    server = StdioServerParameters(command="docker", args=["run", "-i", "--rm", "alphascout-mcp"])
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        print([t.name for t in (await session.list_tools()).tools])
        proposal = await session.call_tool(
            "propose_next_experiment", {"hypothesis_id": "rev_price_delta", "budget": 5})
        cfg = json.loads(proposal.content[0].text)["full_config"]
        result = await session.call_tool(
            "run_backtest", {"hypothesis_id": "rev_price_delta", "config": json.dumps(cfg)})
        print(result.content[0].text)


if __name__ == "__main__":
    asyncio.run(main())
