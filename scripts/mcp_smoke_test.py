import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    server_params = StdioServerParameters(
        command="python",
        args=["alphascout/serving/mcp_server.py"]
    )
    
    print("Starting MCP Client and connecting to server over stdio...")
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            print("Initializing session...")
            await session.initialize()
            
            print("\nRequesting tool list...")
            tools = await session.list_tools()
            for t in tools.tools:
                print(f" - {t.name}: {t.description}")
                
            print("\nCalling tool 'robustness_report' via JSON-RPC over stdio...")
            result = await session.call_tool("robustness_report", arguments={"hypothesis_id": "mom_price_delta_long"})
            
            print("\nResponse from server:")
            for content in result.content:
                if content.type == "text":
                    print(content.text)

if __name__ == "__main__":
    asyncio.run(main())
