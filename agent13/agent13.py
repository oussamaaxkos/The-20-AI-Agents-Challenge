import asyncio
import sys
from pathlib import Path
from typing import TypedDict, Annotated
from dotenv import load_dotenv, find_dotenv

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

BASE_DIR = Path(__file__).resolve().parent
env_path = find_dotenv() or (BASE_DIR.parent / "agent10" / ".env")
load_dotenv(env_path)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


async def run_mcp_agent():
    server_script = str(BASE_DIR / "mcp_server.py")

    # Connect to one or more MCP servers via standardized transport
    client = MultiServerMCPClient(
        {
            "engineering_ops": {
                "command": sys.executable,
                "args": [server_script],
                "transport": "stdio",
            }
        }
    )

    # Dynamically discover all tools exposed by connected MCP servers
    mcp_tools = await client.get_tools()
    print(f"Connected to MCP server. Loaded {len(mcp_tools)} tools: {[t.name for t in mcp_tools]}")

    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0).bind_tools(mcp_tools)

    async def orchestrator_node(state: AgentState) -> dict:
        system = SystemMessage(
            content=(
                "You are an MCP-Enabled Engineering Operations Agent.\n"
                "- Use the dynamically discovered MCP tools to inspect workspace files and diagnose service health.\n"
                "- Chain multiple MCP tool calls when needed before giving a grounded, concise answer."
            )
        )
        response = await llm.ainvoke([system, *state["messages"]])
        return {"messages": [response]}

    builder = StateGraph(AgentState)
    builder.add_node("orchestrator", orchestrator_node)
    builder.add_node("tools", ToolNode(mcp_tools))

    builder.add_edge(START, "orchestrator")
    builder.add_conditional_edges("orchestrator", tools_condition)
    builder.add_edge("tools", "orchestrator")

    agent = builder.compile()

    prompt = (
        "List all Python files in this workspace, read mcp_server.py to see what services exist, "
        "and check the diagnostics for any service that might have latency issues."
    )
    print(f"\nUser: {prompt}\n")
    result = await agent.ainvoke({"messages": [HumanMessage(content=prompt)]})
    print(f"Agent:\n{result['messages'][-1].content}")


if __name__ == "__main__":
    asyncio.run(run_mcp_agent())