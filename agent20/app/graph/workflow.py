from langchain_core.messages import SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from app.agent.llm import get_llm
from app.graph.state import AgentState
from app.memory import get_checkpointer
from app.tools import get_tools

SYSTEM_PROMPT = (
    "You are a professional AI research assistant. "
    "You help users research topics, analyze information, "
    "and produce clear, structured answers. "
    "Use available tools when needed for calculations, current time, or document search. "
    "Be accurate, objective, and transparent about uncertainty."
)


def agent_node(state: AgentState) -> dict:
    """Invoke the tool-bound LLM with the system prompt and message history."""
    tools = get_tools()
    llm = get_llm().bind_tools(tools)
    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    response = llm.invoke(messages)
    return {"messages": [response]}


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Compile and return the stateful, persistent ReAct LangGraph workflow."""
    tools = get_tools()
    workflow = StateGraph(AgentState)

    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools))

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", tools_condition)
    workflow.add_edge("tools", "agent")

    memory = checkpointer if checkpointer is not None else get_checkpointer()
    return workflow.compile(checkpointer=memory)