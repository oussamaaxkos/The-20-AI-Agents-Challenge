from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()


def run_tool_agent(system_prompt: str, task: str, tools: list) -> dict:
    llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    def call_llm(state: MessagesState):
        messages = [SystemMessage(content=system_prompt)] + state["messages"]
        return {"messages": [llm_with_tools.invoke(messages)]}

    graph = StateGraph(MessagesState)
    graph.add_node("llm", call_llm)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "llm")
    graph.add_conditional_edges("llm", tools_condition)
    graph.add_edge("tools", "llm")

    result = graph.compile().invoke(
        {"messages": [HumanMessage(content=task)]},
        config={"recursion_limit": 10},
    )

    tools_used = [
        call["name"]
        for message in result["messages"]
        for call in getattr(message, "tool_calls", [])
    ]

    return {
        "analysis": result["messages"][-1].content,
        "tools_used": tools_used,
    }