from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

from security.input_guard import validate_input
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from the project root
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path)

# Verify configuration
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found!")

# 1. Define the agent state

class AgentState(TypedDict):
    user_input: str
    is_valid: bool
    security_reason: str
    response: str

# 2. Initialize Groq
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
)

# 3. Input security node
def input_security(state: AgentState):
    print("[SECURITY] Checking user input...")
    result = validate_input(state["user_input"])

    return {
        "is_valid": result.allowed,
        "security_reason": result.reason,
        "response": (
            "" if result.allowed
            else f"Request rejected: {result.reason}"
        )
    }

# 4. Routing function
def route_after_security(state: AgentState):
    if state["is_valid"]:
        return "continue"
    return "reject"

# 5. LLM node
def llm_node(state: AgentState):
    messages = [
        SystemMessage(
            content="You are a helpful AI assistant."
            "Answer the user's request clearly."
        ),
        HumanMessage(content=state["user_input"])
    ]

    result = llm.invoke(messages)

    return {
        "response": result.content
    }

# 6. Build the graph
builder = StateGraph(AgentState)

builder.add_node("input_security", input_security)
builder.add_node("llm_node", llm_node)

builder.add_edge(START, "input_security")

builder.add_conditional_edges(
    "input_security",
    route_after_security,
    {
        "continue": "llm_node",
        "reject": END
    }
)

builder.add_edge("llm_node", END)

# 7. Compile

agent = builder.compile()

