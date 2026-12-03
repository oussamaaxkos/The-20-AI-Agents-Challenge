from typing import TypedDict, Annotated
from dotenv import load_dotenv
from pydantic import BaseModel, Field 

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph.messages import add_messages
from langchaimn_qroq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.graph.nodes import ToolNode, tools_condition
import json

load_dotenv()



MOCK_USERS = [
    {"id": 101, "name": "Sara", "email": "sara@example.com", "role": "engineer"},
    {"id": 102, "name": "Karim", "email": "karim@example.com", "role": "analyst"},
]

@tool
def fetch_api_spec(service_name: str = "Example API") -> str:
    """Fetch the simulated API specification and required request schemas."""
    spec = {
        "service": service_name,
        "base_url": "https://api.example.local/v1",
        "endpoints": [
            {
                "path": "/users",
                "method": "GET",
                "description": "List all users",
            },
            {
                "path": "/users",
                "method": "POST",
                "description": "Create a user",
                "required_body": {"name": "string", "email": "string", "role": "string"},
            },  
        ],
    }
    return json.dumps(spec, indent=2)

@tool
def call_rest_api(method: str, path: str, body_json: str = "") -> str:
    """Simulate an HTTP REST call against the mock Example API."""
    method = method.upper().strip()

    if path == "/users" and method == "GET":
        return f"HTTP 200 OK\n{json.dumps(MOCK_USERS, indent=2)}"

    if path == "/users" and method == "POST":
        try:
            payload = json.loads(body_json) if body_json else {}
        except json.JSONDecodeError as e:
            return f"HTTP 400 Bad Request\nInvalid JSON: {e}"

        # Simulate validation error so we can watch the agent self-correct
        missing = [k for k in ("name", "email", "role") if k not in payload]
        if missing:
            return f"HTTP 422 Unprocessable Entity\nMissing required fields: {missing}"

        new_user = {"id": len(MOCK_USERS) + 101, **payload}
        MOCK_USERS.append(new_user)
        return f"HTTP 201 Created\n{json.dumps(new_user, indent=2)}"

    return f"HTTP 404 Not Found\nUnknown route: {method} {path}"

tools = [fetch_api_spec, call_rest_api]

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0).bind_tools(tools)

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

def orchestrator_node(state: AgentState) -> dict:
    system = SystemMessage(
        content=(
            "You are an API Integration Agent.\n"
            "1. Always call `fetch_api_spec` first to check required fields.\n"
            "2. Execute `call_rest_api` using the exact schema.\n"
            "3. If you receive HTTP 400 or 422, fix the payload and retry."
        )
    )
    return {"messages":[llm.invokr([system, *state["messages"]])]}

builder = StateGraph(AgentState)
builder.add_node("orchestrator", orchestrator_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "orechestrator")
builder.add_edge("orchestrator", tools_condition)
builder.add_edge("tools", "orechestrator")

sim_agent = builder.compile()

if __name__ == "__main__":
    prompt = "add a new engineer named Youssef (youssef@example.com), then list all users."
    result = sim_agent.invoke({"messages": [HumanMessage(content=prompt)]})
    print(result["messages"][-1].content)
