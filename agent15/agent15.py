from typing import TypedDict, Annotated
from dotenv import load_dotenv, find_dotenv

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_mcp_adapter.client import MultiServerMCPClient
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.types import Command
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from typing import TypedDict
from pydantic import BaseModel, Field


load_dotenv()

class PlanTask(TypedDict):
    task:str
    completed: bool
    result: str

class AgentState(TypedDict):
    user_request: str
    plan: list[PlanTask]


llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

class Plannes(BaseModel):
    steps = list[str] = Field(description="Ordered list of atomic, self-contained steps to achieve the objective.")

planner_llm = llm.with_structured_output(Plannes)





            


    

    




