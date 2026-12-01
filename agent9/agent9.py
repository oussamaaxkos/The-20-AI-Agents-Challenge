from typing import TypedDict, Annotated
from dotenv import load_dotenv
from pydantic import BasedModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AnyMessage, HumanMessage
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

import sqlite3

conn = sqlite3.connect("agent_memory.sb")
conn.execute("PRAGMA foreign_keys = ON;")

with open("schema.sql", "r", encoding="utf-8") as f:
    conn.executescript(f.read())

conn.commit()

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

class AgentState(TypedDict):
    user_id: str
    conv_id: str
    messages: Annotated[list[AnyMessage], add_messages]
    facts: list[str]





