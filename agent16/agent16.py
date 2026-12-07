from typing import TypedDict, Annotated
from dotenv import load_dotenv, find_dotenv

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.types import Command
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from typing import TypedDict
from pydantic import BaseModel, Field
from langgraph.config import get_stream_writer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn
from langgraph.types import interrupt ,Command
from langchain.agents import AgentState
from dotenv import load_dotenv
from langgraph.checkpoints.memory import InMemorySaver


load_dotenv()



llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)




class AgentState(TypedDict):
    request: str
    messages: Annotated[list[AnyMessage], add_messages]


def DraftEmail(state: AgentState) -> dict:
    system = SystemMessage(
        content=(
            "You are an email drafting assistant. Your task is to draft a professional email based on the user's request."
        )
    )
    email_draft = llm.invoke([state["messages"][-1], system, HumanMessage(content=state["request"])])
    return {"messages": [email_draft]}

def human_approval(state: AgentState) -> dict:
    feedback = interrupt({
        "draft": state["messages"][-1].content,
        "instruction" : "Approve or provide feedback to revise the email."
    })
    return {
        "message" : [HumanMessage(content=feedback)]
    }


def continue_or_end(state: AgentState) -> dict:
    if state["messages"][-1].content.lower() == "approve":
        print("Email approved. Ending the process.")
        return "END"
    else :
        return "DraftEmail"


graph = StateGraph(AgentState)
graph.add_node("DraftEmail", DraftEmail)
graph.add_node("human_approval", human_approval)

graph.add_edge(START, "DraftEmail")
graph.add_edge("DraftEmail", "human_approval")
graph.add_edge("human_approval", END)




app = graph.compile(checkpointer=InMemorySaver())

config = {"configurable":{"thread_id":"email-1"}}

result = app.invoke(
    {
        "request":"Draft an email to the team about the upcoming project deadline.",
        "messages":[]
    },
    config = config
)



# this will resume from the interruption point, not from START

result = app.invoke(
    Command(resume="approve"),
    config=config
)
