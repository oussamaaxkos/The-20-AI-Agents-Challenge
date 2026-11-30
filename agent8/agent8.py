import operator
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    facts = list[str]

class FactExtractionResult(BaseModel):
    facts: list[str] = Field(
        description="A list of relevant facts extracted from the provided information."
    )

llm_with_structured_output = llm.with_structured_output(FactExtractionResult)


def chat(state: AgentState) -> AgentState:
    """ Generate a response based on the current state and update the state with the new message. """
    existing_facts = state.get("facts",[])
    chat_prompt = [
        SystemMessage(content=f"You are a helpful assistant. know user facts : {existing_facts}"),
        *state["messages"]
    ]

    response = llm.invoke(chat_prompt)

    fact_prompt = [
        SystemMessage(
            content=(
                f"Existing facts: {existing_facts}\n"
                "Update and deduplicate the list of durable facts about the user based on the conversation."
            )
        ),
        *state["messages"],
    ]
    facts = llm_with_structured_output.invoke(fact_prompt).facts

    return {
        "messages":[response],
        "facts": facts,
    }



    response = llm.invoke(messages=state["messages"])
    facts = llm_with_structured_output.invoke(messages=state["messages"]).facts
    return {
        "messages": [HumanMessage(content=response)],
        "facts": facts,
    }

graph = StateGraph(AgentState)

graph.add_node("chat", chat)


graph.add_edge(START, "chat")
graph.add_edge("chat", END)




app = graph.compile()






