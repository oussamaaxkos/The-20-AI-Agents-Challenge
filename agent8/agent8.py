import json
import sqlite3
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage,
    messages_from_dict,
    messages_to_dict,
)
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

load_dotenv()

conn = sqlite3.connect("conversations.db")
conn.execute("""
    CREATE TABLE IF NOT EXISTS conversations (
        id TEXT PRIMARY KEY,
        messages TEXT,
        facts TEXT
    )
""")

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    facts: list[str]


class FactExtractionResult(BaseModel):
    facts: list[str] = Field(
        description="A list of relevant facts extracted from the provided information."
    )


llm_with_structured_output = llm.with_structured_output(FactExtractionResult)


def load_conv(conv_id: str) -> tuple[list, list[str]]:
    row = conn.execute(
        "SELECT messages, facts FROM conversations WHERE id = ?", (conv_id,)
    ).fetchone()
    if not row:
        return [], []
    return messages_from_dict(json.loads(row[0])), json.loads(row[1])


def save_conv(conv_id: str, messages: list, facts: list[str]):
    msg_data = json.dumps(messages_to_dict(messages))
    facts_data = json.dumps(facts)
    conn.execute(
        "INSERT OR REPLACE INTO conversations (id, messages, facts) VALUES (?, ?, ?)",
        (conv_id, msg_data, facts_data),
    )
    conn.commit()


def chat(state: AgentState) -> dict:
    existing_facts = state.get("facts", [])

    chat_prompt = [
        SystemMessage(content=f"You are a helpful assistant. Known user facts: {existing_facts}"),
        *state["messages"],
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
        "messages": [response],
        "facts": facts,
    }


graph = StateGraph(AgentState)
graph.add_node("chat", chat)
graph.add_edge(START, "chat")
graph.add_edge("chat", END)

app = graph.compile()


if __name__ == "__main__":
    conv_id = "id1"
    messages, facts = load_conv(conv_id)

    try:
        while True:
            user_input = input("\nYou: ").strip()
            if user_input.lower() in {"exit", "quit"}:
                break

            messages.append(HumanMessage(content=user_input))
            result = app.invoke({"messages": messages, "facts": facts})

            messages = result["messages"]
            facts = result["facts"]

            print("AI:", messages[-1].content)
            print("Saved Facts:", facts)
    finally:
        save_conv(conv_id, messages, facts)
        print(f"\nConversation '{conv_id}' saved.")