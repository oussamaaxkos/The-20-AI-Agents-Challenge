import json
import sqlite3
from typing import TypedDict, Annotated
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import (
    AnyMessage,
    SystemMessage,
    HumanMessage,
    messages_from_dict,
    messages_to_dict,
)
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

# 1. Database Connection & Schema Initialization
conn = sqlite3.connect("agent_memory.db", check_same_thread=False)
conn.execute("PRAGMA foreign_keys = ON;")
conn.executescript("""
    CREATE TABLE IF NOT EXISTS users (
        user_id TEXT PRIMARY KEY,
        username TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS user_profiles (
        user_id TEXT PRIMARY KEY,
        facts TEXT NOT NULL DEFAULT '[]',
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS conversations (
        conv_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        title TEXT DEFAULT 'New Conversation',
        messages TEXT NOT NULL DEFAULT '[]',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
    );

    CREATE INDEX IF NOT EXISTS idx_conversations_user_id ON conversations(user_id);
""")
conn.commit()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")


# 2. Agent State
class AgentState(TypedDict):
    user_id: str
    conv_id: str
    messages: Annotated[list[AnyMessage], add_messages]
    facts: list[str]


# 3. Helper Functions (User, Profile & Conversation Persistence)
def ensure_user(user_id: str, username: str | None = None):
    conn.execute(
        "INSERT OR IGNORE INTO users (user_id, username) VALUES (?, ?)",
        (user_id, username or user_id),
    )
    conn.execute(
        "INSERT OR IGNORE INTO user_profiles (user_id, facts) VALUES (?, '[]')",
        (user_id,),
    )
    conn.commit()


def load_conversation(conv_id: str, user_id: str) -> list[AnyMessage]:
    ensure_user(user_id)
    row = conn.execute(
        "SELECT messages FROM conversations WHERE conv_id = ?", (conv_id,)
    ).fetchone()
    if not row:
        conn.execute(
            "INSERT INTO conversations (conv_id, user_id, messages) VALUES (?, ?, '[]')",
            (conv_id, user_id),
        )
        conn.commit()
        return []
    return messages_from_dict(json.loads(row[0]))


def save_conversation(conv_id: str, messages: list[AnyMessage]):
    conn.execute(
        "UPDATE conversations SET messages = ?, updated_at = CURRENT_TIMESTAMP WHERE conv_id = ?",
        (json.dumps(messages_to_dict(messages)), conv_id),
    )
    conn.commit()


def _get_user_id(config: RunnableConfig) -> str:
    return config["configurable"]["user_id"]


# 4. Long-Term Memory CRUD Tools
@tool
def read_facts(config: RunnableConfig) -> list[str]:
    """Read all stored long-term facts for the current user."""
    user_id = _get_user_id(config)
    row = conn.execute(
        "SELECT facts FROM user_profiles WHERE user_id = ?", (user_id,)
    ).fetchone()
    return json.loads(row[0]) if row else []


@tool
def add_facts(new_facts: list[str], config: RunnableConfig) -> str:
    """Append new durable facts about the user without duplicates."""
    user_id = _get_user_id(config)
    current = read_facts.invoke({}, config=config)
    merged = list(dict.fromkeys([*current, *new_facts]))

    conn.execute(
        """
        INSERT INTO user_profiles (user_id, facts, updated_at)
        VALUES (?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(user_id) DO UPDATE SET
            facts = excluded.facts,
            updated_at = CURRENT_TIMESTAMP
        """,
        (user_id, json.dumps(merged)),
    )
    conn.commit()
    return f"Added facts. Total stored: {len(merged)}"


@tool
def update_facts(updated_facts: list[str], config: RunnableConfig) -> str:
    """Replace the user's stored facts list with an updated, deduplicated list."""
    user_id = _get_user_id(config)
    conn.execute(
        """
        INSERT INTO user_profiles (user_id, facts, updated_at)
        VALUES (?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(user_id) DO UPDATE SET
            facts = excluded.facts,
            updated_at = CURRENT_TIMESTAMP
        """,
        (user_id, json.dumps(updated_facts)),
    )
    conn.commit()
    return f"Updated facts. Total stored: {len(updated_facts)}"


@tool
def delete_facts(facts_to_remove: list[str], config: RunnableConfig) -> str:
    """Remove specific outdated or forgotten facts from the user's profile."""
    user_id = _get_user_id(config)
    current = read_facts.invoke({}, config=config)
    remove_set = {f.strip().lower() for f in facts_to_remove}
    remaining = [f for f in current if f.strip().lower() not in remove_set]

    conn.execute(
        "UPDATE user_profiles SET facts = ?, updated_at = CURRENT_TIMESTAMP WHERE user_id = ?",
        (json.dumps(remaining), user_id),
    )
    conn.commit()
    return f"Removed matching facts. Remaining: {len(remaining)}"


memory_tools = [read_facts, add_facts, update_facts, delete_facts]
llm_with_tools = llm.bind_tools(memory_tools)


# 5. Chat Node & Graph Definition
def chat_node(state: AgentState, config: RunnableConfig) -> dict:
    current_facts = read_facts.invoke({}, config=config)

    system_prompt = SystemMessage(
        content=(
            "You are a helpful AI assistant with persistent long-term memory.\n"
            f"Current User Profile Facts: {current_facts}\n\n"
            "Memory Rules:\n"
            "- Use `add_facts` when the user shares new durable preferences, skills, goals, or personal facts.\n"
            "- Use `update_facts` when an existing fact changes or needs consolidation.\n"
            "- Use `delete_facts` when the user asks you to forget specific facts.\n"
            "- Do NOT store temporary or one-off questions.\n"
            "- Answer naturally using known facts without saying 'According to my database'."
        )
    )

    recent_messages = state["messages"][-12:]
    response = llm_with_tools.invoke([system_prompt, *recent_messages], config=config)

    return {
        "messages": [response],
        "facts": current_facts,
    }


builder = StateGraph(AgentState)
builder.add_node("chat", chat_node)
builder.add_node("tools", ToolNode(memory_tools))

builder.add_edge(START, "chat")
builder.add_conditional_edges("chat", tools_condition)
builder.add_edge("tools", "chat")

app = builder.compile()


# 6. CLI Session Loop (Load once on start, save once on exit)
def run_session(user_id: str, conv_id: str):
    config = {"configurable": {"user_id": user_id, "conv_id": conv_id}}
    messages = load_conversation(conv_id, user_id)
    facts = read_facts.invoke({}, config=config)

    print(f"User: '{user_id}' | Conversation: '{conv_id}' | Loaded {len(messages)} messages, {len(facts)} facts.")

    try:
        while True:
            user_input = input("\nYou: ").strip()
            if user_input.lower() in {"exit", "quit"}:
                break

            messages.append(HumanMessage(content=user_input))
            result = app.invoke(
                {
                    "user_id": user_id,
                    "conv_id": conv_id,
                    "messages": messages,
                    "facts": facts,
                },
                config=config,
            )

            messages = result["messages"]
            facts = result["facts"]

            print("AI:", messages[-1].content)
            print("Profile Facts:", facts)
    finally:
        save_conversation(conv_id, messages)
        print(f"\nSaved conversation '{conv_id}' to agent_memory.db.")


if __name__ == "__main__":
    run_session(user_id="oussama", conv_id="conv-1")