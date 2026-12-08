import json
import sqlite3
import uuid
from typing import TypedDict, Annotated
from dotenv import load_dotenv

from langchain_groq import ChatGroq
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
conn.execute("PRAGMA foreign_keys = ON")

conn.execute("""
    CREATE TABLE IF NOT EXISTS users (
        user_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        facts TEXT NOT NULL
    )
""")

conn.execute("""
    CREATE TABLE IF NOT EXISTS conversations (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        messages TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users(user_id)
    )
""")

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    facts: list[str]


def create_user(name: str, user_id: str | None = None) -> str:
    uid = user_id or str(uuid.uuid4())[:8]
    cur = conn.execute(
        "INSERT OR IGNORE INTO users (user_id, name, facts) VALUES (?, ?, ?)",
        (uid, name, json.dumps([]))
    )
    conn.commit()
    if cur.rowcount == 0:
        raise ValueError(f"User ID '{uid}' already exists.")
    return uid


def list_users() -> list[tuple[str, str]]:
    return conn.execute("SELECT user_id, name FROM users").fetchall()


def get_user(user_id: str) -> tuple[str, list[str]] | None:
    row = conn.execute(
        "SELECT name, facts FROM users WHERE user_id = ?",
        (user_id,)
    ).fetchone()

    if not row:
        return None

    return row[0], json.loads(row[1])


def save_user_facts(user_id: str, facts: list[str]):
    conn.execute(
        "UPDATE users SET facts = ? WHERE user_id = ?",
        (json.dumps(facts), user_id)
    )
    conn.commit()


def list_user_convs(user_id: str) -> list[str]:
    rows = conn.execute(
        "SELECT id FROM conversations WHERE user_id = ?",
        (user_id,)
    ).fetchall()
    return [r[0] for r in rows]


def load_conv(conv_id: str, user_id: str) -> list[AnyMessage]:
    row = conn.execute(
        "SELECT user_id, messages FROM conversations WHERE id = ?",
        (conv_id,)
    ).fetchone()

    if not row:
        return []

    if row[0] != user_id:
        raise ValueError(f"Conversation '{conv_id}' belongs to another user.")

    return messages_from_dict(json.loads(row[1]))


def save_conv(conv_id: str, user_id: str, messages: list[AnyMessage]):
    msg_data = json.dumps(messages_to_dict(messages))

    conn.execute(
        "INSERT OR REPLACE INTO conversations (id, user_id, messages) VALUES (?, ?, ?)",
        (conv_id, user_id, msg_data),
    )
    conn.commit()


def chat(state: AgentState) -> dict:
    existing_facts = state.get("facts", [])

    chat_prompt = [
        SystemMessage(
            content=f"You are a helpful assistant. Known user facts: {existing_facts}"
        ),
        *state["messages"],
    ]

    response = llm.invoke(chat_prompt)

    fact_prompt = [
        SystemMessage(
            content=(
                "Extract durable facts about the user from the conversation. "
                f"Existing facts: {existing_facts}\n"
                "Return ONLY valid JSON in this exact format: "
                '{"facts": ["fact 1", "fact 2"]}. '
                "Preserve relevant existing facts and avoid duplicates. "
                "Do not invent facts."
            )
        ),
        *state["messages"],
    ]

    fact_response = llm.invoke(fact_prompt)

    try:
        extracted = json.loads(fact_response.content)
        facts = extracted.get("facts", existing_facts)
    except (json.JSONDecodeError, TypeError):
        facts = existing_facts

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
    try:
        while True:
            action = input("Enter [1] to create a new user, or [2] to load an existing user: ").strip()
            if action in {"1", "2"}:
                break
            print("Invalid choice. Please enter 1 or 2.\n")

        if action == "1":
            name = input("Enter new user name: ").strip() or "User"
            while True:
                custom_id = input("Enter custom user ID (or press Enter to auto-generate): ").strip()
                try:
                    user_id = create_user(name, custom_id or None)
                    print(f"Created user '{name}' with ID: {user_id}")
                    break
                except ValueError as e:
                    print(f"{e} Try a different ID.")
        else:
            existing = list_users()
            if existing:
                print("Existing users:", ", ".join(f"{uid} ({uname})" for uid, uname in existing))
            user_id = input("Enter existing user ID: ").strip()

        user_data = get_user(user_id)
        if not user_data:
            print("User not found.")
            exit()

        user_name, facts = user_data

        user_convs = list_user_convs(user_id)
        if user_convs:
            print("Your existing chats:", ", ".join(user_convs))

        conv_id = input("Enter conversation ID (or press Enter for a new chat): ").strip() or str(uuid.uuid4())[:8]
        messages = load_conv(conv_id, user_id)

        print(f"\nLogged in as {user_name} (User ID: {user_id}) | Chat ID: {conv_id}")
        if facts:
            print(f"Loaded user facts: {facts}")

        while True:
            user_input = input("\nYou: ").strip()
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                break

            messages.append(HumanMessage(content=user_input))

            result = app.invoke({
                "messages": messages,
                "facts": facts
            })

            messages = result["messages"]
            facts = result["facts"]

            save_conv(conv_id, user_id, messages)
            save_user_facts(user_id, facts)

            print(f"\nAI: {messages[-1].content}")

    except (KeyboardInterrupt, ValueError) as e:
        if isinstance(e, ValueError):
            print(f"\nError: {e}")
    finally:
        conn.close()