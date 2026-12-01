import json
import sqlite3
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig

conn = sqlite3.connect("agent_memory.db", check_same_thread=False)


def _get_user_id(config: RunnableConfig) -> str:
    return config["configurable"]["user_id"]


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