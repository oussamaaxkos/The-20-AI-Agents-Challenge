from pathlib import Path
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from app.config import settings


def get_checkpointer(db_path: str | None = None) -> SqliteSaver:
    """Create and return a SQLite-backed LangGraph checkpointer."""
    target_path = db_path or settings.SQLITE_DB_PATH

    if target_path != ":memory:":
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(target_path, check_same_thread=False)
    return SqliteSaver(conn)