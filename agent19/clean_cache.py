import sqlite3

conn = sqlite3.connect("semantic_cache.db")

cursor = conn.execute(
    "DELETE FROM cache WHERE answer IS NULL OR TRIM(answer) = ?",
    ("",)
)

print(f"Removed {cursor.rowcount} empty entries.")

conn.commit()
conn.close()