-- Enable foreign key constraints in SQLite
PRAGMA foreign_keys = ON;

-- 1. Users Table (Root Entity)
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    username TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. User Profiles / Long-Term Semantic Memory (1-to-1 with users)
-- Each user has exactly ONE row here holding their persistent facts.
CREATE TABLE IF NOT EXISTS user_profiles (
    user_id TEXT PRIMARY KEY,
    facts TEXT NOT NULL DEFAULT '[]',          -- JSON array of durable facts: ["Uses Python", ...]
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

-- 3. Conversations / Session Episodic Memory (1-to-Many with users)
-- Each new conversation creates ONE new row linked to user_id.
CREATE TABLE IF NOT EXISTS conversations (
    conv_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT DEFAULT 'New Conversation',
    messages TEXT NOT NULL DEFAULT '[]',       -- JSON array of serialized LangChain messages
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
);

-- Index for fast lookup of all conversations belonging to a specific user
CREATE INDEX IF NOT EXISTS idx_conversations_user_id ON conversations(user_id);