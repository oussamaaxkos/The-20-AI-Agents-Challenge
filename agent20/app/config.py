from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Application
    APP_NAME: str = "Agent20 Production AI"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # LLM
    GROQ_API_KEY: str
    MODEL_NAME: str = "openai/gpt-oss-120b"
    TEMPERATURE: float = 0.0

    # RAG / Vector Store
    QDRANT_PATH: str = "./data/qdrant_db"
    QDRANT_COLLECTION: str = "research_docs"
    VECTOR_DIM: int = 256
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 120

    # Memory / Persistence
    SQLITE_DB_PATH: str = "./data/checkpoints.sqlite"

    # LangSmith
    LANGSMITH_API_KEY: str | None = None
    LANGSMITH_TRACING: bool = False
    LANGSMITH_PROJECT: str = "agent20-production"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


settings = Settings()