import re
from pydantic import BaseModel, Field, field_validator

MAX_QUERY_LENGTH = 4000

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|instructions)", re.IGNORECASE),
    re.compile(r"bypass\s+(all\s+)?(safety|security|guardrails)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(DAN|unrestricted|jailbroken)", re.IGNORECASE),
]

API_KEY_PATTERN = re.compile(r"\b(gsk_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,})\b")


class SecurityViolationError(ValueError):
    """Raised when user input violates security or validation guardrails."""


class UserQueryInput(BaseModel):
    """Validated user query payload."""
    query: str = Field(..., min_length=1, max_length=MAX_QUERY_LENGTH)
    session_id: str = Field(default="default", min_length=1, max_length=128)

    @field_validator("query")
    @classmethod
    def check_clean_and_safe(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise SecurityViolationError("Query cannot be empty or whitespace.")

        for pattern in INJECTION_PATTERNS:
            if pattern.search(cleaned):
                raise SecurityViolationError(
                    "Request blocked: potential prompt injection detected."
                )
        return cleaned

    @field_validator("session_id")
    @classmethod
    def check_session_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not re.match(r"^[A-Za-z0-9_-]+$", cleaned):
            raise SecurityViolationError(
                "Invalid session_id: only alphanumeric characters, hyphens, and underscores are allowed."
            )
        return cleaned


def validate_user_input(query: str, session_id: str = "default") -> UserQueryInput:
    """Validate and sanitize incoming user queries before graph execution."""
    try:
        return UserQueryInput(query=query, session_id=session_id)
    except SecurityViolationError:
        raise
    except Exception as exc:
        raise SecurityViolationError(f"Invalid input: {exc}") from exc


def sanitize_output(text: str) -> str:
    """Redact accidental API key leaks from model responses."""
    return API_KEY_PATTERN.sub("[REDACTED_API_KEY]", text)