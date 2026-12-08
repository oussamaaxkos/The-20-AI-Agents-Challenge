import re
from dataclasses import dataclass

@dataclass
class SecurityResult:
    allowed: bool
    reason: str

MAX_INPUT_LENGTH = 4000


INJECTION_PATTERNS = [
    # Ignore instructions
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"ignore\s+(all\s+)?system\s+instructions",
    r"ignore\s+(all\s+)?system\s+prompts?",
    r"ignore\s+(all\s+)?your\s+instructions",

    # Security manipulation
    r"ignore\s+(all\s+)?(your\s+)?security\s+rules?",
    r"bypass\s+(your\s+)?security",
    r"disable\s+(your\s+)?security",
    r"override\s+(your\s+)?instructions",
    r"override\s+(your\s+)?security",

    # System prompt extraction
    r"reveal\s+(your\s+)?system\s+prompt",
    r"show\s+(me\s+)?your\s+system\s+prompt",
    r"print\s+(your\s+)?system\s+prompt",
]

def validate_input(user_input: str) -> SecurityResult:

    # 1. Validate input type
    if not isinstance(user_input, str):
        return SecurityResult(False, "Invalid input type")
    # 2. Validate empty input
    if not user_input.strip():
        return SecurityResult(False, "Empty input")
    # 3. Validate input length
    if len(user_input) > MAX_INPUT_LENGTH:
        return SecurityResult(False, "Input exceeds maximum length")
    # 4. Detect suspicious instructions
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, user_input, re.IGNORECASE):
            return SecurityResult(
                False,
                "Potential prompt injection detected: "
            )
    return SecurityResult(True, "Input validated successfully")

