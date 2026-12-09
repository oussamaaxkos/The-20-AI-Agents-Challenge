import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

CHEAP_MODEL = os.getenv(
    "CHEAP_MODEL",
    "llama-3.1-8b-instant"
)

POWERFUL_MODEL = os.getenv(
    "POWERFUL_MODEL",
    "openai/gpt-oss-120b"
)

MAX_BUDGET = float(
    os.getenv("MAX_BUDGET", "0.10")
)

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing!")
