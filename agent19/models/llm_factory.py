from langchain_groq import ChatGroq

from config.settings import (
    GROQ_API_KEY,
    CHEAP_MODEL,
    POWERFUL_MODEL
)

def get_cheap_model():
    return ChatGroq(
        model=CHEAP_MODEL,
        max_tokens=1024,
        api_key=GROQ_API_KEY,
        temperature=0,
        model_kwargs={
            "including_reasoning": False
        }
    )

def get_powerful_model():
    return ChatGroq(
        model=POWERFUL_MODEL,
        api_key=GROQ_API_KEY,
        max_tokens=1024,
        temperature=0,
        model_kwargs={
            "including_reasoning": True
        }
    )


