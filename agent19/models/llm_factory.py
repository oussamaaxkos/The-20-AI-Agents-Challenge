from langchain_groq import ChatGroq

from config.settings import (
    GROQ_API_KEY,
    CHEAP_MODEL,
    POWERFUL_MODEL
)

def get_cheap_model():
    return ChatGroq(
        model=CHEAP_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0,
    )

def get_powerful_model():
    return ChatGroq(
        model=POWERFUL_MODEL,
        api_key=GROQ_API_KEY,
        temperature=0,
    )


