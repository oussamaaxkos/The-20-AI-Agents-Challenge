from langchain_groq import ChatGroq
from app.config import settings

def get_llm() -> ChatGroq:
    """ Initialize the configured Groq language model. """

    return ChatGroq(
        model=settings.MODEL_NAME,
        temperature=settings.TEMPERATURE,
        api_key=settings.GROQ_API_KEY
    )
