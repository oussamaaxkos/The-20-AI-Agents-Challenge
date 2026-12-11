from unittest.mock import MagicMock

import app.agent.llm as llm_module
from app.config import settings


def test_get_llm_initializes_groq(monkeypatch):

    mock_chat_groq = MagicMock()

    monkeypatch.setattr(
        llm_module,
        "ChatGroq",
        mock_chat_groq
    )

    llm_module.get_llm()

    mock_chat_groq.assert_called_once_with(
        model=settings.MODEL_NAME,
        temperature=settings.TEMPERATURE,
        api_key=settings.GROQ_API_KEY,
    )

def test_get_llm_returns_model(monkeypatch):

    mock_model = MagicMock()
    mock_chat_groq = MagicMock(return_value=mock_model)

    monkeypatch.setattr(
        llm_module,
        "ChatGroq",
        mock_chat_groq
    )

    result = llm_module.get_llm()

    assert result is mock_model

