from unittest.mock import MagicMock
from langchain_core.messages import AIMessage
import app.agent.core as core_module
from app.agent.core import ResearchAgent


def test_agent_initialization(monkeypatch):
    mock_graph = MagicMock()
    monkeypatch.setattr(core_module, "build_graph", lambda checkpointer=None: mock_graph)

    agent = ResearchAgent()
    assert agent.graph is mock_graph


def test_agent_run(monkeypatch):
    mock_graph = MagicMock()
    mock_graph.invoke.return_value = {
        "messages": [AIMessage(content="RAG improves document-based question answering.")]
    }
    monkeypatch.setattr(core_module, "build_graph", lambda checkpointer=None: mock_graph)

    agent = ResearchAgent()
    result = agent.run("How does RAG help?")

    assert result == "RAG improves document-based question answering."
    mock_graph.invoke.assert_called_once()