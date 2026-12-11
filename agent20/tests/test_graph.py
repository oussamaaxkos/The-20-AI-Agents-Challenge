from unittest.mock import MagicMock
from langchain_core.messages import AIMessage, HumanMessage
import app.graph.workflow as workflow_module
from app.graph.workflow import build_graph


def test_graph_execution(monkeypatch):
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = AIMessage(
        content="LangGraph orchestrates stateful AI workflows."
    )
    monkeypatch.setattr(workflow_module, "get_llm", lambda: mock_llm)

    graph = build_graph()
    result = graph.invoke({"messages": [HumanMessage(content="What is LangGraph?")]})

    assert len(result["messages"]) == 2
    assert result["messages"][-1].content == "LangGraph orchestrates stateful AI workflows."
    mock_llm.invoke.assert_called_once()