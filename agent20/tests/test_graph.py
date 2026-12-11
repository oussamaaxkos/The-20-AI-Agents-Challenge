from unittest.mock import MagicMock
from langchain_core.messages import AIMessage, HumanMessage
import app.graph.workflow as workflow_module
from app.graph.workflow import build_graph
from app.memory import get_checkpointer


def test_graph_direct_response(monkeypatch):
    mock_llm = MagicMock()
    mock_bound_llm = MagicMock()
    mock_bound_llm.invoke.return_value = AIMessage(
        content="LangGraph orchestrates stateful AI workflows."
    )
    mock_llm.bind_tools.return_value = mock_bound_llm
    monkeypatch.setattr(workflow_module, "get_llm", lambda: mock_llm)

    graph = build_graph(checkpointer=get_checkpointer(":memory:"))
    config = {"configurable": {"thread_id": "test-direct"}}
    result = graph.invoke(
        {"messages": [HumanMessage(content="What is LangGraph?")]},
        config=config,
    )

    assert len(result["messages"]) == 2
    assert result["messages"][-1].content == "LangGraph orchestrates stateful AI workflows."
    mock_bound_llm.invoke.assert_called_once()


def test_graph_tool_call_loop(monkeypatch):
    mock_llm = MagicMock()
    mock_bound_llm = MagicMock()

    # Turn 1: LLM requests calculate_expression tool
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "calculate_expression",
                "args": {"expression": "6 * 7"},
                "id": "call_123",
                "type": "tool_call",
            }
        ],
    )
    # Turn 2: LLM reads ToolMessage ("42.0") and produces final answer
    final_msg = AIMessage(content="6 multiplied by 7 is 42.")

    mock_bound_llm.invoke.side_effect = [tool_call_msg, final_msg]
    mock_llm.bind_tools.return_value = mock_bound_llm
    monkeypatch.setattr(workflow_module, "get_llm", lambda: mock_llm)

    graph = build_graph(checkpointer=get_checkpointer(":memory:"))
    config = {"configurable": {"thread_id": "test-tool-loop"}}
    result = graph.invoke(
        {"messages": [HumanMessage(content="What is 6 * 7?")]},
        config=config,
    )

    assert result["messages"][-1].content == "6 multiplied by 7 is 42."
    assert mock_bound_llm.invoke.call_count == 2