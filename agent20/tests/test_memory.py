from unittest.mock import MagicMock
from langchain_core.messages import AIMessage
import app.graph.workflow as workflow_module
from app.agent.core import ResearchAgent
from app.memory import get_checkpointer


def test_memory_persists_across_turns_in_same_session(monkeypatch):
    mock_llm = MagicMock()
    mock_bound_llm = MagicMock()
    mock_bound_llm.invoke.side_effect = [
        AIMessage(content="Nice to meet you, Osama!"),
        AIMessage(content="Your name is Osama."),
    ]
    mock_llm.bind_tools.return_value = mock_bound_llm
    monkeypatch.setattr(workflow_module, "get_llm", lambda: mock_llm)

    agent = ResearchAgent(checkpointer=get_checkpointer(":memory:"))

    first_reply = agent.run("Hi, my name is Osama.", session_id="session-1")
    second_reply = agent.run("What is my name?", session_id="session-1")

    assert first_reply == "Nice to meet you, Osama!"
    assert second_reply == "Your name is Osama."

    # Verify the 2nd LLM call received the full conversation history (System + 3 messages)
    second_call_messages = mock_bound_llm.invoke.call_args_list[1][0][0]
    assert len(second_call_messages) == 4

    history = agent.get_history("session-1")
    assert len(history) == 4


def test_memory_isolates_different_sessions(monkeypatch):
    mock_llm = MagicMock()
    mock_bound_llm = MagicMock()
    mock_bound_llm.invoke.side_effect = [
        AIMessage(content="Saved secret."),
        AIMessage(content="I don't know any secret."),
    ]
    mock_llm.bind_tools.return_value = mock_bound_llm
    monkeypatch.setattr(workflow_module, "get_llm", lambda: mock_llm)

    agent = ResearchAgent(checkpointer=get_checkpointer(":memory:"))
    agent.run("The secret code is 999.", session_id="user-A")
    agent.run("What is the secret code?", session_id="user-B")

    # user-B's call should only see SystemMessage + user-B's single HumanMessage
    user_b_messages = mock_bound_llm.invoke.call_args_list[1][0][0]
    assert len(user_b_messages) == 2