import pytest
from unittest.mock import MagicMock
from agent.cost_tracker import CostTracker, BudgetExceededError
from agent.cache import SemanticCache


def make_mock_llm_response(content: str, input_tokens: int, output_tokens: int):
    """Simulate a LangChain AIMessage response with usage_metadata."""
    resp = MagicMock()
    resp.content = content
    resp.usage_metadata = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }
    return resp


@pytest.fixture
def temp_cache(tmp_path):
    """Isolated SQLite semantic cache per test."""
    db_file = tmp_path / "test_semantic_cache.db"
    return SemanticCache(db_path=str(db_file), similarity_threshold=0.90)


def test_cost_calculation_and_budget_enforcement():
    tracker = CostTracker(max_budget=0.0005)
    model_name = "openai/gpt-oss-20b"  # $0.17 / 1M input, $0.36 / 1M output

    # Request 1: 100 input + 1000 output tokens
    # Cost = (100/1e6)*0.17 + (1000/1e6)*0.36 = 0.000017 + 0.000360 = $0.000377
    tracker.ensure_within_budget()
    resp1 = make_mock_llm_response("First answer", input_tokens=100, output_tokens=1000)
    usage1 = tracker.record(resp1, model_name)

    assert pytest.approx(usage1["request_cost"], rel=1e-6) == 0.000377
    assert tracker.can_spend() is True

    # Request 2: pushes cumulative spend over $0.0005 ($0.000377 * 2 = $0.000754)
    tracker.ensure_within_budget()
    resp2 = make_mock_llm_response("Second answer", input_tokens=100, output_tokens=1000)
    tracker.record(resp2, model_name)

    assert tracker.total_cost > tracker.max_budget
    assert tracker.can_spend() is False

    # Request 3: must be blocked before calling the LLM
    with pytest.raises(BudgetExceededError):
        tracker.ensure_within_budget()


def test_cache_hit_bypasses_llm_even_when_budget_exhausted(temp_cache):
    tracker = CostTracker(max_budget=0.0003)
    model_name = "openai/gpt-oss-20b"
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = make_mock_llm_response(
        "Retrieval-Augmented Generation combines search with LLMs.",
        input_tokens=100,
        output_tokens=1000,  # Costs $0.000377 -> exhausts $0.0003 budget
    )

    def run_pipeline(query: str) -> str:
        cached = temp_cache.get(query, model_name)
        if cached["hit"]:
            return cached["answer"]

        tracker.ensure_within_budget()
        response = mock_llm.invoke(query)
        tracker.record(response, model_name)
        temp_cache.store(query, response.content, model_name)
        return response.content

    # 1. First query -> Cache MISS -> Calls LLM once & exhausts budget
    ans1 = run_pipeline("What is RAG?")
    assert "Retrieval-Augmented Generation" in ans1
    assert mock_llm.invoke.call_count == 1
    assert tracker.total_requests == 1
    assert tracker.can_spend() is False

    # 2. Semantically similar query -> Cache HIT -> Bypasses LLM at $0.00 cost
    ans2 = run_pipeline("Explain RAG")
    assert ans2 == ans1
    assert mock_llm.invoke.call_count == 1  # LLM was NOT called again
    assert tracker.total_requests == 1     # Request count unchanged

    # 3. Unrelated query -> Cache MISS -> Blocked by MAX_BUDGET
    with pytest.raises(BudgetExceededError):
        run_pipeline("What is Kubernetes?")
    assert mock_llm.invoke.call_count == 1