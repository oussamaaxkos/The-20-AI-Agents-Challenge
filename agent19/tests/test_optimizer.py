
from agent.optimizer import TokenOptimizer


def test_simple_token_limit():
    optimizer = TokenOptimizer()

    result = optimizer.optimize(
        "What is Python?",
        "SIMPLE"
    )

    assert result.max_output_tokens == 5120


def test_complex_token_limit():
    optimizer = TokenOptimizer()

    result = optimizer.optimize(
        "Design a multi-agent architecture",
        "COMPLEX"
    )

    assert result.max_output_tokens == 7168

def test_whitespace_optimization():
    optimizer = TokenOptimizer()

    result = optimizer.optimize(
        "  Explain    RAG   architecture  ",
        "SIMPLE"
    )

    assert result.prompt == "Explain RAG architecture"
    assert result.optimized_characters < result.original_characters