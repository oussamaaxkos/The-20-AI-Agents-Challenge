
from agent.router import TaskComplexityAnalyzer


def test_simple_question():
    analyzer = TaskComplexityAnalyzer()

    decision = analyzer.analyze(
        "What is Python?"
    )

    assert decision.complexity == "SIMPLE"
    assert decision.model_name == "CHEAP_MODEL"


def test_complex_question():
    analyzer = TaskComplexityAnalyzer()

    decision = analyzer.analyze(
        "Design a multi-agent RAG architecture "
        "with distributed orchestration"
    )

    assert decision.complexity == "COMPLEX"
    assert decision.model_name == "POWERFUL_MODEL"


def test_medium_question():
    analyzer = TaskComplexityAnalyzer()

    decision = analyzer.analyze(
        "Explain REST APIs"
    )

    assert decision.complexity == "SIMPLE"


if __name__ == "__main__":
    print("Running router tests...")
