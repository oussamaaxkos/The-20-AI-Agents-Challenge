
from dataclasses import dataclass

from models.llm_factory import (
    get_cheap_model,
    get_powerful_model
)


@dataclass
class RoutingDecision:
    complexity: str
    score: int
    model_name: str
    reasons: list[str]


class TaskComplexityAnalyzer:

    COMPLEX_KEYWORDS = [
        "architecture",
        "multi-agent",
        "rag",
        "graphrag",
        "optimization",
        "distributed",
        "implementation",
        "design",
        "debug",
        "security",
        "pipeline",
        "orchestration",
        "compare",
        "evaluate",
        "analyze"
    ]

    COMPLEX_PHRASES = [
        "step by step",
        "trade-off",
        "trade off",
        "end to end",
        "from scratch",
        "pros and cons"
    ]

    def analyze(self, query: str) -> RoutingDecision:

        text = query.lower()
        score = 0
        reasons = []

        # 1. Request length
        if len(query.split()) > 40:
            score += 1
            reasons.append("Long request")

        # 2. Advanced keywords
        matched_keywords = [
            word for word in self.COMPLEX_KEYWORDS
            if word in text
        ]

        if len(matched_keywords) >= 2:
            score += 2
            reasons.append(
                f"Advanced topics: {matched_keywords}"
            )
        elif len(matched_keywords) == 1:
            score += 1
            reasons.append(
                f"Technical topic: {matched_keywords[0]}"
            )

        # 3. Complex phrases
        matched_phrases = [
            phrase for phrase in self.COMPLEX_PHRASES
            if phrase in text
        ]

        if matched_keywords:
            keyword_score = min(len(matched_keywords), 3)
            score += keyword_score

            reasons.append(
                f"Advanced topics: {matched_keywords}"
            )

        # 4. Multiple requested actions
        action_words = [
            "and", "then", "also", "additionally"
        ]

        action_count = sum(
            text.count(word) for word in action_words
        )

        if action_count >= 3:
            score += 1
            reasons.append("Multiple requested actions")

        # 5. Routing decision
        if score >= 3:
            return RoutingDecision(
                complexity="COMPLEX",
                score=score,
                model_name="POWERFUL_MODEL",
                reasons=reasons
            )

        return RoutingDecision(
            complexity="SIMPLE",
            score=score,
            model_name="CHEAP_MODEL",
            reasons=reasons
        )


class ModelRouter:

    def __init__(self):
        self.analyzer = TaskComplexityAnalyzer()

        self.models = {
            "CHEAP_MODEL": get_cheap_model(),
            "POWERFUL_MODEL": get_powerful_model()
        }

    def route(self, query: str):

        decision = self.analyzer.analyze(query)

        selected_model = self.models[
            decision.model_name
        ]

        return selected_model, decision
