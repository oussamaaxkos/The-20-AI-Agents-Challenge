import os
from dotenv import load_dotenv

load_dotenv()

# Current Groq pricing per 1,000,000 tokens (USD)
MODEL_PRICING_PER_1M = {
    "openai/gpt-oss-20b": {
        "input": 0.17,
        "output": 0.36,
    },
    "openai/gpt-oss-120b": {
        "input": 0.33,
        "output": 0.71,
    },
}


class BudgetExceededError(Exception):
    """Raised when cumulative LLM spend reaches or exceeds MAX_BUDGET."""
    pass


class CostTracker:

    def __init__(self, max_budget=None, pricing=None):
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_requests = 0
        self.total_cost = 0.0

        env_budget = os.getenv("MAX_BUDGET", "0.10")
        self.max_budget = float(max_budget) if max_budget is not None else float(env_budget)
        self.pricing = pricing or MODEL_PRICING_PER_1M

    @property
    def remaining_budget(self):
        return max(0.0, self.max_budget - self.total_cost)

    def can_spend(self):
        return self.total_cost < self.max_budget

    def ensure_within_budget(self):
        """Call BEFORE making a paid LLM API request."""
        if not self.can_spend():
            raise BudgetExceededError(
                f"Budget exhausted: spent ${self.total_cost:.6f} of ${self.max_budget:.6f} limit."
            )

    def calculate_cost(self, model_name, input_tokens, output_tokens):
        rates = self.pricing.get(model_name)
        if not rates:
            raise ValueError(f"Unknown model pricing for: {model_name}")

        input_cost = (input_tokens / 1_000_000) * rates["input"]
        output_cost = (output_tokens / 1_000_000) * rates["output"]
        return input_cost + output_cost

    def extract_usage(self, response):
        # LangChain standard usage metadata
        usage = getattr(response, "usage_metadata", None)

        if usage:
            return {
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
            }

        metadata = getattr(response, "response_metadata", {})
        usage = metadata.get("token_usage", {})
        return {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        }

    def record(self, response, model_name="openai/gpt-oss-20b"):
        usage = self.extract_usage(response)

        input_tokens = usage["input_tokens"]
        output_tokens = usage["output_tokens"]
        request_cost = self.calculate_cost(model_name, input_tokens, output_tokens)

        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_cost += request_cost
        self.total_requests += 1

        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "request_cost": request_cost,
            "total_cost": self.total_cost,
            "remaining_budget": self.remaining_budget,
        }

    def report(self):
        return {
            "requests": self.total_requests,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "total_cost_usd": round(self.total_cost, 6),
            "max_budget_usd": round(self.max_budget, 6),
            "remaining_budget_usd": round(self.remaining_budget, 6),
        }