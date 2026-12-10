class CostTracker:

    def __init__(self):
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_requests = 0

    def extract_usage(self, response):

        # LangChain standard usages metadata
        usage = getattr(
            response,
            "usage_metadata",
            None
        )

        if usage:
            return {
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0)
            }

        metadata = getattr(
            response,
            "response_metadata",
            {}
        )

        usage = metadata.get("token_usage", {})
        return {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0)
        }

    def record(self, response):

        usage = self.extract_usage(response)

        input_tokens = usage["input_tokens"]
        output_tokens = usage["output_tokens"]

        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens

        self.total_requests += 1

        return usage

    def report(self):
        return {
            "requests": self.total_requests,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "total_tokens":(
                self.total_input_tokens + self.total_output_tokens
            )
        }