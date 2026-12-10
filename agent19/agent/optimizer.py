import re
from dataclasses import dataclass

@dataclass
class OptimizationResult:
    prompt: str
    max_output_tokens: int
    original_characters: int
    optimized_characters: int

class TokenOptimizer:

    SIMPLE_MAX_TOKENS = 1024 * 5
    COMPLEX_MAX_TOKENS = 1024 * 7 

    def optimize(self, query: str, complexity: str):
        
        optimized_prompt = re.sub(r"[ \t]+", " ", query).strip()

        optimized_prompt = re.sub(
            r"\n{3,}",
            "\n\n",
            optimized_prompt
        )

        if complexity == "COMPLEX":
            max_tokens = self.COMPLEX_MAX_TOKENS
        else:
            max_tokens = self.SIMPLE_MAX_TOKENS

        return OptimizationResult(
            prompt=optimized_prompt,
            max_output_tokens=max_tokens,
            original_characters=len(query),
            optimized_characters=len(optimized_prompt)
        )

