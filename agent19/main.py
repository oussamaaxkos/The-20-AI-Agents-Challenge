from agent.router import ModelRouter
from agent.optimizer import TokenOptimizer
from agent.cost_tracker import CostTracker, BudgetExceededError
from agent.cache import SemanticCache


def main():

    router = ModelRouter()
    optimizer = TokenOptimizer()
    tracker = CostTracker()
    cache = SemanticCache()

    print("=== Agent 19: Cost-Optimized Agent ===")
    print(f"Max Budget: ${tracker.max_budget:.6f}")
    print("Type 'exit' to stop.\n")

    while True:

        query = input("You: ")

        if query.lower() == "exit":
            break

        try:
            model, decision = router.route(query)

            print("\n--- Routing Decision ---")
            print("Complexity:", decision.complexity)
            print("Score:", decision.score)
            print("Selected:", decision.model_name)
            print("Reasons:", decision.reasons)

            # 2. Check semantic cache (Cache HIT costs $0.00, allowed even if budget is 0)
            cached = cache.get(
                query,
                decision.model_name
            )

            if cached["hit"]:

                print("\n--- Semantic Cache ---")
                print("Cache HIT!")
                print("Similarity:", round(cached["similarity"], 4))

                print("\n--- Agent Response ---")
                print(cached["answer"])

            else:

                print("\n--- Semantic Cache ---")
                print("Cache MISS!")
                print("Similarity:", round(cached["similarity"], 4))

                # Enforce MAX_BUDGET before making a paid LLM call
                tracker.ensure_within_budget()

                # 3. Optimize prompt
                optimized = optimizer.optimize(
                    query,
                    decision.complexity
                )

                print("\n--- Token Optimization ---")
                print("Original characters:", optimized.original_characters)
                print("Optimized characters:", optimized.optimized_characters)
                print("Max output tokens:", optimized.max_output_tokens)

                # 4. Execute LLM
                optimized_model = model.bind(
                    max_tokens=optimized.max_output_tokens
                )

                response = optimized_model.invoke(
                    optimized.prompt
                )

                answer = response.content

                print("\n--- Agent Response ---")
                print(answer)

                # 5. Track actual usage and USD cost
                usage = tracker.record(response, decision.model_name)

                print("\n--- Request Usage ---")
                print("Input tokens:", usage["input_tokens"])
                print("Output tokens:", usage["output_tokens"])
                print(
                    "Total tokens:",
                    usage["input_tokens"] + usage["output_tokens"]
                )
                print(f"Request cost: ${usage['request_cost']:.6f}")
                print(f"Remaining budget: ${usage['remaining_budget']:.6f}")

                # 6. Store answer in cache
                cache.store(
                    query,
                    answer,
                    decision.model_name
                )

                print("\nAnswer stored in semantic cache.")

        except BudgetExceededError as e:
            print(f"\n--- Budget Limit Reached ---\n{e}")

        except Exception as e:
            print("Execution error:", e)

        print("\n--- Cumulative Usage ---")
        print(tracker.report())

        print("\n" + "=" * 50 + "\n")


if __name__ == "__main__":
    main()