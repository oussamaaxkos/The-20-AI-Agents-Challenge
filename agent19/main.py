
from agent.router import ModelRouter
from agent.optimizer import TokenOptimizer
from agent.cost_tracker import CostTracker


def main():

    router = ModelRouter()
    optimizer = TokenOptimizer()
    tracker = CostTracker()

    print("=== Agent 19: Cost-Optimized Agent ===")
    print("Type 'exit' to stop.\n")

    while True:

        query = input("You: ")

        if query.lower() == "exit":
            break

        model, decision = router.route(query)

        print("\n--- Routing Decision ---")
        print("Complexity:", decision.complexity)
        print("Score:", decision.score)
        print("Selected:", decision.model_name)
        print("Reasons:", decision.reasons)

        print("\n--- Agent Response ---")

        optimized = optimizer.optimize(
            query,
            decision.complexity
        )

        optimized_model = model.bind(
            max_tokens=optimized.max_output_tokens
        )

        print("\n--- Routing Decision ---")
        print("Complexity", decision.complexity)
        print("Score:", decision.score)
        print("Selected:", decision.model_name)
        print("Reasons:", decision.reasons)

        print("\n--- Token Optimization ---")
        print("Original characters:", optimized.original_characters)
        print("Optimized characters:", optimized.optimized_chracters)
        print("Max output tokens:", optimized.max_output_tokens)

        # 4. Execute

        try:
            response = optimized_model.invoke(
                optimized.prompt
            )
            print("\n --- Agent Response ---")
            print(response.content)

            # Track actual usage

            usage = tracker.record(response)

            print("\n --- Request Usage ---")
            print("Input tokens:", usage["Input_tokens"])
            print("Output tokens:", usage["output_tokens"])
            print("Total tokens:",usage["input_tokens"]+usage["output_tokens"])

        except Exception as e:
            print("Execution error:", e)

        print("\n--- Cumulative Usage ---")
        print(tracker.report())

        print("\n"+"="*50+"\n")

if __name__ == "__main__":
    main()