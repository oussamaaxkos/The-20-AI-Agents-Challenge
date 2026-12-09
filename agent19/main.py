
from agent.router import ModelRouter


def main():

    router = ModelRouter()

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

        try:
            response = model.invoke(query)
            print(response.content)

        except Exception as e:
            print("Execution error:", e)

        print("\n" + "=" * 50 + "\n")


if __name__ == "__main__":
    main()