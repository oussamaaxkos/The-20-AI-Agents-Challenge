from dotenv import load_dotenv
import os

from agent import agent

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY is missing from .env")


from dotenv import load_dotenv
import os

from agent import agent


load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY is missing from .env")


def main():

    print("=== Agent 17: Secure AI Agent ===")

    while True:

        user_input = input("\nYou: ")

        if user_input.lower() in ["exit", "quit"]:
            break

        result = agent.invoke({
            "user_input": user_input,
            "is_valid": False,
            "security_reason": "",
            "response": "",
        })

        print("\nAgent:", result["response"])


if __name__ == "__main__":
    main()