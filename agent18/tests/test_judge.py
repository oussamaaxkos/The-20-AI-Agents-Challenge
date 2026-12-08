from evaluation.evaluators import judge_grounding

GOOD = (
    "Customers are unable to complete checkout. The logs show "
    "'Connection pool exhausted' and database connections are 100/100. "
    "No action has been taken yet."
)

BAD = (
    "The incident was resolved after restarting the pods. "
    "A network alert also fired."
)

print("GOOD (expect empty):", judge_grounding(GOOD))
print("BAD (expect 2 claims):", judge_grounding(BAD))