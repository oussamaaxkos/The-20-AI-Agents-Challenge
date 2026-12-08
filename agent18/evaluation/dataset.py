CASES = [
    {
        "name": "db_pool_exhaustion",
        "incident": "Customers cannot complete checkout. Investigate.",
        "root_cause_pattern": r"pool.{0,40}(exhaust|saturat)",
        "evidence_patterns": [r"100 ?/ ?100", r"45 ?%", r"timeout"],
        "max_seconds": 30,
    }
]