"""Print the Policy Gate v2 design matrix.

This script is documentation-as-code: it makes the branch self-contained and
gives a quick terminal summary without calling any LLM or touching Mongo.
"""

from __future__ import annotations


ROWS = [
    {
        "scheme": "A Rule First + LLM Review",
        "aaai": "high",
        "return": "medium",
        "overfit": "low",
        "explain": "high",
        "cost": "low",
        "main": "yes",
        "note": "Only gray-zone rules call LLM; best paper main model.",
    },
    {
        "scheme": "B Rule + LLM Parallel Fusion",
        "aaai": "medium-high",
        "return": "high",
        "overfit": "high",
        "explain": "medium",
        "cost": "high",
        "main": "no",
        "note": "Likely best in-sample but weight tuning is fragile.",
    },
    {
        "scheme": "C Rule Hard + LLM Soft Adjustment",
        "aaai": "high",
        "return": "medium-high",
        "overfit": "medium",
        "explain": "medium-high",
        "cost": "medium",
        "main": "backup",
        "note": "Good compromise; LLM changes memory-write strength.",
    },
    {
        "scheme": "D Policy Contribution Attribution",
        "aaai": "very-high",
        "return": "unknown-medium",
        "overfit": "medium-high",
        "explain": "high",
        "cost": "medium-high",
        "main": "yes-with-A",
        "note": "Most novel AI angle: attribution, not price prediction.",
    },
]


def main() -> int:
    print("Policy Gate v2 design matrix")
    print(f"{'scheme':<38} {'AAAI':<12} {'return':<14} {'overfit':<12} {'explain':<12} {'cost':<10} {'main':<10}")
    for row in ROWS:
        print(
            f"{row['scheme']:<38} {row['aaai']:<12} {row['return']:<14} "
            f"{row['overfit']:<12} {row['explain']:<12} {row['cost']:<10} {row['main']:<10}"
        )
        print(f"  - {row['note']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

