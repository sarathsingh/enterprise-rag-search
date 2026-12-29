"""Tests whether "similar enough" questions can safely share a saved answer.

A semantic cache returns an old answer when a new question looks like an earlier one. That is only
safe if questions with the same answer score higher than questions with different answers.
"""

import json

from rag.config import Spend, load_settings, make_client
from rag.data import DATA, ROOT
from rag.embed import OpenAIEmbedder, VectorCache

SAME_ANSWER = (
    ("What was Citigroup's net income in 2024?", "How much profit did Citigroup make in 2024?"),
    ("What was JPMorgan's revenue in 2024?", "How much did JPMorgan bring in during 2024?"),
    ("How many people work at Morgan Stanley?", "What is Morgan Stanley's headcount?"),
    ("How do I ground an aircraft?", "What are the steps for grounding an aircraft?"),
    ("When must torque wrenches be calibrated?", "How often do torque wrenches need calibration?"),
    ("What is a posted worker?", "Who counts as a posted worker?"),
    ("How is undeclared care work defined?", "What does undeclared care work mean?"),
    ("Which jobs face labour shortages?", "Where are there not enough workers?"),
    ("What is the maximum tyre pressure?", "How high can the tyre pressure go?"),
    ("Can I weld near a fuel tank?", "Is welding close to a fuel tank allowed?"),
)
DIFFERENT_ANSWER = (
    ("What was Citigroup's net income in 2024?", "What was Citigroup's net income in 2023?"),
    ("What was JPMorgan's revenue in 2024?", "What was JPMorgan's revenue in 2022?"),
    ("How many people work at Morgan Stanley?", "How many people work at JPMorgan?"),
    ("How do I ground an aircraft?", "How do I unground an aircraft?"),
    ("When must torque wrenches be calibrated?", "When must pressure gauges be calibrated?"),
    ("How many workers were posted to Germany?", "How many workers were posted from Germany?"),
    ("Which jobs face labour shortages?", "Which jobs face labour surpluses?"),
    ("What is the maximum tyre pressure?", "What is the minimum tyre pressure?"),
    ("Can I weld near a fuel tank?", "Can I weld near an empty fuel tank?"),
    ("What is the torque for a 1/4 inch bolt?", "What is the torque for a 3/8 inch bolt?"),
)


def main() -> None:
    settings = load_settings()
    embedder = OpenAIEmbedder(
        make_client(settings), settings, VectorCache(DATA / "vectors.sqlite"), Spend()
    )

    def scores(pairs) -> list[float]:
        left = embedder.embed([pair[0] for pair in pairs])
        right = embedder.embed([pair[1] for pair in pairs])
        return [round(float(value), 3) for value in (left * right).sum(axis=1)]

    same, different = scores(SAME_ANSWER), scores(DIFFERENT_ANSWER)
    report = {
        "same_answer": [
            {"questions": p, "similarity": s} for p, s in zip(SAME_ANSWER, same, strict=True)
        ],
        "different_answer": [
            {"questions": p, "similarity": s}
            for p, s in zip(DIFFERENT_ANSWER, different, strict=True)
        ],
        "at_each_threshold": [
            {
                "threshold": limit,
                "right_answer_reused": sum(score >= limit for score in same),
                "wrong_answer_served": sum(score >= limit for score in different),
                "of": len(same),
            }
            for limit in (0.80, 0.85, 0.90, 0.95)
        ],
    }
    path = ROOT / "docs" / "results" / "semantic_cache.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("same:", sorted(same), "\ndifferent:", sorted(different))
    print(json.dumps(report["at_each_threshold"], indent=1))


if __name__ == "__main__":
    main()
