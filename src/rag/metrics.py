"""Search quality, measured on pages because that is what people marked as correct."""

import math
import statistics
from collections.abc import Callable

from .data import Question
from .index import Hit


def ranked_pages(hits: list[Hit]) -> list[tuple[str, int]]:
    """Several passages can come from one page; the page counts once, at its best position."""
    return list(dict.fromkeys((hit.passage.document, hit.passage.page) for hit in hits))


def score(question: Question, pages: list[tuple[str, int]]) -> dict[str, float]:
    marks = [question.pages.get(page, 0) for page in pages]
    first = next((rank for rank, mark in enumerate(marks[:10], start=1) if mark), None)
    gain = sum((2**mark - 1) / math.log2(rank + 1) for rank, mark in enumerate(marks[:10], 1))
    ideal = sorted(question.pages.values(), reverse=True)[:10]
    best = sum((2**mark - 1) / math.log2(rank + 1) for rank, mark in enumerate(ideal, 1))
    return {
        "hit@5": float(any(marks[:5])),
        # Some questions have more than five correct pages, so the most five can find is five.
        "recall@5": sum(1 for mark in marks[:5] if mark) / min(len(question.pages), 5),
        "mrr@10": 1 / first if first else 0.0,
        "ndcg@10": gain / best,
    }


def average(rows: list[dict[str, float]]) -> dict[str, float]:
    return {name: round(statistics.mean(row[name] for row in rows), 3) for name in rows[0]}


def evaluate(questions: list[Question], search: Callable[[Question], list[Hit]]) -> dict:
    rows = [score(question, ranked_pages(search(question))) for question in questions]
    result = {"questions": len(questions), **average(rows)}
    for kind in ("text", "table", "picture"):
        part = [row["hit@5"] for row, q in zip(rows, questions, strict=True) if q.visual == kind]
        if part:
            result[f"hit@5 {kind}"] = round(statistics.mean(part), 3)
    result["rows"] = rows
    return result


def paired_range(before: list[float], after: list[float], rounds: int = 2000) -> tuple:
    """The 95% range for the average change, by resampling the same questions."""
    import numpy as np

    change = np.array(after) - np.array(before)
    draws = np.random.default_rng(0).integers(0, len(change), (rounds, len(change)))
    low, high = np.percentile(change[draws].mean(axis=1), [2.5, 97.5])
    return round(float(change.mean()), 3), round(float(low), 3), round(float(high), 3)
