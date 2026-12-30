"""Measures search quality one change at a time.

--split tune   the half of the questions used to choose settings
--split final  the other half, kept aside for the published numbers
"""

import argparse
import json
import re
import statistics
import time
from collections import defaultdict

import numpy as np
from qdrant_client import QdrantClient

from rag.config import Spend, load_settings, make_client
from rag.data import DATA, PARSED, ROOT, documents, questions
from rag.embed import LocalEmbedder, OpenAIEmbedder, VectorCache, shorten
from rag.index import Hit, SearchIndex
from rag.metrics import evaluate, paired_range, ranked_pages
from rag.passages import passages
from rag.rerank import LocalReranker, ModelReranker

STAGES = (
    # name, index, search mode, reranker
    ("Basic RAG", "fixed", "meaning", None),
    ("+ layout-aware reading", "layout", "meaning", None),
    ("+ keyword search", "layout", "both", None),
    ("+ pictures described", "pictures", "both", None),
    ("+ local reranker", "pictures", "both", "local"),
    ("+ LLM reranker instead", "pictures", "both", "llm"),
)
CANDIDATES = 30


def ladder(split: str, client, embedder, settings) -> list[dict]:
    asked = [q for q in questions() if q.held_out == (split == "final")]
    vectors = dict(zip([q.id for q in asked], embedder.embed([q.text for q in asked]), strict=True))
    report, spend = [], Spend()
    rerankers = {
        None: None,
        "local": LocalReranker(),
        "llm": ModelReranker(make_client(settings), settings.model, spend),
    }
    previous = None
    for name, method, mode, reranker in STAGES:
        index, times = SearchIndex(client, method, embedder), []
        before = spend.total

        def search(question, index=index, mode=mode, reranker=reranker, times=times):
            started = time.perf_counter()
            hits = index.search(
                question.text, None, CANDIDATES, mode, vectors[question.id], pool=50
            )
            if rerankers[reranker]:
                hits = rerankers[reranker].rerank(question.text, hits, 20)
            times.append(time.perf_counter() - started)
            return hits

        result = evaluate(asked, search)
        rows = [row["ndcg@10"] for row in result.pop("rows")]
        change = paired_range(previous, rows) if previous else None
        # The LLM reranker is an alternative to the local one, so both compare with the step before.
        if reranker is None:
            previous = rows
        stage = {
            "stage": name,
            **result,
            "ndcg_change_vs_previous": change,
            "p50_ms": round(statistics.median(times) * 1000),
            "p95_ms": round(float(np.percentile(times, 95)) * 1000),
            "usd_per_1000": round((spend.total - before) / len(asked) * 1000, 3),
        }
        report.append(stage)
        print(json.dumps(stage), flush=True)
    return report


def codes(client, embedder) -> dict:
    """Searches for exact codes, such as MIL-PRF-5606. The right pages are those that contain it."""
    where = defaultdict(set)
    pattern = re.compile(
        r"\b(?:[A-Z]{2,5}-){1,2}[A-Z]*\d{3,6}[A-Z]?\b|\b\d[A-Z]\d[A-Z]\d-\d+-\d+\b"
    )
    for document in documents():
        if document.group != "maintenance":
            continue
        for page, text in enumerate(
            json.loads((PARSED / document.id / "plain.json").read_text(encoding="utf-8"))
        ):
            for code in pattern.findall(text):
                where[code].add((document.id, page))
    chosen = sorted(code for code, pages in where.items() if len(pages) <= 3)[:100]
    vectors = embedder.embed(chosen)
    index = SearchIndex(client, "pictures", embedder)
    report = {"codes": len(chosen), "examples": chosen[:5]}
    for mode in ("meaning", "words", "both"):
        found = 0
        for code, vector in zip(chosen, vectors, strict=True):
            hits = index.search(code, None, 20, mode, vector)
            found += bool(set(ranked_pages(hits)[:5]) & where[code])
        report[f"found_in_top_5_{mode}"] = found
    # The same three modes on ordinary questions, because codes are only part of the job.
    asked = [question for question in questions() if not question.held_out]
    wanted = dict(zip([q.id for q in asked], embedder.embed([q.text for q in asked]), strict=True))
    report["ordinary_questions"] = len(asked)
    for mode in ("meaning", "words", "both"):
        result = evaluate(
            asked, lambda q, mode=mode: index.search(q.text, None, 30, mode, wanted[q.id])
        )
        report[f"ordinary_hit@5_{mode}"] = result["hit@5"]
        report[f"ordinary_ndcg@10_{mode}"] = result["ndcg@10"]
    print(json.dumps(report), flush=True)
    return report


def embeddings(embedder) -> list[dict]:
    """Compares embedding models and sizes with an exact scan, so only the vectors differ."""
    found = [passage for document in documents() for passage in passages(document, "pictures")]
    texts = [passage.searchable() for passage in found]
    asked = [question for question in questions() if not question.held_out]
    wanted = [question.text for question in asked]
    large = (embedder.embed(texts, 1536), embedder.embed(wanted, 1536))
    local = LocalEmbedder()
    started = time.perf_counter()
    small = (local.embed(texts), local.embed(wanted, query=True))
    local_seconds = time.perf_counter() - started
    report = []
    for name, (documents_, queries), size in (
        ("OpenAI small, 1536", large, 1536),
        ("OpenAI small, 512", large, 512),
        ("OpenAI small, 256", large, 256),
        ("Local bge-small, 384", small, 384),
    ):
        vectors, asking = shorten(documents_, size), shorten(queries, size)
        order = {
            question.id: np.argsort(-(vectors @ query))[:30]
            for question, query in zip(asked, asking, strict=True)
        }
        result = evaluate(asked, lambda q, order=order: [Hit(found[i], 0.0) for i in order[q.id]])
        result.pop("rows")
        row = {"model": name, **result, "index_mb": round(len(found) * size * 4 / 1e6, 1)}
        report.append(row)
        print(json.dumps(row), flush=True)
    report[-1]["seconds_to_embed_everything"] = round(local_seconds)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("tune", "final"), default="tune")
    parser.add_argument("--only", choices=("ladder", "codes", "embeddings"))
    args = parser.parse_args()
    settings = load_settings()
    embedder = OpenAIEmbedder(
        make_client(settings), settings, VectorCache(DATA / "vectors.sqlite"), Spend()
    )
    client = QdrantClient(settings.qdrant_url, timeout=120)
    parts = {
        "ladder": lambda: ladder(args.split, client, embedder, settings),
        "codes": lambda: codes(client, embedder),
        "embeddings": lambda: embeddings(embedder),
    }
    folder = ROOT / "docs" / "results"
    folder.mkdir(parents=True, exist_ok=True)
    for name in [args.only] if args.only else parts:
        suffix = f"_{args.split}" if name == "ladder" else ""
        result = parts[name]()
        (folder / f"search_{name}{suffix}.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
