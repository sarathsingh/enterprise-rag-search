"""Tests permissions, updates and cache safety on the real index.

Each finance question is asked by all four bank analysts. Only one bank's files are open to each,
so most searches have forbidden passages among the best matches.
"""

import json
import statistics
import time

from qdrant_client import QdrantClient

from rag.access import BANKS, USERS, everyone_allowed
from rag.config import Spend, load_settings, make_client
from rag.data import DATA, ROOT, documents, questions
from rag.embed import OpenAIEmbedder, VectorCache
from rag.index import SearchIndex
from rag.passages import passages

INDEX = "pictures"
KEEP = 5
ANALYSTS = ("bella", "chen", "jaya", "miguel")


def permissions(index: SearchIndex) -> dict:
    allowed = everyone_allowed()
    asked = [question for question in questions() if question.group == "finance"]
    vectors = index.embedder.embed([question.text for question in asked], index.size)
    results = {
        name: {"searches_with_a_leak": 0, "passages_left": [], "nothing_left": 0, "answer_kept": 0}
        for name in ("no_filter", "filter_after_search", "filter_before_search")
    }
    searches = can_answer = 0
    for question, vector in zip(asked, vectors, strict=True):
        everything = index.search(question.text, None, KEEP, vector=vector)
        for name in ANALYSTS:
            groups = set(USERS[name].groups)
            own = {page for page in question.pages if groups & set(allowed[page[0]])}
            searches += 1
            can_answer += bool(own)
            found = {
                "no_filter": everything,
                "filter_after_search": [
                    hit for hit in everything if groups & set(allowed[hit.passage.document])
                ],
                "filter_before_search": index.search(
                    question.text, list(groups), KEEP, vector=vector
                ),
            }
            for method, hits in found.items():
                row = results[method]
                row["searches_with_a_leak"] += any(
                    not groups & set(allowed[hit.passage.document]) for hit in hits
                )
                row["passages_left"].append(len(hits))
                row["nothing_left"] += not hits
                row["answer_kept"] += any(
                    (hit.passage.document, hit.passage.page) in own for hit in hits
                )
    for row in results.values():
        row["passages_left"] = round(statistics.mean(row["passages_left"]), 2)
    return {"searches": searches, "searches_with_an_answer_in_reach": can_answer, **results}


def revocation(index: SearchIndex) -> dict:
    """Takes a bank's file away from its analyst and checks that it really is gone."""
    document, user = "citigroup_2024", USERS["chen"]
    question = "What was Citigroup's net income in 2024?"
    before = len(index.search(question, list(user.groups), KEEP))
    started = time.perf_counter()
    index.set_readers(document, [])
    seconds = time.perf_counter() - started
    after = len(index.search(question, list(user.groups), KEEP))
    index.set_readers(document, [BANKS[document]])
    restored = len(index.search(question, list(user.groups), KEEP))
    return {
        "passages_before": before,
        "passages_after": after,
        "passages_after_restoring": restored,
        "seconds_to_take_effect": round(seconds, 3),
    }


def update(index: SearchIndex) -> dict:
    """Edits one passage in a long report and compares that with rebuilding the document."""
    document = next(d for d in documents() if d.id == "citigroup_2024")
    old = passages(document, INDEX)
    position = next(i for i, p in enumerate(old) if p.kind == "text" and p.page > 300)
    marker = "The travel desk code for the revised policy is ZEBRA-7741."
    changed = [*old]
    changed[position] = type(old[position])(
        **{**old[position].__dict__, "text": f"{old[position].text} {marker}"}
    )
    readers = [BANKS[document.id]]
    index.embedder.new = 0
    started = time.perf_counter()
    counts = index.update(document.id, changed, readers)
    seconds = time.perf_counter() - started
    embedded = index.embedder.new
    top = index.search("travel desk code ZEBRA-7741", readers, 1)
    visible = bool(top) and marker in top[0].passage.text
    index.update(document.id, old, readers)
    gone = not any(marker in hit.passage.text for hit in index.search("ZEBRA-7741", readers, KEEP))
    return {
        "passages_in_document": len(old),
        **counts,
        "sent_to_embedding_model": embedded,
        "seconds": round(seconds, 2),
        "new_text_found_at_once": visible,
        "old_text_gone_after_reverting": gone,
    }


def main() -> None:
    settings = load_settings()
    embedder = OpenAIEmbedder(
        make_client(settings), settings, VectorCache(DATA / "vectors.sqlite"), Spend()
    )
    index = SearchIndex(QdrantClient(settings.qdrant_url, timeout=120), INDEX, embedder)
    report = {
        "permissions": permissions(index),
        "revocation": revocation(index),
        "update": update(index),
    }
    print(json.dumps(report, indent=2))
    path = ROOT / "docs" / "results" / "access.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
