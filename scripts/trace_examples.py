"""Records what happens inside the system for the example questions used in the README."""

import json

from qdrant_client import QdrantClient

from rag.access import USERS, User, everyone_allowed
from rag.answer import Writer
from rag.config import Spend, load_settings, make_client
from rag.data import DATA, PARSED, ROOT, documents, questions
from rag.embed import OpenAIEmbedder, VectorCache, tokens
from rag.index import Hit, SearchIndex
from rag.passages import passages
from rag.rerank import ModelReranker
from rag.service import RagService

KEYWORDS = "What was the topic for the Annual Stakeholder Conference held in November 2024?"
RANKING = "Does the AFTF technical manual prohibit substitutions for ignition cables?"
PERMISSION = "What was net income in 2024?"
TABLE = ("annual_report_on_intra-eu_labour_mobility-KE0125029ENN", 178)


def describe(hits: list[Hit], right: set) -> list[dict]:
    return [
        {
            "document": hit.passage.document,
            "title": hit.passage.title,
            "page": hit.passage.page + 1,
            "kind": hit.passage.kind,
            "score": round(hit.score, 4),
            "right_page": (hit.passage.document, hit.passage.page) in right,
            "text": " ".join(hit.passage.text.split())[:400],
        }
        for hit in hits
    ]


def main() -> None:
    settings, spend = load_settings(), Spend()
    client = make_client(settings)
    embedder = OpenAIEmbedder(client, settings, VectorCache(DATA / "vectors.sqlite"), spend)
    index = SearchIndex(QdrantClient(settings.qdrant_url), "pictures", embedder)
    known = {question.text: set(question.pages) for question in questions()}
    report = {}

    document, page = TABLE
    plain = json.loads((PARSED / document / "plain.json").read_text(encoding="utf-8"))[page]
    source = next(item for item in documents() if item.id == document)
    report["table"] = {
        "document": document,
        "page": page + 1,
        "plain_text": [line for line in plain.splitlines() if line[:3] in ("DK ", "EE ")],
        "layout": [
            line
            for passage in passages(source, "layout")
            if passage.page == page and passage.kind == "table"
            for line in passage.text.splitlines()
            if line.startswith(("| | Nat", "| DK", "| EE"))
        ],
    }

    report["keywords"] = {"question": KEYWORDS, "tokens": tokens(KEYWORDS)}
    for mode in ("meaning", "words", "both"):
        hits = index.search(KEYWORDS, None, 50, mode)
        rows = describe(hits, known[KEYWORDS])
        first = next((n for n, row in enumerate(rows, 1) if row["right_page"]), None)
        report["keywords"][mode] = {"first_right": first, "top": rows[:5]}

    report["code"] = {
        mode: describe(index.search("AN-124", None, 3, mode), set())
        for mode in ("meaning", "words")
    }

    everyone = User(
        "All", "test", tuple({g for groups in everyone_allowed().values() for g in groups})
    )
    before = index.search(RANKING, list(everyone.groups), 30)
    service = RagService(
        index,
        Writer(client, settings.model, spend),
        ModelReranker(client, settings.model, spend),
        candidates=30,
        keep=6,
    )
    start = {name: list(used) for name, used in spend.tokens.items()}
    result = service.ask(RANKING, everyone)
    used = {
        name: [now - then for now, then in zip(count, start.get(name, [0, 0]), strict=True)]
        for name, count in spend.tokens.items()
    }
    was = {hit.passage.id: n for n, hit in enumerate(before, 1)}
    after = describe(result.hits, known[RANKING])
    for row, hit in zip(after, result.hits, strict=True):
        row["was"] = was.get(hit.passage.id)
    report["ranking"] = {
        "question": RANKING,
        "before": describe(before, known[RANKING]),
        "after": after,
        "answer": result.answer.text,
        "sources": [
            {"title": s.passage.title, "page": s.passage.page + 1, "quotes": s.quotes}
            for s in result.answer.sources
        ],
        "seconds": {name: round(value, 2) for name, value in result.seconds.items()},
        "tokens": used,
    }

    allowed, chen = everyone_allowed(), USERS["chen"]
    everything = index.search(PERMISSION, None, 5)
    report["permission"] = {
        "question": PERMISSION,
        "person": chen.name,
        "no_check": describe(everything, set()),
        "after_search": describe(
            [h for h in everything if set(chen.groups) & set(allowed[h.passage.document])], set()
        ),
        "inside_search": describe(index.search(PERMISSION, list(chen.groups), 5), set()),
    }
    path = ROOT / "docs" / "results" / "examples.json"
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({**report, "ranking": {**report["ranking"], "before": []}}, indent=1)[:9000])
    for n, row in enumerate(report["ranking"]["before"], 1):
        print(n, row["score"], row["right_page"], row["title"][:30], row["page"], row["text"][:90])


if __name__ == "__main__":
    main()
