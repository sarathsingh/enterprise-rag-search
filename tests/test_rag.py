"""These tests use an in-memory search database and fake models: no key, no downloads, no cost."""

from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client import QdrantClient

from rag.access import User
from rag.answer import Answer, Draft, Evidence, Writer
from rag.data import Document, Question
from rag.embed import shorten, sparse_query, tokens
from rag.index import Hit, SearchIndex
from rag.metrics import score
from rag.passages import Passage, split_layout, split_table
from rag.service import RagService

DOC = Document("manual", "Fuel manual", "industrial", "manual.pdf", 3)


class FakeEmbedder:
    """Gives texts that share words similar vectors, which is enough to test the plumbing."""

    def __init__(self):
        self.new = 0

    def embed(self, texts, size=64):
        self.new += len(texts)
        rows = np.full((len(texts), 64), 0.001)
        for row, text in zip(rows, texts, strict=True):
            for slot in sparse_query(text)[0]:
                row[slot % 64] += 1
        return shorten(rows, 64)


def make(document, text, page=0, group="maintenance"):
    return Passage(document, document.title(), group, page, "", text)


PASSAGES = [
    make("citi", "Net income was $12.7 billion in 2024.", 1, "finance"),
    make("citi", "Citi repurchased shares during the year.", 2, "finance"),
    make("jpm", "Net income was $58.5 billion in 2024.", 1, "finance"),
    make("fuel", "Ground the aircraft with cable AF-1492 before refuelling.", 4),
]
ALLOWED = {"citi": ["team-citi"], "jpm": ["team-jpm"], "fuel": ["maintenance"]}
CITI = User("C", "analyst", ("team-citi",))
JPM = User("J", "analyst", ("team-jpm",))


@pytest.fixture
def index():
    found = SearchIndex(QdrantClient(":memory:"), "test", FakeEmbedder(), 64)
    found.build(PASSAGES, ALLOWED)
    return found


class EchoWriter:
    def write(self, question, passages):
        return Answer("answered", " ".join(passage.text for passage in passages))


# Permissions


@pytest.mark.parametrize("mode", ["meaning", "words", "both"])
def test_every_search_mode_respects_permissions(index, mode):
    hits = index.search("net income 2024", ["team-citi"], 10, mode)
    assert hits and {hit.passage.document for hit in hits} == {"citi"}


def test_no_groups_means_no_results(index):
    assert index.search("net income", [], 10) == []


def test_document_without_known_readers_is_hidden_from_everyone(index):
    index.add([make("secret", "Net income forecast for 2025.")], {})
    everyone = ["team-citi", "team-jpm", "maintenance"]
    assert "secret" not in {hit.passage.document for hit in index.search("forecast", everyone, 10)}


def test_revoked_access_takes_effect_at_once(index):
    index.set_readers("citi", ["team-jpm"])
    assert index.search("net income", ["team-citi"], 10) == []
    assert len(index.search("net income", ["team-jpm"], 10)) == 3


# Updates


def test_update_touches_only_what_changed(index):
    index.embedder.new = 0
    changed = [PASSAGES[0], make("citi", "Citi paused its share buyback.", 2, "finance")]
    assert index.update("citi", changed, ["team-citi"]) == {"added": 1, "removed": 1, "kept": 1}
    assert index.embedder.new == 1
    texts = {hit.passage.text for hit in index.search("citi share", ["team-citi"], 10)}
    assert "Citi paused its share buyback." in texts
    assert "Citi repurchased shares during the year." not in texts


# Cache


@pytest.fixture
def service(index):
    return RagService(index, EchoWriter())


def test_cached_answers_are_not_shared_across_access_levels(service):
    first = service.ask("What was net income?", CITI)
    again = service.ask("what was  NET income", CITI)
    other = service.ask("What was net income?", JPM)
    assert (first.cached, again.cached, other.cached) == (False, True, False)
    assert "12.7" in first.answer.text and "58.5" not in first.answer.text
    assert "58.5" in other.answer.text and "12.7" not in other.answer.text


def test_permission_change_empties_the_cache(service):
    service.ask("What was net income?", CITI)
    service.set_readers("citi", [])
    after = service.ask("What was net income?", CITI)
    assert not after.cached and "12.7" not in after.answer.text


def test_answer_written_during_a_change_is_not_saved(service):
    key = service.cache.key("q", CITI.groups)
    service.cache.something_changed()
    service.cache.put(key, "stale")
    assert service.cache.get(key) is None
    assert service.cache.get(service.cache.key("q", CITI.groups)) is None


# Reading and splitting


def test_layout_keeps_headings_pages_and_tables():
    table = "| Part | Limit |\n|---|---|\n" + "\n".join(f"| P-{n} | {n} psi |" for n in range(150))
    items = [
        {"page": 0, "label": "section_header", "level": 1, "text": "Grounding"},
        {"page": 0, "label": "text", "text": "Attach the cable before the hose is connected."},
        {"page": 1, "label": "section_header", "level": 2, "text": "Limits"},
        {"page": 1, "label": "table", "text": table},
        {"page": 2, "label": "section_header", "level": 1, "text": "Storage"},
        {"page": 2, "label": "text", "text": "Keep every cable dry and away from oil."},
    ]
    found = list(split_layout(DOC, items))
    tables = [p for p in found if p.kind == "table"]
    assert [found[0].page, found[-1].page] == [0, 2]
    assert found[-1].trail == "Storage"
    assert len(tables) > 1 and {p.trail for p in tables} == {"Grounding > Limits"}
    assert all(p.text.startswith("| Part | Limit |") for p in tables)
    assert sum(p.text.count("psi") for p in tables) == 150


def test_table_padding_is_removed():
    assert next(split_table("| A     | B   |\n|-------|-----|\n| 1     | 2   |")) == (
        "| A | B |\n|---|---|\n| 1 | 2 |"
    )


def test_codes_survive_word_search(index):
    assert "af-1492" in tokens("Cable AF-1492.")
    assert index.search("AF-1492", ["maintenance"], 5, "words")[0].passage.document == "fuel"


def test_unchanged_passage_keeps_its_id():
    assert PASSAGES[0].id == make("citi", PASSAGES[0].text, 1, "finance").id
    assert PASSAGES[0].id != make("citi", PASSAGES[0].text, 2, "finance").id


# Scoring


def test_scores():
    question = Question("q", "hr", "?", "", {("a", 1): 2, ("a", 2): 1}, "text")
    perfect = score(question, [("a", 1), ("a", 2)])
    late = score(question, [("x", 0), ("a", 2), ("x", 1), ("x", 2), ("x", 3), ("a", 1)])
    assert perfect == {"hit@5": 1.0, "recall@5": 1.0, "mrr@10": 1.0, "ndcg@10": 1.0}
    assert (late["hit@5"], late["recall@5"], late["mrr@10"]) == (1.0, 0.5, 0.5)
    assert 0 < late["ndcg@10"] < 1


# Answers


class FakeClient:
    def __init__(self, *drafts):
        self.drafts, self.requests = list(drafts), []
        self.responses = SimpleNamespace(parse=self.parse)

    def parse(self, **request):
        self.requests.append(request)
        usage = SimpleNamespace(input_tokens=1, output_tokens=1)
        return SimpleNamespace(output_parsed=self.drafts.pop(0), usage=usage)


def draft(quote, answer="It was $12.7 billion [1]."):
    return Draft(evidence=[Evidence(passage=1, quote=quote)], status="answered", answer=answer)


def write(*drafts):
    client = FakeClient(*drafts)
    writer = Writer(client, "model", SimpleNamespace(add=lambda *used: 0))
    return writer.write("Net income?", PASSAGES[:1]), client


def test_answer_with_a_real_quote_is_accepted():
    answer, client = write(draft("Net income was $12.7 billion"))
    assert (answer.status, answer.retried, len(client.requests)) == ("answered", False, 1)


def test_invented_quote_is_retried_and_never_shown():
    answer, client = write(*[draft("Net income was $99 billion", "It was $99 billion [1].")] * 2)
    assert (answer.status, len(client.requests)) == ("not_found", 2)
    assert "99" not in answer.text


def test_no_passages_means_no_model_call():
    writer = Writer(FakeClient(), "model", None)
    assert writer.write("Anything?", []).status == "not_found"


def test_reranker_sees_only_permitted_passages(index):
    seen = []

    class Reranker:
        def rerank(self, question, hits: list[Hit], keep):
            seen.extend(hit.passage.document for hit in hits)
            return hits[:keep]

    RagService(index, EchoWriter(), Reranker()).find("net income", CITI)
    assert set(seen) == {"citi"}


def test_reranker_failure_falls_back_to_search_order(index):
    class Broken:
        def rerank(self, question, hits, keep):
            raise TimeoutError

    service = RagService(index, EchoWriter(), Broken(), keep=1, fallback_keep=2)
    hits, seconds = service.find("net income", CITI)
    assert len(hits) == 2 and seconds["rerank_failed"]
