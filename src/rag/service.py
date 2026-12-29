"""The whole path from a user's question to a checked answer."""

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass, field, replace

from .access import User
from .answer import Answer, Writer
from .index import Hit, SearchIndex

log = logging.getLogger(__name__)


class AnswerCache:
    """Remembers answers, but only for people with exactly the same access.

    Any document or permission change starts a new generation, so an old answer can never
    outlive the documents or the access it was based on.
    """

    def __init__(self, size: int = 1000):
        self._items: OrderedDict[tuple, Answer] = OrderedDict()
        self._size, self._generation, self._lock = size, 0, threading.Lock()

    def key(self, question: str, groups: Iterable[str]) -> tuple:
        words = " ".join(question.casefold().split()).rstrip("?!. ")
        with self._lock:
            return (self._generation, frozenset(groups), words)

    def get(self, key: tuple) -> Answer | None:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
            return self._items.get(key)

    def put(self, key: tuple, answer: Answer) -> None:
        with self._lock:
            if key[0] != self._generation:
                return  # something changed while this answer was being written
            self._items[key] = answer
            if len(self._items) > self._size:
                self._items.popitem(last=False)

    def something_changed(self) -> None:
        with self._lock:
            self._generation += 1
            self._items.clear()


@dataclass
class Result:
    answer: Answer
    hits: list[Hit] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)
    cached: bool = False


class RagService:
    def __init__(
        self,
        index: SearchIndex,
        writer: Writer,
        reranker=None,
        mode: str = "both",
        candidates: int = 30,
        keep: int = 6,
        fallback_keep: int = 15,
    ):
        self.index, self.writer, self.reranker = index, writer, reranker
        self.mode, self.candidates, self.keep = mode, candidates, keep
        self.fallback_keep = fallback_keep
        self.cache = AnswerCache()

    def find(self, question: str, user: User) -> tuple[list[Hit], dict[str, float]]:
        clock, seconds = time.perf_counter(), {}

        def lap(name: str) -> None:
            nonlocal clock
            now = time.perf_counter()
            seconds[name], clock = now - clock, now

        if not user.groups:
            return [], seconds
        vector = self.index.embed_question(question)
        lap("embed")
        limit = self.candidates if self.reranker else self.keep
        hits = self.index.search(question, list(user.groups), limit, self.mode, vector)
        lap("search")
        if self.reranker:
            try:
                hits = self.reranker.rerank(question, hits, self.keep)
            except Exception as error:
                # Search order is less precise, so keep more passages to make up for it.
                log.warning("Reranker failed (%s); using search order", type(error).__name__)
                hits = hits[: self.fallback_keep]
                seconds["rerank_failed"] = 1.0
            lap("rerank")
        return hits, seconds

    def ask(self, question: str, user: User) -> Result:
        started = time.perf_counter()
        key = self.cache.key(question, user.groups)
        saved = self.cache.get(key)
        if saved:
            return Result(replace(saved), [], {"total": time.perf_counter() - started}, True)
        hits, seconds = self.find(question, user)
        before = time.perf_counter()
        answer = self.writer.write(question, [hit.passage for hit in hits])
        seconds["answer"] = time.perf_counter() - before
        seconds["total"] = time.perf_counter() - started
        self.cache.put(key, answer)
        return Result(answer, hits, seconds)

    def update_document(self, document: str, passages, allowed: list[str]) -> dict[str, int]:
        try:
            return self.index.update(document, passages, allowed)
        finally:
            self.cache.something_changed()

    def set_readers(self, document: str, allowed: list[str]) -> None:
        try:
            self.index.set_readers(document, allowed)
        finally:
            self.cache.something_changed()
