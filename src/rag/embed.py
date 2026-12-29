"""Turns text into numbers for search: meaning (dense) and exact words (sparse)."""

import hashlib
import re
import sqlite3
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .config import Settings, Spend

STOPWORDS = set(
    "a an and are as at be by can do does for from has have how i if in is it its me my of on or "
    "our should that the their there they this to was we were what when where which who will with "
    "would you your".split()
)


class VectorCache:
    """Keeps every embedding ever paid for, so unchanged text is never embedded twice."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS v (key TEXT PRIMARY KEY, data BLOB)")
        self._lock = threading.Lock()

    def get(self, keys: list[str]) -> dict[str, np.ndarray]:
        found = {}
        with self._lock:
            for start in range(0, len(keys), 500):
                part = keys[start : start + 500]
                marks = ",".join("?" * len(part))
                rows = self._db.execute(f"SELECT key, data FROM v WHERE key IN ({marks})", part)
                found.update((key, np.frombuffer(data, np.float16)) for key, data in rows)
        return found

    def put(self, items: dict[str, np.ndarray]) -> None:
        rows = [(key, vector.astype(np.float16).tobytes()) for key, vector in items.items()]
        with self._lock:
            self._db.executemany("INSERT OR REPLACE INTO v VALUES (?, ?)", rows)
            self._db.commit()


def shorten(vectors: np.ndarray, size: int) -> np.ndarray:
    """These embeddings still work when cut short, as long as they are rescaled afterwards."""
    cut = np.asarray(vectors, dtype=np.float32)[:, :size]
    return cut / np.maximum(np.linalg.norm(cut, axis=1, keepdims=True), 1e-9)


class OpenAIEmbedder:
    def __init__(self, client, settings: Settings, cache: VectorCache | None, spend: Spend):
        self.client, self.name = client, settings.embedding_model
        self.cache, self.spend = cache, spend
        self.new = 0  # how many texts were actually sent to the API

    def _call(self, texts: list[str]) -> np.ndarray:
        for attempt in range(8):
            try:
                reply = self.client.embeddings.create(model=self.name, input=texts)
                self.spend.add(self.name, reply.usage.prompt_tokens)
                return np.array([item.embedding for item in reply.data], dtype=np.float32)
            except Exception as error:
                if type(error).__name__ != "RateLimitError" or attempt == 7:
                    raise
                time.sleep(5 * (attempt + 1))
        raise AssertionError("unreachable")

    def embed(self, texts: list[str], size: int = 512, workers: int = 4) -> np.ndarray:
        # The API refuses very long inputs; no passage should come close.
        texts = [text[:24000] or " " for text in texts]
        keys = [hashlib.sha256(f"{self.name}\x1f{text}".encode()).hexdigest() for text in texts]
        known = self.cache.get(keys) if self.cache else {}
        missing = {key: text for key, text in zip(keys, texts, strict=True) if key not in known}
        self.new += len(missing)
        items = list(missing.items())
        batches = [items[start : start + 96] for start in range(0, len(items), 96)]

        def run(batch: list[tuple[str, str]]) -> dict[str, np.ndarray]:
            vectors = self._call([text for _, text in batch])
            fresh = {key: vector for (key, _), vector in zip(batch, vectors, strict=True)}
            if self.cache:
                self.cache.put(fresh)
            return fresh

        with ThreadPoolExecutor(workers) as pool:
            for fresh in pool.map(run, batches):
                known.update(fresh)
        return shorten(np.stack([known[key] for key in keys]), size)


class LocalEmbedder:
    """A small open model that runs on this machine, for comparison."""

    def __init__(self, name: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer

        self.name, self.model = name, SentenceTransformer(name, device="cpu")

    def embed(self, texts: list[str], size: int = 384, query: bool = False) -> np.ndarray:
        if query:  # the model card asks for this prefix on questions only
            prefix = "Represent this sentence for searching relevant passages: "
            texts = [prefix + text for text in texts]
        vectors = self.model.encode(texts, batch_size=32, normalize_embeddings=True)
        return shorten(vectors, size)


def tokens(text: str) -> list[str]:
    """Keeps codes such as AFTO-244 or 1.1.2 whole as well as in parts, so either form matches."""
    found = []
    for word in re.findall(r"[a-z0-9]+(?:[-./][a-z0-9]+)*", text.lower()):
        parts = re.split(r"[-./]", word)
        if len(parts) > 1:
            found.append(word)
        found += [stem(part) for part in parts if part not in STOPWORDS]
    return found


def stem(word: str) -> str:
    """A light touch: joins plurals and common endings without mangling codes."""
    if any(letter.isdigit() for letter in word) or len(word) < 5:
        return word
    for ending, new in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("s", "")):
        if word.endswith(ending) and not word.endswith("ss"):
            return word[: -len(ending)] + new if len(word) - len(ending) >= 3 else word
    return word


def _slot(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big")


def sparse_passage(text: str, average: float, k1: float = 1.2, b: float = 0.75):
    """BM25 term weights. The search database supplies the rarity part."""
    counts = Counter(tokens(text))
    length = sum(counts.values())
    weights: dict[int, float] = {}
    for token, count in counts.items():
        weight = count * (k1 + 1) / (count + k1 * (1 - b + b * length / average))
        weights[_slot(token)] = weights.get(_slot(token), 0.0) + weight
    return list(weights), list(weights.values())


def sparse_query(text: str):
    slots = list({_slot(token) for token in tokens(text)})
    return slots, [1.0] * len(slots)
