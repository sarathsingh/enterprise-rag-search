"""The search index: storage, permissions, updates and hybrid search, all in Qdrant."""

from dataclasses import asdict, dataclass

import numpy as np
from qdrant_client import QdrantClient, models

from .embed import sparse_passage, sparse_query, tokens
from .passages import Passage


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


def may_read(groups: list[str]) -> models.Filter:
    """The permission rule. It runs inside the search, so forbidden passages are never ranked."""
    return models.Filter(
        must=[models.FieldCondition(key="allowed", match=models.MatchAny(any=list(groups)))]
    )


class SearchIndex:
    def __init__(self, client: QdrantClient, name: str, embedder, size: int = 512):
        self.client, self.name, self.embedder, self.size = client, name, embedder, size

    def create(self, average_length: float, hnsw: models.HnswConfigDiff | None = None) -> None:
        if self.client.collection_exists(self.name):
            self.client.delete_collection(self.name)
        self.client.create_collection(
            self.name,
            vectors_config={
                "meaning": models.VectorParams(size=self.size, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                "words": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
            hnsw_config=hnsw,
            metadata={"average_length": average_length},
        )
        for field in ("allowed", "document"):
            self.client.create_payload_index(
                self.name, field, models.PayloadSchemaType.KEYWORD, wait=True
            )

    @property
    def average_length(self) -> float:
        return self.client.get_collection(self.name).config.metadata["average_length"]

    def build(self, passages: list[Passage], allowed: dict[str, list[str]]) -> None:
        """allowed maps each document to the groups that may read it."""
        lengths = [len(tokens(passage.searchable())) for passage in passages]
        self.create(float(np.mean(lengths)))
        self.add(passages, allowed)

    def add(self, passages: list[Passage], allowed: dict[str, list[str]]) -> None:
        average = self.average_length
        for start in range(0, len(passages), 1000):
            part = passages[start : start + 1000]
            texts = [passage.searchable() for passage in part]
            points = []
            for passage, text, vector in zip(
                part, texts, self.embedder.embed(texts, self.size), strict=True
            ):
                slots, weights = sparse_passage(text, average)
                points.append(
                    models.PointStruct(
                        id=passage.id,
                        vector={
                            "meaning": vector.tolist(),
                            "words": models.SparseVector(indices=slots, values=weights),
                        },
                        # A document with no known readers is visible to nobody.
                        payload={**asdict(passage), "allowed": allowed.get(passage.document, [])},
                    )
                )
            self.client.upsert(self.name, points, wait=True)

    def ids_of(self, document: str) -> set[str]:
        found, offset = set(), None
        only = models.Filter(
            must=[models.FieldCondition(key="document", match=models.MatchValue(value=document))]
        )
        while True:
            points, offset = self.client.scroll(
                self.name, only, limit=1000, offset=offset, with_payload=False
            )
            found.update(str(point.id) for point in points)
            if offset is None:
                return found

    def update(self, document: str, passages: list[Passage], allowed: list[str]) -> dict[str, int]:
        """Replaces one document, touching only the passages that changed."""
        wanted = {passage.id: passage for passage in passages}
        existing = self.ids_of(document)
        fresh = [passage for key, passage in wanted.items() if key not in existing]
        stale = existing - wanted.keys()
        if fresh:
            self.add(fresh, {document: allowed})
        # Add first and delete second, so the document never disappears while it is updated.
        if stale:
            self.client.delete(self.name, models.PointIdsList(points=list(stale)), wait=True)
        self.set_readers(document, allowed)
        return {"added": len(fresh), "removed": len(stale), "kept": len(wanted) - len(fresh)}

    def set_readers(self, document: str, allowed: list[str]) -> None:
        """Changes who may read a document without re-embedding anything."""
        self.client.set_payload(
            self.name,
            {"allowed": allowed},
            models.Filter(
                must=[
                    models.FieldCondition(key="document", match=models.MatchValue(value=document))
                ]
            ),
            wait=True,
        )

    def search(
        self,
        question: str,
        groups: list[str] | None,
        limit: int = 20,
        mode: str = "both",
        vector: np.ndarray | None = None,
        pool: int = 50,
    ) -> list[Hit]:
        """groups=None skips the permission check and exists only for measuring search quality."""
        if groups is not None and not groups:
            return []
        rule = may_read(groups) if groups is not None else None
        if vector is None and mode != "words":
            vector = self.embed_question(question)
        slots, weights = sparse_query(question)
        words = models.SparseVector(indices=slots, values=weights)
        if mode == "meaning" or (mode == "both" and not slots):
            arguments = {"query": vector.tolist(), "using": "meaning", "query_filter": rule}
        elif mode == "words":
            arguments = {"query": words, "using": "words", "query_filter": rule}
        else:
            # The rule goes on each inner search. Filtering only the merged list would be too late.
            arguments = {
                "prefetch": [
                    models.Prefetch(
                        query=vector.tolist(), using="meaning", filter=rule, limit=pool
                    ),
                    models.Prefetch(query=words, using="words", filter=rule, limit=pool),
                ],
                "query": models.FusionQuery(fusion=models.Fusion.RRF),
            }
        points = self.client.query_points(
            self.name, limit=limit, with_payload=True, **arguments
        ).points
        names = Passage.__dataclass_fields__
        return [
            Hit(Passage(**{name: point.payload[name] for name in names}), point.score)
            for point in points
        ]

    def embed_question(self, question: str) -> np.ndarray:
        return self.embedder.embed([question], self.size)[0]
