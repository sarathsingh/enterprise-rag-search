"""Builds the search indexes. Unchanged text is never embedded twice, so reruns are cheap."""

import argparse
import time

from qdrant_client import QdrantClient

from rag.access import everyone_allowed
from rag.config import Spend, load_settings, make_client
from rag.data import DATA, documents
from rag.embed import OpenAIEmbedder, VectorCache
from rag.index import SearchIndex
from rag.passages import passages

METHODS = ("fixed", "layout", "pictures")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="*", default=["pictures"], metavar="method")
    args = parser.parse_args()
    settings, spend = load_settings(), Spend()
    embedder = OpenAIEmbedder(
        make_client(settings), settings, VectorCache(DATA / "vectors.sqlite"), spend
    )
    client = QdrantClient(settings.qdrant_url, timeout=120)
    for method in args.methods:
        if method not in METHODS:
            parser.error(f"unknown method {method}; choose from {', '.join(METHODS)}")
        started, before = time.perf_counter(), spend.total
        found = [passage for document in documents() for passage in passages(document, method)]
        SearchIndex(client, method, embedder).build(found, everyone_allowed())
        print(
            f"{method}: {len(found)} passages, {time.perf_counter() - started:.0f} s, "
            f"${spend.total - before:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
