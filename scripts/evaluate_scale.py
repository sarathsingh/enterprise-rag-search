"""Finds out when a special index is worth having, and what it costs in missed results.

The collection is padded to size with slightly altered copies of real passages, because the real
one is not big enough to stress anything. Speeds are for this machine only.
"""

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from urllib.parse import urlsplit

import numpy as np
from qdrant_client import QdrantClient, models

from rag.config import Spend, load_settings, make_client
from rag.data import DATA, ROOT, documents, questions
from rag.embed import OpenAIEmbedder, VectorCache
from rag.passages import passages

SIZE, TOP, NAME = 512, 10, "scale"
TEAMS = 100  # each team can read about 1% of the collection


def padded(real: np.ndarray, total: int) -> np.ndarray:
    random = np.random.default_rng(3)
    vectors = np.empty((total, SIZE), dtype=np.float32)
    vectors[: len(real)] = real[:total]
    for start in range(len(real), total, 50_000):
        count = min(50_000, total - start)
        base = real[random.integers(0, len(real), count)]
        noisy = base + random.normal(0, 0.6 / np.sqrt(SIZE), (count, SIZE)).astype(np.float32)
        vectors[start : start + count] = noisy / np.linalg.norm(noisy, axis=1, keepdims=True)
    return vectors


def wait_until_indexed(client: QdrantClient, total: int) -> float:
    """Waits until indexing settles. Qdrant leaves the last small batch unindexed on purpose."""
    calm = 0
    while calm < 5:
        time.sleep(1)
        info = client.get_collection(NAME)
        share = (info.indexed_vectors_count or 0) / total
        settled = info.status == models.CollectionStatus.GREEN and (share > 0.9 or total < 20_000)
        calm = calm + 1 if settled else 0
    return round(share, 3)


def measure(url, asked, truth, team, users, **params) -> dict:
    """Each simulated user has their own connection. The database reports its own search time."""
    address = urlsplit(url)
    body = {"limit": TOP, "params": params, "with_payload": False}
    if team is not None:
        body["filter"] = {"must": [{"key": "team", "match": {"value": team}}]}
    requests = [json.dumps({**body, "query": vector.tolist()}) for vector in asked]
    count = max(200, users * 40)

    def one_user(user: int) -> list[tuple[float, float, float]]:
        connection = HTTPConnection(address.hostname, address.port, timeout=120)
        rows = []
        for number in range(user, count, users):
            position = number % len(requests)
            started = time.perf_counter()
            connection.request(
                "POST",
                f"/collections/{NAME}/points/query",
                requests[position],
                {"Content-Type": "application/json"},
            )
            reply = connection.getresponse()
            data = json.loads(reply.read())
            seconds = time.perf_counter() - started
            if reply.status != 200:
                raise RuntimeError(data)
            found = {point["id"] for point in data["result"]["points"]}
            wanted = truth[position]
            rows.append((seconds * 1000, data["time"] * 1000, len(found & wanted) / len(wanted)))
        connection.close()
        return rows

    started = time.perf_counter()
    with ThreadPoolExecutor(users) as pool:
        rows = [row for part in pool.map(one_user, range(users)) for row in part]
    wall = time.perf_counter() - started
    total, inside, recall = zip(*rows, strict=True)
    return {
        "users": users,
        "p50_ms": round(statistics.median(total), 1),
        "p95_ms": round(float(np.percentile(total, 95)), 1),
        "p50_ms_inside_database": round(statistics.median(inside), 1),
        "searches_per_second": round(count / wall),
        "recall": round(statistics.mean(recall), 3),
    }


def exact(vectors: np.ndarray, asked: np.ndarray, members: np.ndarray | None = None) -> list[set]:
    pool = vectors if members is None else vectors[members]
    best = np.argsort(-(asked @ pool.T), axis=1)[:, :TOP]
    return [set((row if members is None else members[row]).tolist()) for row in best]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[10_000, 100_000, 1_000_000])
    args = parser.parse_args()
    settings = load_settings()
    embedder = OpenAIEmbedder(
        make_client(settings), settings, VectorCache(DATA / "vectors.sqlite"), Spend()
    )
    client = QdrantClient(settings.qdrant_url, timeout=600)
    found = [passage for document in documents() for passage in passages(document, "pictures")]
    real = embedder.embed([passage.searchable() for passage in found], SIZE)
    asked = embedder.embed([question.text for question in questions()[:200]], SIZE)
    report = []
    for total in args.sizes:
        vectors = padded(real, total)
        teams = np.random.default_rng(5).integers(0, TEAMS, total)
        if client.collection_exists(NAME):
            client.delete_collection(NAME)
        client.create_collection(
            NAME,
            vectors_config=models.VectorParams(size=SIZE, distance=models.Distance.COSINE),
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128),
        )
        client.create_payload_index(NAME, "team", models.PayloadSchemaType.INTEGER, wait=True)
        started = time.perf_counter()
        client.upload_collection(
            NAME,
            vectors=vectors,
            payload=({"team": int(team)} for team in teams),
            ids=range(total),
            batch_size=1000,
            parallel=1,
            wait=True,
        )
        indexed = wait_until_indexed(client, total)
        build = round(time.perf_counter() - started)
        open_truth = exact(vectors, asked)
        team_truth = exact(vectors, asked, np.flatnonzero(teams == 7))
        for users in (1, 16):
            for label, team, params in (
                ("full scan", None, {"exact": True}),
                ("HNSW, ef 32", None, {"hnsw_ef": 32}),
                ("HNSW, ef 128", None, {"hnsw_ef": 128}),
                ("HNSW, ef 256", None, {"hnsw_ef": 256}),
                ("HNSW, ef 128, 1% permitted", 7, {"hnsw_ef": 128}),
            ):
                truth = open_truth if team is None else team_truth
                measure(settings.qdrant_url, asked, truth, team, users, **params)  # warm up
                row = {
                    "passages": total,
                    "build_seconds": build,
                    "share_in_hnsw_index": indexed,
                    "method": label,
                    **measure(settings.qdrant_url, asked, truth, team, users, **params),
                }
                report.append(row)
                print(json.dumps(row), flush=True)
        path = ROOT / "docs" / "results" / "scale.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    client.delete_collection(NAME)


if __name__ == "__main__":
    main()
