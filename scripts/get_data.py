"""Downloads the documents and test questions (about 700 MB). Safe to run again."""

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, snapshot_download

from rag.data import DEPARTMENTS, LEFT_OUT, SOURCE

VERSIONS = {
    "industrial": "e26c864724f5dd71a3d7d739272d95637764cee9",
    "hr": "0cdf0979f2c5a0fd3e335e6373b9da48a9fe3bc3",
    "finance_en": "7f432c176d82e27546501ad8064a713ac3071809",
}


def main() -> None:
    for department in DEPARTMENTS:
        name, version = f"vidore/vidore_v3_{department}", VERSIONS[department]
        folder = SOURCE / department
        snapshot_download(
            name,
            repo_type="dataset",
            revision=version,
            local_dir=folder,
            allow_patterns=["pdfs/*.pdf", "queries/*", "qrels/*", "documents_metadata/*"],
            ignore_patterns=[f"pdfs/{document}.pdf" for document in LEFT_OUT],
        )
        if not (folder / "pages.parquet").exists():
            # The full file also holds a picture of every page. Only three columns are needed.
            files = HfFileSystem()
            found = files.glob(f"datasets/{name}@{version}/corpus/*.parquet")
            columns = ["corpus_id", "doc_id", "page_number_in_doc"]
            table = pq.ParquetDataset(found, filesystem=files).read(columns=columns)
            pq.write_table(table, folder / "pages.parquet")
        print(f"{department}: ready in {folder}")


if __name__ == "__main__":
    main()
