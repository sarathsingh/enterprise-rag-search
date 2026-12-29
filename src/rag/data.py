"""The document collection and its test questions."""

import hashlib
import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent.parent
SOURCE = Path(os.getenv("RAG_SOURCE", Path.home() / ".ai-portfolio" / "vidore"))
DATA = ROOT / "data"
PARSED = DATA / "parsed"
DEPARTMENTS = {"industrial": "maintenance", "hr": "hr", "finance_en": "finance"}

# Documents left out to keep layout analysis to a couple of hours on a laptop. They were chosen by
# pages per question, before any search was run. Questions that need them are left out too.
LEFT_OUT = {
    "TO_00-25-223",
    "TO_00-25-234",
    "TO_00-25-245_1",
    "TO_00-25-259",
    "TO_00-25-260",
    "TO_00-5-15",
    "TO_1-1-3",
    "TO_1-1-686_1",
    "TO_1-1-691",
    "TO_1-1-700",
    "TO_1-1-8",
    "TO_1-1A-9",
    "TO_32-1-101",
    "TO_32B14-3-1-101",
    "TO_35-1-18",
    "TO_35-1-3",
    "TO_36-1-191",
    "goldman_sachs_2024",
    "wells_fargo_2024",
}


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    department: str  # folder name in the source data
    file: str
    pages: int

    @property
    def group(self) -> str:
        return DEPARTMENTS[self.department]


@dataclass(frozen=True)
class Question:
    id: str
    group: str
    text: str
    answer: str
    pages: dict[tuple[str, int], int]  # (document, page) -> 2 complete answer, 1 partial
    visual: str  # what the answer pages contain: text, table, or picture

    @property
    def held_out(self) -> bool:
        """Half the questions are only used for the final measurement, never for choosing."""
        return hashlib.sha256(self.id.encode()).digest()[0] % 2 == 0


def _read(department: str, folder: str) -> pd.DataFrame:
    files = sorted((SOURCE / department / folder).glob("*.parquet"))
    if not files:
        raise SystemExit("Run first: python scripts/get_data.py")
    return pd.concat([pd.read_parquet(file) for file in files], ignore_index=True)


@cache
def documents() -> list[Document]:
    found = []
    for department in DEPARTMENTS:
        for row in _read(department, "documents_metadata").itertuples():
            if row.doc_id in LEFT_OUT:
                continue
            title = row.doc_id.split("-KE0")[0].split("-KI0")[0].split("-KEB")[0].split("-TJ0")[0]
            found.append(
                Document(
                    id=row.doc_id,
                    title=title.replace("_", " ").strip(),
                    department=department,
                    file=row.file_name,
                    pages=int(row.page_number),
                )
            )
    return found


@cache
def questions() -> list[Question]:
    found = []
    for department, group in DEPARTMENTS.items():
        pages = pd.read_parquet(SOURCE / department / "pages.parquet").set_index("corpus_id")
        marks = _read(department, "qrels")
        wanted = _read(department, "queries")
        for row in wanted[wanted.language == "english"].itertuples():
            relevant, kinds = {}, set()
            for mark in marks[marks.query_id == row.query_id].itertuples():
                page = pages.loc[mark.corpus_id]
                relevant[(page.doc_id, int(page.page_number_in_doc))] = int(mark.score)
                kinds.update(mark.content_type)
            if any(document in LEFT_OUT for document, _ in relevant):
                continue
            if kinds & {"Chart", "Infographic", "Image"}:
                visual = "picture"
            else:
                visual = "table" if "Table" in kinds else "text"
            found.append(
                Question(f"{group}-{row.query_id}", group, row.query, row.answer, relevant, visual)
            )
    return found
