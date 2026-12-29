"""Splits documents into passages. Each passage sits on exactly one page, so it can be cited."""

import hashlib
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass

from .data import PARSED, Document

MAX_WORDS = 220


@dataclass(frozen=True)
class Passage:
    document: str
    title: str
    group: str
    page: int
    trail: str  # section the passage came from
    text: str
    kind: str = "text"  # text, table or picture

    @property
    def id(self) -> str:
        """Stays the same while the content is unchanged, so updates touch only what changed."""
        parts = "\x1f".join((self.document, str(self.page), self.trail, self.text))
        digest = hashlib.sha256(parts.encode()).hexdigest()
        return f"{digest[:8]}-{digest[8:12]}-{digest[12:16]}-{digest[16:20]}-{digest[20:32]}"

    def searchable(self) -> str:
        """What gets indexed: the passage with its document and section in front."""
        where = " > ".join(part for part in (self.title, self.trail) if part)
        return f"{where}\n{self.text}"


def split_fixed(document: Document, pages: list[str], size: int = 200, overlap: int = 40):
    """The baseline: equal pieces of extracted text that ignore headings and tables."""
    for number, text in enumerate(pages):
        words = text.split()
        for start in range(0, max(len(words) - overlap, 1), size - overlap):
            piece = " ".join(words[start : start + size])
            if len(piece.split()) >= 5:
                yield Passage(document.id, document.title, document.group, number, "", piece)


def _is_table_rule(line: str) -> bool:
    return bool(re.fullmatch(r"\s*\|[\s:|-]+\|\s*", line))


def squeeze_table(markdown: str) -> str:
    """Docling pads cells so columns line up. The padding only costs tokens."""
    lines = []
    for line in markdown.splitlines():
        line = re.sub(r"-{3,}", "---", line) if _is_table_rule(line) else line
        lines.append(re.sub(r"[ \t]{2,}", " ", line).strip())
    return "\n".join(line for line in lines if line)


def split_table(markdown: str, limit: int = MAX_WORDS) -> Iterator[str]:
    """Breaks long tables between rows and repeats the header, so numbers keep their meaning."""
    lines = squeeze_table(markdown).split("\n")
    rule = next((i for i, line in enumerate(lines) if _is_table_rule(line)), None)
    if rule is None:
        yield "\n".join(lines)
        return
    header, rows = lines[: rule + 1], lines[rule + 1 :]
    room = max(limit - sum(len(line.split()) for line in header), 40)
    block, size = [], 0
    for row in rows:
        words = len(row.split())
        if block and size + words > room:
            yield "\n".join([*header, *block])
            block, size = [], 0
        block.append(row)
        size += words
    yield "\n".join([*header, *block])


def _split_text(text: str, limit: int = MAX_WORDS) -> list[str]:
    if len(text.split()) <= limit:
        return [text]
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.!?;])\s+", text):
        if current and len(current.split()) + len(sentence.split()) > limit:
            pieces.append(current)
            current = ""
        current = f"{current} {sentence}".strip()
    return [*pieces, current] if current else pieces


def split_layout(document: Document, items: list[dict]) -> Iterator[Passage]:
    """Follows the document's own structure: headings group text, and tables stay whole."""
    stack: list[tuple[int, str]] = []
    block: list[str] = []
    page = 0

    def passage(text: str, kind: str = "text") -> Passage:
        trail = " > ".join(name for _, name in stack)
        return Passage(document.id, document.title, document.group, page, trail, text, kind)

    def flush() -> Iterator[Passage]:
        text = "\n".join(block)
        block.clear()
        if len(text.split()) >= 5:
            yield passage(text)

    for item in items:
        text = " ".join(item["text"].split()) if item["label"] != "table" else item["text"]
        if item["page"] != page:
            yield from flush()
            page = item["page"]
        if item["label"] in ("section_header", "title"):
            yield from flush()
            level = 0 if item["label"] == "title" else item.get("level", 1)
            stack = [entry for entry in stack if entry[0] < level] + [(level, text[:120])]
        elif item["label"] == "table":
            yield from flush()
            for part in split_table(text):
                yield passage(part, "table")
        elif item["label"] == "picture_text":
            yield from flush()
            for part in _split_text(item["text"]):
                yield passage(part, "picture")
        elif text:
            for part in _split_text(text):
                if block and sum(len(b.split()) for b in block) + len(part.split()) > MAX_WORDS:
                    yield from flush()
                block.append(part)
    yield from flush()


def load_items(document: Document) -> list[dict]:
    items = []
    for file in sorted((PARSED / document.id).glob("layout_*.json")):
        items += json.loads(file.read_text(encoding="utf-8"))
    return items


def passages(document: Document, method: str) -> list[Passage]:
    """fixed: baseline. layout: structure-aware. pictures: layout plus described pictures."""
    if method == "fixed":
        plain = json.loads((PARSED / document.id / "plain.json").read_text(encoding="utf-8"))
        found = split_fixed(document, plain)
    else:
        items = load_items(document)
        described = PARSED / document.id / "pictures.json"
        if method == "pictures" and described.exists():
            for page, text in json.loads(described.read_text(encoding="utf-8")).items():
                if text:
                    items.append({"page": int(page), "label": "picture_text", "text": text})
            items.sort(key=lambda item: item["page"])  # stable, so page order is preserved
        found = split_layout(document, items)
    return list({passage.id: passage for passage in found}.values())
