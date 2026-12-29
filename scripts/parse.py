"""Reads every PDF two ways and saves the result page by page.

plain    the text layer, as most first versions do it
layout   Docling: headings, paragraphs in reading order, and tables kept as tables

Progress is saved every few pages, so an interrupted run continues where it stopped.
"""

import argparse
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pypdfium2 as pdfium

from rag.data import PARSED, SOURCE, documents

BATCH = 12
_converter = None


def plain_pages(path: Path) -> list[str]:
    with pdfium.PdfDocument(path) as pdf:
        return [page.get_textpage().get_text_bounded().replace("\r\n", "\n") for page in pdf]


def converter(threads: int):
    global _converter
    if _converter is None:
        logging.disable(logging.WARNING)
        from docling.datamodel.accelerator_options import AcceleratorOptions
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
        from docling.document_converter import DocumentConverter, PdfFormatOption

        options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
        options.table_structure_options.mode = TableFormerMode.FAST
        options.accelerator_options = AcceleratorOptions(num_threads=threads, device="cpu")
        _converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
        )
    return _converter


def layout_batch(path: str, target: str, first: int, last: int, threads: int) -> tuple[int, float]:
    """Pages are 1-based here because Docling counts that way; saved pages are 0-based."""
    started = time.perf_counter()
    document = converter(threads).convert(path, page_range=(first, last)).document
    items = []
    for item, _ in document.iterate_items():
        if not getattr(item, "prov", None):
            continue
        label = str(item.label.value)
        if label == "table":
            text = item.export_to_markdown(document)
        else:
            text = getattr(item, "text", "") or ""
        if label in ("page_header", "page_footer") or (not text.strip() and label != "picture"):
            continue
        entry = {"page": item.prov[0].page_no - 1, "label": label, "text": text}
        if label == "section_header":
            entry["level"] = getattr(item, "level", 1)
        items.append(entry)
    out = Path(target)
    draft = out.with_suffix(f".{os.getpid()}.tmp")
    draft.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    os.replace(draft, out)
    return last - first + 1, time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # keep the machine awake

    jobs = []
    for doc in documents():
        path = SOURCE / doc.department / "pdfs" / doc.file
        folder = PARSED / doc.id
        folder.mkdir(parents=True, exist_ok=True)
        plain = folder / "plain.json"
        if not plain.exists():
            plain.write_text(json.dumps(plain_pages(path), ensure_ascii=False), encoding="utf-8")
        for first in range(1, doc.pages + 1, BATCH):
            last = min(first + BATCH - 1, doc.pages)
            target = folder / f"layout_{first:04d}.json"
            if not target.exists():
                jobs.append((str(path), str(target), first, last, args.threads))
    # Spread departments through the run so partial results are representative.
    jobs.sort(key=lambda job: (int(Path(job[1]).stem.split("_")[1]), job[0]))
    total = sum(job[3] - job[2] + 1 for job in jobs)
    print(f"{total} pages to read with layout analysis", flush=True)
    done, started = 0, time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(layout_batch, *job): job for job in jobs}
        for future in as_completed(futures):
            try:
                done += future.result()[0]
            except Exception as error:
                job = futures[future]
                print(f"FAILED {Path(job[0]).name} {job[2]}-{job[3]}: {error}", flush=True)
                continue
            rate = done / (time.perf_counter() - started)
            print(f"{done}/{total}  {rate:.2f} pages/s", flush=True)


if __name__ == "__main__":
    main()
