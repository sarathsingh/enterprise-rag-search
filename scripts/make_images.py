"""Draws the README figures from the saved results, so pictures and measurements always agree.

One rule runs through all of them: yellow marks the passage that holds the answer.
"""

import base64
import io
import json
import math

import pypdfium2 as pdfium
from playwright.sync_api import sync_playwright

from rag.data import ROOT, SOURCE, documents

RESULTS, IMAGES = ROOT / "docs" / "results", ROOT / "docs" / "images"
FIRST, FINAL = "Basic RAG", "Better search, LLM reranker, 6 passages"
INK, GREY, LINE, PALE = "#16213a", "#5d6780", "#c9d0dd", "#f2f5fa"
BLUE, ORANGE, RED, YELLOW = "#2456c9", "#c8500a", "#c22f2f", "#ffe45c"
STYLE = f"""
* {{ box-sizing: border-box; margin: 0 }}
body {{ font: 17px/1.4 'Segoe UI Variable Text', 'Segoe UI', sans-serif; color: {INK};
  background: #fff; width: 1000px }}
#page {{ padding: 26px 28px 30px; position: relative }}
h2 {{ font: 600 27px/1.2 Bahnschrift, 'Segoe UI', sans-serif; margin-bottom: 6px }}
h3 {{ font: 600 19px/1.25 Bahnschrift, 'Segoe UI', sans-serif }}
.sub {{ color: {GREY}; margin-bottom: 20px }}
.cols {{ display: flex; gap: 26px }} .cols > div {{ flex: 1; min-width: 0 }}
.mark {{ background: {YELLOW} }}
.item {{ display: flex; border-top: 1.5px solid {LINE}; padding: 9px 8px; min-height: 66px }}
.item .n {{ font: 600 22px/1.2 Bahnschrift; width: 38px; flex: none }}
.item small {{ font-size: 15px; color: {GREY}; display: block }}
.mark small {{ color: {INK} }}
.gone {{ text-decoration: line-through; color: {GREY} }}
table {{ border-collapse: collapse; width: 100% }}
td, th {{ border: 1.5px solid {LINE}; padding: 7px 4px; text-align: center; font-weight: 400 }}
th {{ background: {PALE}; font-size: 15px }}
svg text {{ font-family: 'Segoe UI Variable Text', 'Segoe UI', sans-serif; fill: {INK} }}
svg .big {{ font-family: Bahnschrift, 'Segoe UI', sans-serif; font-weight: 600 }}
.halo text {{ paint-order: stroke; stroke: #fff; stroke-width: 7px }}
.box {{ position: absolute; border: 2px solid {INK}; background: #fff; padding: 10px 11px;
  font-size: 15px; line-height: 1.32; color: {GREY} }}
.box h3 {{ color: {INK}; font-size: 18px; margin-bottom: 4px }}
.fix {{ position: absolute; right: 8px; top: -14px; background: {BLUE}; color: #fff;
  font: 600 15px/24px Bahnschrift; min-width: 26px; text-align: center; padding: 0 6px }}
"""


def load(name: str):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def text(x, y, words, size=16, colour=INK, anchor="start", big=False) -> str:
    kind = ' class="big"' if big else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}"{kind} '
        f'style="fill:{colour}">{words}</text>'
    )


def line(x1, y1, x2, y2, colour=LINE, width=1.5, extra="") -> str:
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{colour}" '
        f'stroke-width="{width}" {extra}/>'
    )


def rect(x, y, width, height, colour) -> str:
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height}" fill="{colour}"/>'


def svg(height: int, *parts: str) -> str:
    arrow = (
        '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{INK}"/>'
        "</marker></defs>"
    )
    return f'<svg width="944" height="{height}" style="display:block">{arrow}{"".join(parts)}</svg>'


def results() -> str:
    old, new = (
        next(a for a in load("answers_final")["answers"] if a["design"] == name)
        for name in (FIRST, FINAL)
    )
    kinds = (
        ("correct", "correct", BLUE, "#fff"),
        ("partial", "partly", "#a9bfee", INK),
        ("no_answer", "not found", "#dfe4ed", INK),
        ("wrong", "wrong", RED, "#fff"),
    )
    parts, y = [], 0
    for label, row in (("First version", old), ("Final version", new)):
        parts.append(text(0, y + 37, label, 19, big=True))
        x = 150.0
        for key, word, colour, ink in kinds:
            width = row[key] * 794
            parts.append(rect(x, y, width - 2, 58, colour))
            if width > 40:
                parts.append(text(x + 10, y + 27, f"{row[key]:.0%}", 21, ink, big=True))
                if width > 62:
                    parts.append(text(x + 10, y + 47, word, 15, ink))
            x += width
        y += 74
    parts.append(text(150, y + 12, "The thin grey strip is 3% not found.", 15, GREY))
    y += 58
    parts.append(text(0, y, "Correct answers by what the page contains", 19, big=True))
    parts.append(text(930, y, "hollow: first version, solid: final version", 15, GREY, "end"))
    y += 48
    for kind, label in (("text", "Text"), ("table", "Tables"), ("picture", "Pictures and charts")):
        a, b = old["correct_by_kind"][kind], new["correct_by_kind"][kind]
        left, right = 190 + a * 740, 190 + b * 740
        parts += [
            text(0, y + 6, label),
            line(190, y, 930, y),
            line(left, y, right - 10, y, BLUE, 4),
            f'<circle cx="{left:.1f}" cy="{y}" r="8" fill="#fff" stroke="{GREY}" '
            'stroke-width="3"/>',
            f'<circle cx="{right:.1f}" cy="{y}" r="10" fill="{BLUE}"/>',
            text(left, y - 16, f"{a:.0%}", 16, GREY, "middle"),
            text(right, y - 16, f"{b:.0%}", 18, BLUE, "middle", True),
        ]
        y += 52
    return (
        "<h2>Correct answers went from half to more than three quarters</h2>"
        f'<p class="sub">{new["questions"]} questions kept aside until the design was finished</p>'
        + svg(y - 14, *parts)
    )


def architecture() -> str:
    boxes, arrows = [], []

    def box(x, y, width, height, title, detail, fix="", fill="#fff"):
        badge = f'<span class="fix">{fix}</span>' if fix else ""
        boxes.append(
            f'<div class="box" style="left:{x}px;top:{y}px;width:{width}px;height:{height}px;'
            f'background:{fill}">{badge}<h3>{title}</h3>{detail}</div>'
        )

    def arrow(x1, y1, x2, y2, both=False):
        start = 'marker-start="url(#a)" ' if both else ""
        arrows.append(line(x1, y1, x2, y2, INK, 2, f'{start}marker-end="url(#a)"'))

    top = (
        ("PDF files", "28 documents, 3,831 pages", ""),
        ("Read layout", "Docling keeps tables, headings and reading order", "1"),
        ("Read pictures", "GPT-6 Luna describes scans and charts", "1"),
        ("Split", "By heading, about 220 words, never across pages", "5"),
        ("Index", "512-number vector and BM25 word weights", "2"),
    )
    for n, (title, detail, fix) in enumerate(top):
        box(28 + n * 194, 146, 168, 118, title, detail, fix)
        if n:
            arrow(28 + n * 194 - 26, 205, 28 + n * 194 - 3, 205)
    arrow(888, 264, 888, 306)
    box(28, 310, 944, 122, "Qdrant search database", "", "", PALE)
    for n, (title, detail, fix) in enumerate(
        (
            ("Meaning vectors", "HNSW graph, cosine similarity", "7"),
            ("Keywords", "Sparse vectors, BM25 with rarity (IDF)", "2"),
            ("Access list", "Groups that may read each passage", "4"),
        )
    ):
        box(260 + n * 236, 328, 226, 90, title, detail, fix)
    bottom = (
        ("Question", "Plus the person's access groups", ""),
        ("Cache", "Same words and same access only", "6"),
        ("Search twice", "Top 50 by meaning, top 50 by keyword", "2, 4"),
        ("Merge", "Reciprocal rank fusion keeps 30", "2"),
        ("Rerank", "GPT-6 Luna picks the best 6", "3"),
        ("Answer", "GPT-6 Luna quotes; code checks each quote", ""),
    )
    for n, (title, detail, fix) in enumerate(bottom):
        x = 28 + n * 161
        box(x, 526, 139, 128, title, detail, fix)
        if n:
            arrow(x - 22, 590, x - 3, 590)
    arrow(28 + 2 * 161 + 70, 524, 28 + 2 * 161 + 70, 436, True)
    return (
        "<h2>How the final system works</h2>"
        '<p class="sub">Blue numbers show which of the seven problems each part solves</p>'
        '<div style="position:absolute;left:28px;top:106px"><h3>Loading documents</h3></div>'
        '<div style="position:absolute;left:28px;top:484px"><h3>Answering a question</h3></div>'
        f'<svg width="1000" height="670" style="position:absolute;left:0;top:0">'
        f"{svg(0)}{''.join(arrows)}</svg>{''.join(boxes)}<div style='height:572px'></div>"
    )


def reading() -> str:
    table = load("examples")["table"]
    source = next(d for d in documents() if d.id == table["document"])
    with pdfium.PdfDocument(SOURCE / source.department / "pdfs" / source.file) as pdf:
        page = pdf[table["page"] - 1].render(scale=2).to_pil().convert("RGB")

    def crop(top: int, bottom: int) -> str:
        buffer = io.BytesIO()
        page.crop((165, top, 1026, bottom)).save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    plain = next(row for row in table["plain_text"] if row.startswith("EE"))
    cells = next(row for row in table["layout"] if row.startswith("| EE"))
    cells = [cell.strip() for cell in cells.strip("|").split("|")]
    row = "".join(
        f'<td style="{"background:" + YELLOW if n > 6 else ""}">{cell or "&nbsp;"}</td>'
        for n, cell in enumerate(cells)
    )
    groups = "".join(
        f'<th colspan="3">{name}</th>'
        for name in ("Nationals", "EU movers", "Third-country nationals")
    )
    years = "<th>2022</th><th>2023</th><th>Diff.</th>" * 3
    mono = "font:21px/1.5 'Cascadia Mono',Consolas,monospace"
    return f"""<h2>Plain text loses the empty cells, so numbers change meaning</h2>
<p class="sub">Share of part-time contracts, EU labour mobility report, page {table["page"]}</p>
<h3 style="margin-bottom:8px">What the page shows</h3>
<img src="{crop(170, 366)}" style="width:760px;display:block">
<img src="{crop(715, 760)}" style="width:760px;display:block">
<div style="margin:24px 0 8px"><h3>What plain text extraction gives the model</h3></div>
<p style="{mono};background:{PALE};padding:8px 14px">{
        plain.replace(" 14 4 -10", f" <span style='color:{RED}'><b>14 4 -10</b></span>")
    }</p>
<p style="margin-top:6px">Nothing says there were blanks. The red figures now sit where
<b>EU movers</b> should be.</p>
<div style="margin:24px 0 8px"><h3>What the layout reader gives the model</h3></div>
<table><tr><th></th>{groups}</tr><tr><th></th>{years}</tr><tr>{row}</tr></table>
<p style="margin-top:8px">The blanks survive, so the figures stay under
<b>third-country nationals</b>.</p>"""


SHORT = {
    "morgan stanley 2024": "Morgan Stanley annual report",
    "bank of america 2024": "Bank of America annual report",
    "citigroup 2024": "Citigroup annual report",
    "jpmorgan chase 2024": "JPMorgan annual report",
    "recruitment working conditions career development": "Research careers report",
    "european network of public employment services annual": "Employment services report",
}


def result_row(number, row, note="", kind="") -> str:
    kind = "mark" if row["right_page"] else kind
    return (
        f'<div class="item {kind}"><div class="n">{number}</div><div>'
        f"{SHORT.get(row['title'], row['title'])}"
        f"<small>page {row['page']}, {note}</small></div></div>"
    )


def hybrid() -> str:
    data = load("examples")["keywords"]

    def column(mode, colour, title, how, unit) -> str:
        rows = "".join(
            result_row(n, row, f"{unit} {row['score']:.2f}")
            for n, row in enumerate(data[mode]["top"][:4], 1)
        )
        return (
            f'<div><h3 style="color:{colour}">{title}</h3>'
            f'<p style="color:{GREY};margin-bottom:10px">{how}</p>{rows}</div>'
        )

    return (
        "<h2>Meaning search missed it. Keyword search put it first.</h2>"
        f'<p class="sub">“{data["question"]}”</p><div class="cols">'
        + column("meaning", BLUE, "Meaning only", "Finds text about similar things", "cosine")
        + column("words", ORANGE, "Keywords only (BM25)", "Rewards rare, exact words", "BM25")
        + column("both", INK, "Merged (RRF)", "Uses each list’s order, not its score", "RRF")
        + "</div>"
        f'<p style="margin-top:14px"><span class="mark">&nbsp;Yellow&nbsp;</span> is a page with '
        f"the answer. Meaning search first reached one at position "
        f"{data['meaning']['first_right']}.</p>"
    )


def rerank() -> str:
    data = load("examples")["ranking"]
    before, after = data["before"][:16], data["after"]
    step, parts = 33, []
    for n, row in enumerate(before, 1):
        y = n * step - 10
        if row["right_page"]:
            parts.append(rect(0, y - 21, 330, 30, YELLOW))
        faded = INK if n in {a["was"] for a in after} else "#8b94a8"
        parts.append(text(34, y, n, 17, faded, "end", True))
        parts.append(text(46, y, f"Page {row['page']}, {row['kind']}", 16, faded))
    parts.append(line(-10, 5 * step + 1, 340, 5 * step + 1, RED, 2.5, 'stroke-dasharray="7 5"'))
    parts.append(text(328, 5 * step - 6, "top 5 ends here", 15, RED, "end"))
    for n, row in enumerate(after, 1):
        y = 30 + n * 66
        start = row["was"] * step - 16
        right = row["right_page"]
        parts.append(
            f'<path d="M332 {start} C 450 {start}, 450 {y}, 560 {y}" fill="none" '
            f'stroke="{"#e0b800" if right else LINE}" stroke-width="{6 if right else 2.5}"/>'
        )
        if right:
            parts.append(rect(562, y - 26, 382, 52, YELLOW))
        parts.append(text(590, y + 7, n, 22, INK, "middle", True))
        parts.append(text(616, y + 6, f"Page {row['page']}, {row['kind']}", 17))
        if right:
            parts.append(text(780, y + 6, f"was {row['was']}th", 17, INK, big=True))
    parts += [
        text(562, 470, "Page 25 says:", 17, INK, big=True),
        text(562, 496, "“Connects ignition transformer to ignitor.", 17),
        text(562, 520, "No substitution permitted.”", 17),
    ]
    return (
        "<h2>Reranking moved the answer from 7th to 1st</h2>"
        f'<p class="sub">“{data["question"]}”</p>'
        '<div style="display:flex;margin-bottom:12px"><h3 style="width:562px">After merging '
        "(first 16 of 30)</h3><h3>After the model reads all 30</h3></div>"
        + svg(16 * step + 6, *parts)
    )


def tradeoff() -> str:
    rows = {row["design"]: row for row in load("answers_tune")["answers"]}
    shown = (
        (FIRST, "First version", 14, 6, "start"),
        ("Better search, 5 passages", "Better search, 5 passages", 14, 6, "start"),
        ("Better search, 15 passages", "Better search, 15 passages", 14, 6, "start"),
        (FINAL, "Reranker, 6 passages (chosen)", 0, -44, "middle"),
        ("Better search, LLM reranker, 12 passages", "Reranker, 12 passages", 0, 34, "middle"),
    )

    def place(row) -> tuple[float, float]:
        return 60 + (row["p50_seconds"] - 2) / 5.4 * 880, 400 - (row["correct"] - 0.4) / 0.45 * 380

    parts = []
    for share in (0.4, 0.5, 0.6, 0.7, 0.8):
        y = 400 - (share - 0.4) / 0.45 * 380
        parts += [line(60, y, 940, y), text(50, y + 6, f"{share:.0%}", 16, GREY, "end")]
    for second in range(2, 8):
        parts.append(text(60 + (second - 2) / 5.4 * 880, 426, f"{second} s", 16, GREY, "middle"))
    for name, label, dx, dy, anchor in shown:
        x, y = place(rows[name])
        chosen = name == FINAL
        parts.append(
            f'<circle cx="{x:.0f}" cy="{y:.0f}" r="11" fill="{BLUE if chosen else GREY}"/>'
        )
        side = dx + (4 if dx else 0)
        parts.append(text(x + side, y + dy, label, 18, BLUE if chosen else INK, anchor, True))
        cost = rows[name]["usd_per_1000_questions"]
        note = f"{rows[name]['correct']:.0%} correct, ${cost:.2f} per 1,000"
        parts.append(text(x + side, y + dy + 20, note, 15, GREY, anchor))
    return (
        "<h2>Reranking adds 8 points and 2.6 seconds</h2>"
        f'<p class="sub">Correct answers against typical answer time, {rows[FIRST]["questions"]} '
        "questions used for choosing</p>" + f'<div class="halo">{svg(436, *parts)}</div>'
    )


def permissions() -> str:
    example, totals = load("examples")["permission"], load("access")["permissions"]

    def column(title, rows, total, colour, note) -> str:
        return (
            f'<div><h3 style="margin-bottom:10px;min-height:48px">{title}</h3>{rows}'
            f'<div style="border-top:3px solid {INK};padding-top:10px;margin-top:0">'
            f'<div style="font:600 30px/1.2 Bahnschrift;color:{colour}">{total}</div>{note}</div>'
            "</div>"
        )

    leak = "".join(
        f'<div class="item"><div class="n">{n}</div><div>{SHORT[row["title"]]}'
        f'<small style="color:{RED}">not Chen’s file</small></div></div>'
        for n, row in enumerate(example["no_check"], 1)
    )
    empty = "".join(
        f'<div class="item"><div class="n gone">{n}</div><div><span class="gone">'
        f"{SHORT[row['title']]}</span><small>removed</small></div></div>"
        for n, row in enumerate(example["no_check"], 1)
    )
    good = "".join(
        f'<div class="item mark"><div class="n">{n}</div><div>{SHORT[row["title"]]}'
        f"<small>page {row['page']}</small></div></div>"
        for n, row in enumerate(example["inside_search"], 1)
    )
    count = totals["searches"]
    return (
        "<h2>Filter inside the search, not after it</h2>"
        '<p class="sub">Chen may only read the Citigroup report. He asks: '
        f'“{example["question"]}”</p><div class="cols">'
        + column(
            "No check",
            leak,
            f"{totals['no_filter']['searches_with_a_leak']} of {count}",
            RED,
            "test searches leaked a file",
        )
        + column(
            "Remove forbidden results after searching",
            empty,
            f"{totals['filter_after_search']['nothing_left']} of {count}",
            RED,
            "test searches ended up empty",
        )
        + column(
            "Filter inside both searches (chosen)",
            good,
            f"{totals['filter_before_search']['searches_with_a_leak']} of {count}",
            BLUE,
            "test searches leaked or came back empty",
        )
        + "</div>"
    )


def cache() -> str:
    data = load("semantic_cache")

    def place(score) -> float:
        return 20 + (score - 0.64) / 0.36 * 900

    parts = [line(20, 150, 920, 150, INK, 2)]
    for tick in (0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0):
        x = place(tick)
        parts += [line(x, 145, x, 155, INK, 2), text(x, 176, f"{tick:.2f}", 15, GREY, "middle")]
    for key, colour, direction, base in (
        ("same_answer", BLUE, -1, 128),
        ("different_answer", RED, 1, 204),
    ):
        used: list[tuple[float, float]] = []
        for score in sorted(pair["similarity"] for pair in data[key]):
            x, y = place(score), float(base)
            while any(math.hypot(x - a, y - b) < 19 for a, b in used):
                y += direction * 19
            used.append((x, y))
            parts.append(f'<circle cx="{x:.1f}" cy="{y}" r="9" fill="{colour}"/>')
    cut = place(0.9)
    for top, bottom in ((14, 144), (184, 262)):
        parts.insert(0, line(cut, top, cut, bottom, INK, 2, 'stroke-dasharray="6 5"'))
    parts.append(text(cut + 10, 26, "reused if the cut-off is 0.90:", 16))
    parts.append(text(cut + 10, 48, "1 right answer, 5 wrong ones", 16, INK, big=True))
    parts.append(text(20, 74, "Same answer: safe to reuse", 18, BLUE, big=True))
    parts.append(text(20, 256, "Different answer: must not be reused", 18, RED, big=True))
    pair = next(p for p in data["different_answer"] if "2023" in p["questions"][1])
    return (
        "<h2>Question similarity cannot tell 2023 from 2024</h2>"
        '<p class="sub">20 pairs of questions, placed by how similar the embedding model says '
        "they are</p>"
        + svg(268, *parts)
        + f'<p style="margin-top:14px;border-left:5px solid {RED};padding-left:14px">'
        f"“{pair['questions'][0]}”<br>“{pair['questions'][1]}”<br>"
        f"Similarity <b>{pair['similarity']:.2f}</b>, higher than every pair that shares an "
        "answer.</p>"
    )


def scale() -> str:
    rows = [row for row in load("scale") if row["users"] == 16]
    sizes = sorted({row["passages"] for row in rows})

    def place(size, value) -> tuple[float, float]:
        return 80 + (math.log10(size) - 4) / 2 * 660, 340 - value / 1000 * 320

    parts = []
    for value in (0, 250, 500, 750, 1000):
        y = place(10_000, value)[1]
        parts += [line(80, y, 740, y), text(70, y + 6, f"{value:,} ms", 15, GREY, "end")]
    for size in sizes:
        x = place(size, 0)[0]
        parts.append(text(x, 368, f"{size:,}", 16, GREY, "middle"))
    parts.append(text(410, 394, "passages in the index", 16, GREY, "middle"))
    for method, colour, label in (
        ("full scan", GREY, "Compare with everything"),
        ("HNSW, ef 128", BLUE, "HNSW index"),
    ):
        found = {row["passages"]: row for row in rows if row["method"] == method}
        points = [place(size, found[size]["p95_ms"]) for size in sizes]
        parts.append(
            f'<polyline points="{" ".join(f"{x:.0f},{y:.0f}" for x, y in points)}" fill="none" '
            f'stroke="{colour}" stroke-width="4"/>'
        )
        parts += [f'<circle cx="{x:.0f}" cy="{y:.0f}" r="7" fill="{colour}"/>' for x, y in points]
        x, y = points[-1]
        parts.append(
            text(x + 16, y + 2, f"{found[sizes[-1]]['p95_ms']:.0f} ms", 24, colour, big=True)
        )
        parts.append(text(x + 16, y + 22, label, 15, colour))
        parts.append(
            text(x + 16, y - 24, f"finds {found[sizes[-1]]['recall']:.1%}", 15, colour)
            if method != "full scan"
            else text(x + 16, y + 42, "finds 100%", 15, colour)
        )
    return (
        "<h2>The index barely matters at 10,000 passages. At a million it does.</h2>"
        '<p class="sub">Search time that 95% of searches beat, with 16 people searching at once '
        "on one laptop</p>" + svg(404, *parts)
    )


def main() -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    figures = (
        results,
        architecture,
        reading,
        hybrid,
        rerank,
        tradeoff,
        permissions,
        cache,
        scale,
    )
    with sync_playwright() as play:
        browser = play.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 1000, "height": 800}, device_scale_factor=2)
        for draw in figures:
            page.set_content(f'<style>{STYLE}</style><div id="page">{draw()}</div>')
            page.locator("#page").screenshot(path=IMAGES / f"{draw.__name__}.png")
            print(draw.__name__)
        browser.close()


if __name__ == "__main__":
    main()
