"""Draws the README images from the result files, so pictures and measurements always agree."""

import json

from playwright.sync_api import sync_playwright

from rag.data import ROOT

RESULTS, IMAGES = ROOT / "docs" / "results", ROOT / "docs" / "images"
BASIC, CHOSEN = "Basic RAG", "Better search, LLM reranker, 6 passages"
STYLE = """
* { box-sizing: border-box; margin: 0 }
body { font: 17px/1.4 'Segoe UI', Arial, sans-serif; color: #1d2733; background: #fff;
  width: 1280px }
#page { padding: 34px 40px }
h2 { font-size: 25px; font-weight: 650; margin-bottom: 4px }
.sub { color: #5b6875; margin-bottom: 24px }
.row { display: flex; align-items: stretch }
.lane { border-radius: 14px; padding: 18px 20px 22px; margin-bottom: 18px }
.before { background: #f3f5f7 } .after { background: #e9f5f2 }
.lane h3 { font-size: 16px; margin-bottom: 14px; font-weight: 650 }
.box { flex: 1; background: #fff; border: 1.5px solid #c8d0d8; border-radius: 10px; padding: 12px;
  position: relative; font-size: 14px; color: #5b6875; min-width: 0 }
.box b { display: block; font-size: 16px; color: #1d2733; margin-bottom: 3px; line-height: 1.25 }
.new { border: 2px solid #0f7b6c }
.badge { position: absolute; top: -13px; right: -9px; width: 27px; height: 27px; border-radius: 50%;
  background: #0f7b6c; color: #fff; font-weight: 700; font-size: 15px; text-align: center;
  line-height: 27px }
.arrow { width: 28px; text-align: center; align-self: center; color: #7b8794; font-size: 21px }
.cards { display: flex; gap: 16px }
.card { flex: 1; border: 1.5px solid #d9dfe5; border-radius: 14px; padding: 20px }
.card .name { color: #5b6875; min-height: 48px }
.card .old { font-size: 25px; color: #7b8794 } .card .now { font-size: 42px; font-weight: 700 }
.good { color: #0f7b6c } .cost { color: #a65300 }
.bar { height: 34px; display: flex; border-radius: 6px; overflow: hidden; flex: 1;
  background: #eef1f4 }
.bar div { color: #fff; font-size: 15px; font-weight: 600; line-height: 34px; text-align: center }
.line { display: flex; align-items: center; margin-bottom: 13px }
.line .label { width: 330px; padding-right: 16px } .line .end { width: 215px; padding-left: 18px }
.key span { margin-right: 24px } .key i { display: inline-block; width: 14px; height: 14px;
  border-radius: 3px; margin-right: 7px; vertical-align: -1px }
.note { color: #5b6875; margin-top: 16px; font-size: 15px }
.people { display: flex; flex-wrap: wrap; gap: 4px; width: 250px; margin: 12px auto }
.people i { width: 20px; height: 20px; border-radius: 4px }
"""
GREEN, AMBER, RED, GREY = "#0f7b6c", "#d99a2b", "#c4472b", "#8c98a4"


def load(name: str):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def boxes(*items) -> str:
    parts = []
    for title, detail, number in items:
        badge = f'<span class="badge">{number}</span>' if number else ""
        extra = " new" if number else ""
        parts.append(f'<div class="box{extra}">{badge}<b>{title}</b>{detail}</div>')
    return '<div class="row">' + '<div class="arrow">→</div>'.join(parts) + "</div>"


def architecture() -> str:
    return f"""<h2>What changed</h2>
<p class="sub">Green boxes are new. The numbers match the problems explained in the README.</p>
<div class="lane before"><h3>Before: basic RAG</h3>{
        boxes(
            ("PDF text", "Words only", 0),
            ("Cut every 200 words", "Ignores tables and headings", 0),
            ("Search by meaning", "No permission check", 0),
            ("Top 5 passages", "In search order", 0),
            ("LLM writes answer", "Cites passages", 0),
        )
    }</div>
<div class="lane after"><h3>After: when a document is added or changed</h3>{
        boxes(
            ("PDF", "Text, tables, scans, diagrams", 0),
            ("Layout reader", "Docling keeps tables and headings", 4),
            ("Picture reader", "Vision model describes diagrams and scans", 4),
            ("Splitter", "One page per passage. ID comes from the content", 5),
            ("Search index", "Qdrant: meaning, exact words, who may read", 3),
        )
    }</div>
<div class="lane after" style="margin-bottom:0"><h3>After: when someone asks a question</h3>{
        boxes(
            ("Question", "With the person's access groups", 0),
            ("Safe cache", "Same words, same access, nothing changed", 7),
            ("Two searches, merged", "Meaning and exact words", 2),
            ("Permission filter", "Runs inside both searches", 3),
            ("LLM reranker", "Best 6 of 30. Falls back to 15 unranked", 1),
            ("Answer and proof", "Code checks each quote against the page", 6),
        )
    }</div>"""


def scorecard() -> str:
    old, new = (next(a for a in load("answers_final")["answers"] if a["design"] == name)
                for name in (BASIC, CHOSEN))  # fmt: skip
    codes = load("search_codes")
    cards = (
        ("Correct answers", f"{old['correct']:.0%}", f"{new['correct']:.0%}", "good"),
        ("Wrong answers", f"{old['wrong']:.0%}", f"{new['wrong']:.0%}", "good"),
        (
            f"Exact codes found in top 5 (of {codes['codes']})",
            codes["found_in_top_5_meaning"],
            codes["found_in_top_5_both"],
            "good",
        ),
        (
            "Typical answer time",
            f"{old['p50_seconds']:.1f} s",
            f"{new['p50_seconds']:.1f} s",
            "cost",
        ),
        (
            "Model cost per 1,000 questions",
            f"${old['usd_per_1000_questions']:.2f}",
            f"${new['usd_per_1000_questions']:.2f}",
            "cost",
        ),
    )
    body = "".join(
        f'<div class="card"><div class="name">{name}</div><div class="old">{a} →</div>'
        f'<div class="now {kind}">{b}</div></div>'
        for name, a, b, kind in cards
    )
    return (
        f'<h2>Before and after</h2><p class="sub">{new["questions"]} questions that were not used '
        f"while building, plus a separate test of exact codes. Orange shows the cost.</p>"
        f'<div class="cards">{body}</div>'
    )


def designs() -> str:
    names = {
        "Basic RAG": "Basic RAG",
        "Better search, 5 passages": "Better search, 5 passages",
        "Better search, 15 passages": "Better search, 15 passages",
        CHOSEN: "<b>LLM reranker, 6 passages (chosen)</b>",
        "Better search, LLM reranker, 12 passages": "LLM reranker, 12 passages",
    }
    kinds = (("correct", GREEN), ("partial", AMBER), ("no_answer", GREY), ("wrong", RED))
    lines, rows = "", {row["design"]: row for row in load("answers_tune")["answers"]}
    for design, label in names.items():
        row = rows[design]
        parts = "".join(
            f'<div style="width:{row[k] * 100}%;background:{c}">'
            f"{f'{row[k]:.0%}' if row[k] > 0.045 else ''}</div>"
            for k, c in kinds
        )
        lines += (
            f'<div class="line"><div class="label">{label}</div><div class="bar">{parts}</div>'
            f'<div class="end">{row["p50_seconds"]:.1f} s, '
            f"${row['usd_per_1000_questions']:.2f} per 1,000</div></div>"
        )
    words = {"correct": "Correct", "partial": "Partly", "no_answer": "Not found", "wrong": "Wrong"}
    key = "".join(f'<span><i style="background:{c}"></i>{words[k]}</span>' for k, c in kinds)
    count = rows[BASIC]["questions"]
    return (
        f'<h2>Which design answers best?</h2><p class="sub">{count} questions used for choosing. '
        f"Right: typical time and model cost.</p>{lines}"
        f'<div class="key" style="margin-left:330px">{key}</div>'
    )


def permissions() -> str:
    data = load("access")["permissions"]
    total = data["searches"]

    def panel(title: str, key: str, bad: int, colour: str, text: str) -> str:
        filled = round(bad / total * 100)
        dots = "".join(
            f'<i style="background:{colour if n < filled else "#bfe0d9"}"></i>' for n in range(100)
        )
        return (
            f'<div class="card" style="text-align:center"><b style="font-size:19px">{title}</b>'
            f'<div class="people">{dots}</div><div style="font-size:30px;font-weight:700;'
            f'color:{colour if bad else GREEN}">{bad} of {total}</div>'
            f'<div class="name">{text}</div></div>'
        )

    none, late, early = (
        data[k] for k in ("no_filter", "filter_after_search", "filter_before_search")
    )
    return (
        '<h2>Where the permission check goes matters</h2><p class="sub">Four analysts each ask '
        "249 finance questions. Each may read only one bank's report.</p>"
        '<div class="cards">'
        + panel("No check", "a", none["searches_with_a_leak"], RED, "searches show a rival's file")
        + panel("Check after search", "b", late["nothing_left"], AMBER, "searches end up empty")
        + panel(
            "Check inside search",
            "c",
            early["searches_with_a_leak"] + early["nothing_left"],
            RED,
            "searches leak or end up empty",
        )
        + "</div>"
    )


def scale() -> str:
    rows = load("scale")
    # Below 20,000 passages the database scans everything, so there is nothing to compare.
    sizes = sorted({row["passages"] for row in rows if row["share_in_hnsw_index"]})
    methods = (
        ("full scan", "Compare with everything", GREY),
        ("HNSW, ef 128", "HNSW index", GREEN),
        ("HNSW, ef 128, 1% permitted", "HNSW index, person may read 1%", "#5aa89c"),
    )
    top = max(r["p95_ms"] for r in rows if r["users"] == 16 and r["method"] == "full scan")
    body = ""
    for size in sizes:
        body += f'<p style="font-weight:650;margin:16px 0 8px">{size:,} passages</p>'
        for method, label, colour in methods:
            row = next(
                r
                for r in rows
                if r["passages"] == size and r["method"] == method and r["users"] == 16
            )
            width = max(row["p95_ms"] / top * 100, 0.4)
            body += (
                f'<div class="line" style="margin-bottom:6px"><div class="label">{label}</div>'
                f'<div class="bar" style="height:24px;background:none"><div style="width:{width}%;'
                f'background:{colour};border-radius:4px"></div></div>'
                f'<div class="end"><b>{row["p95_ms"]:,.0f} ms</b>, finds {row["recall"]:.1%}</div>'
                "</div>"
            )
    return (
        '<h2>When is a search index worth it?</h2><p class="sub">Search time with 16 people at '
        "once (95% of searches are faster than this), on one laptop.</p>" + body
    )


def main() -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as play:
        browser = play.chromium.launch(channel="msedge")
        page = browser.new_page(viewport={"width": 1280, "height": 800}, device_scale_factor=1.5)
        for draw in (architecture, scorecard, designs, permissions, scale):
            page.set_content(f'<style>{STYLE}</style><div id="page">{draw()}</div>')
            page.locator("#page").screenshot(path=IMAGES / f"{draw.__name__}.png")
            print(draw.__name__)
        browser.close()


if __name__ == "__main__":
    main()
