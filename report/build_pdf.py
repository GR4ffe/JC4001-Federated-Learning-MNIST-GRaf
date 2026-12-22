"""Build the PDF reports from their Markdown sources (IEEE two-column layout).

Optional helper -- the rendered PDFs are committed, so this script is only
needed if a Markdown source is edited.  It converts the Markdown to a styled
HTML document (python-markdown) laid out like an IEEE conference paper
(US Letter, two columns, Times body text, Roman section numbers in the English
version, ``Fig.``/``TABLE`` captions, full-width figures, tables and listings)
and prints it to PDF with headless Chrome/Edge through Playwright.

Requirements (in addition to the main project requirements)::

    pip install markdown playwright

A locally installed Chrome or Edge is used, so no browser needs to be
downloaded.  Usage::

    python report/build_pdf.py                  # report.md  -> report.pdf  (English)
    python report/build_pdf.py report_zh.md     # report_zh.md -> report_zh.pdf (Chinese layout)
    python report/build_pdf.py any.md --zh      # force the Chinese layout/footer
"""
from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path

import markdown

REPORT_DIR = Path(__file__).resolve().parent
MD_PATH = REPORT_DIR / "report.md"
PDF_PATH = REPORT_DIR / "report.pdf"

# ---------------------------------------------------------------------------
# IEEE-style layout (US Letter, two columns)
# ---------------------------------------------------------------------------
CSS = r"""
@page { size: Letter; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body {
  font-family: "Times New Roman", Times, "Liberation Serif", serif;
  font-size: 10pt;
  line-height: 1.12;
  color: #000;
  margin: 0;
  hyphens: auto;
}
p { margin: 0; }

.titleblock { text-align: center; margin: 0 0 13pt; }
.courseline { font-size: 9pt; font-style: italic; margin: 0 0 8pt; }
h1.title { font-size: 21pt; font-weight: normal; line-height: 1.14; margin: 0 0 9pt; }
.authorline { font-size: 11pt; margin: 0; }
.authorline.small { font-size: 8pt; margin-top: 2pt; line-height: 1.3; }

.columns { column-count: 2; column-gap: 0.2in; text-align: justify; hyphens: auto; }
.columns > p { margin: 0; text-indent: 0; }
.columns > p + p { text-indent: 0.18in; }

h2 { font-size: 10pt; font-weight: normal; font-variant: small-caps; text-align: center;
     margin: 8.5pt 0 2.5pt; line-height: 1.15; break-after: avoid-column; }
h3 { font-size: 10pt; font-weight: normal; font-style: italic;
     margin: 5.5pt 0 1.5pt; line-height: 1.15; break-after: avoid-column; }
h2 + p, h3 + p { text-indent: 0; }

.eq { column-span: all; text-align: center; margin: 5pt 0 6pt; font-size: 9.8pt; line-height: 1.2; }
.eq i { font-style: italic; }

pre.algorithm, pre.log, pre.cmd, pre.tree {
  column-span: all;
  font-family: Consolas, "Courier New", monospace;
  font-size: 7.4pt;
  line-height: 1.32;
  white-space: pre;
  background: #fff;
  border-top: 0.7px solid #000;
  border-bottom: 0.7px solid #000;
  padding: 4pt 2pt;
  margin: 5pt 0 6pt;
  break-inside: avoid;
}
span.cm { color: #444; font-style: italic; }

.tbl { margin: 5pt 0 6pt; break-inside: avoid; }
.tbl.wide { column-span: all; }
table { width: 100%; border-collapse: collapse; font-size: 7.4pt; line-height: 1.16; margin: 0; }
.tbl.wide table { font-size: 7.9pt; }
thead { display: table-header-group; }
th { border-top: 1.2px solid #000; border-bottom: 0.7px solid #000; padding: 1.7pt 3pt;
     text-align: left; font-weight: bold; vertical-align: bottom; }
td { padding: 1.5pt 3pt; vertical-align: top; }
tr:last-child td { border-bottom: 1.2px solid #000; }
table tr { break-inside: avoid; }

.columns p.tabcap { text-indent: 0; text-align: center; margin: 5pt 0 3pt; font-size: 7.8pt;
                    line-height: 1.22; break-after: avoid; }
.tabcap .tnum { display: block; font-size: 8pt; font-variant: small-caps; }
.tabcap .ttl { display: block; font-variant: small-caps; }

figure { margin: 5pt 0 4pt; text-align: center; break-inside: avoid; }
figure.wide { column-span: all; margin: 6pt 0; }
figure img { max-width: 100%; height: auto; display: block; margin: 0 auto; }
.f-arch img { width: 74%; }
.f-dist img { width: 80%; }
.f-cen img { width: 68%; }
.f-bar img { width: 96%; }
figcaption { font-size: 7.9pt; text-align: justify; margin-top: 2pt; line-height: 1.22; }

.figblock.wide { column-span: all; margin: 6pt 0 5pt; break-inside: avoid; }
.figgrid { display: grid; grid-template-columns: 1fr 1fr; column-gap: 0.25in; row-gap: 3pt; }
.subfig img { width: 94%; height: auto; display: block; margin: 0 auto; }
.subcap { font-size: 8pt; text-align: center; margin-top: 1pt; line-height: 1.15; }
.columns p.figcap { text-indent: 0; font-size: 7.9pt; text-align: justify; margin: 3pt 0 0; line-height: 1.22; }

.refs p { font-size: 8.3pt; padding-left: 12pt; text-indent: -12pt; margin: 0 0 2.4pt;
          text-align: left; line-height: 1.24; }
.columns p.wordcount { text-indent: 0; text-align: right; font-size: 8.5pt; margin: 2pt 0 0; }
code { font-family: Consolas, "Courier New", monospace; font-size: 8.3pt; }
"""

# Overrides appended after CSS when a Chinese source is rendered: CJK fonts,
# generous line height for Han characters, no automatic hyphenation.
CSS_ZH = r"""
body { font-family: "Times New Roman", "SimSun", "Songti SC", "Noto Serif CJK SC", serif;
       font-size: 9.8pt; line-height: 1.44; hyphens: manual; }
.courseline { font-family: "SimHei", "Microsoft YaHei", sans-serif; font-style: normal; font-size: 9pt; }
h1.title { font-family: "SimHei", "Microsoft YaHei", sans-serif; font-size: 19pt; font-weight: bold;
           line-height: 1.34; }
.authorline { font-family: "SimSun", serif; font-size: 10.5pt; }
.authorline.small { font-family: "SimSun", serif; font-size: 8pt; line-height: 1.5; }
h2 { font-family: "SimHei", "Microsoft YaHei", sans-serif; font-variant: normal; font-weight: bold;
     font-size: 10.2pt; margin: 9pt 0 3pt; }
h3 { font-family: "SimHei", "Microsoft YaHei", sans-serif; font-style: normal; font-weight: bold;
     font-size: 9.8pt; margin: 6pt 0 2pt; }
table, th, td { font-family: "Times New Roman", "SimSun", serif; }
table { font-size: 7.6pt; line-height: 1.35; }
.tbl.wide table { font-size: 8pt; }
th { font-family: "SimHei", "Microsoft YaHei", "Times New Roman", sans-serif; font-weight: normal; }
.columns p.tabcap { font-size: 8pt; line-height: 1.4; }
.tabcap .tnum { font-family: "SimHei", "Microsoft YaHei", sans-serif; font-variant: normal; font-size: 8.2pt; }
.tabcap .ttl { font-variant: normal; }
figcaption, .subcap, .columns p.figcap { font-family: "SimSun", "Times New Roman", serif;
    font-size: 8.1pt; line-height: 1.38; }
.refs p { font-size: 8.2pt; line-height: 1.38; }
.columns p.wordcount { font-size: 8.4pt; }
pre.algorithm, pre.log, pre.cmd, pre.tree, code { font-family: Consolas, "Courier New", "SimSun", monospace; }
pre.algorithm, pre.log, pre.cmd, pre.tree { font-size: 7.2pt; }
"""

FOOTER = (
    '<div style="width:100%; font-family:\'Times New Roman\',serif; font-size:9px; color:#000; '
    'text-align:center;">Page <span class="pageNumber"></span> of '
    '<span class="totalPages"></span></div>'
)
FOOTER_ZH = (
    '<div style="width:100%; font-family:\'SimSun\',\'Microsoft YaHei\',serif; font-size:9px; color:#000; '
    'text-align:center;">第 <span class="pageNumber"></span> 页，共 '
    '<span class="totalPages"></span> 页</div>'
)
HEADER = '<div></div>'

# Tables printed across both columns (the others fit inside one 3.5-inch column).
WIDE_TABLES = {1, 3, 4, 6}


def to_roman(n: int) -> str:
    vals = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
            (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s
            n -= v
    return out


def ieee_headings(md_text: str) -> str:
    """Turn ``## 1. Title`` / ``### 2.3 Title`` into IEEE numbering (I., A., ...)."""
    out = []
    sec = 0
    sub = 0
    for line in md_text.splitlines():
        m = re.match(r"^## (\d+)\.\s+(.+?)\s*$", line)
        if m:
            sec += 1
            sub = 0
            out.append(f"## {to_roman(sec)}. {m.group(2)}")
            continue
        m = re.match(r"^### (\d+)\.(\d+)\s+(.+?)\s*$", line)
        if m:
            sub += 1
            out.append(f"### {chr(64 + sub)}. {m.group(3)}")
            continue
        out.append(line)
    return "\n".join(out)


FIG_CLASSES = {
    "architecture": "wide f-arch",
    "data_distribution": "wide f-dist",
    "centralized_curves": "wide f-cen",
    "comparison_bar": "f-bar",
}


def stretch_layout(html: str, zh: bool) -> str:
    """Apply IEEE two-column structure to the Markdown-generated HTML."""
    # 1) drop the width percentages that were tuned for the single-column layout;
    #    widths are now set per figure in CSS.
    html = re.sub(r'\s*style="width:\s*\d+%;"', "", html)

    # 2) figures: wide ones span both columns, the small bar chart stays in-column.
    def _figure(m: re.Match) -> str:
        name = m.group(1)
        cls = FIG_CLASSES.get(name)
        if cls is None:
            raise RuntimeError(f"unexpected figure file: {name}")
        return f'<figure class="{cls}">\n  <img src="figures/{name}.png"'

    html, n_fig = re.subn(r'<figure>\s*<img src="figures/([A-Za-z0-9_]+)\.png"', _figure, html)
    if n_fig != 4:
        raise RuntimeError(f"expected 4 figures, marked {n_fig}")

    # 3) the 2x2 panel grids (figgrid + figcap) become one spanning block.
    html, n_grid = re.subn(
        r'<div class="figgrid">(.*?)</div>\s*<p class="figcap">(.*?)</p>',
        r'<div class="wide figblock"><div class="figgrid">\1</div><p class="figcap">\2</p></div>',
        html,
        flags=re.S,
    )
    if n_grid != 2:
        raise RuntimeError(f"expected 2 figure grids, wrapped {n_grid}")

    # 4) tables: caption and table in one unbreakable block; wide ones span.
    def _table(m: re.Match) -> str:
        cap, body = m.group(1), m.group(2)
        mm = re.match(r"\s*<b>表\s*(\d+)\.</b>\s*(.*)", cap, re.S) if zh else \
            re.match(r"\s*<b>Table\s*(\d+)\.</b>\s*(.*)", cap, re.S)
        if not mm:
            raise RuntimeError(f"unrecognised table caption: {cap[:80]!r}")
        num = int(mm.group(1))
        rest = mm.group(2).strip()
        tnum = f"表 {num}" if zh else f"TABLE {to_roman(num)}"
        newcap = f'<p class="tabcap"><span class="tnum">{tnum}</span><span class="ttl">{rest}</span></p>'
        cls = "tbl wide" if num in WIDE_TABLES else "tbl"
        return f'<div class="{cls}">{newcap}<table>{body}</table></div>'

    html, n_tbl = re.subn(r'<p class="tabcap">(.*?)</p>\s*<table>(.*?)</table>', _table, html, flags=re.S)
    if n_tbl != 6:
        raise RuntimeError(f"expected 6 tables, wrapped {n_tbl}")

    # 5) English IEEE conventions: "Fig. 1", "TABLE IV".
    if not zh:
        html = re.sub(r"\bTable (\d+)\b", lambda m: f"TABLE {to_roman(int(m.group(1)))}", html)
        html = re.sub(r"Figure (\d+[a-z]?)", r"Fig. \1", html)

    # 6) everything after the title block flows in the two-column container.
    idx = html.find("<h2")
    if idx < 0:
        raise RuntimeError("no level-2 heading found")
    html = html[:idx] + '\n<div class="columns">\n' + html[idx:] + "\n</div>\n"
    return html


def find_browser() -> str | None:
    """Return the path of a locally installed Chromium-based browser, if found."""
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def markdown_to_html(md_text: str, zh: bool = False) -> str:
    source = md_text if zh else ieee_headings(md_text)
    body = markdown.markdown(
        source,
        extensions=["tables", "md_in_html", "attr_list", "sane_lists"],
        output_format="html5",
    )
    body = stretch_layout(body, zh)
    css = CSS + (CSS_ZH if zh else "")
    lang = "zh-CN" if zh else "en"
    title = "JC4001 联邦学习实验报告（中文译本）" if zh else "JC4001 Federated Learning Report"
    return (
        f"<!DOCTYPE html>\n<html lang=\"{lang}\"><head><meta charset=\"utf-8\">"
        f"<base href=\"{REPORT_DIR.as_uri()}/\">"
        f"<title>{title}</title>"
        f"<style>{css}</style></head><body>\n{body}\n</body></html>"
    )


def main() -> int:
    args = [a for a in sys.argv[1:]]
    force_zh = "--zh" in args
    args = [a for a in args if a != "--zh"]
    md_path = REPORT_DIR / "report.md"
    if args:
        cand = Path(args[0])
        if not cand.is_absolute():
            cand = cand if cand.exists() else REPORT_DIR / cand
        md_path = cand
    md_path = md_path.resolve()
    pdf_path = md_path.with_suffix(".pdf")
    zh = force_zh or md_path.stem.endswith("_zh")

    md_text = md_path.read_text(encoding="utf-8-sig")
    if "[[" in md_text and "]]" in md_text:
        leftovers = [line.strip()[:90] for line in md_text.splitlines() if "[[" in line]
        raise SystemExit(f"Unresolved placeholders in {md_path.name}:\n  " + "\n  ".join(leftovers))

    html = markdown_to_html(md_text, zh=zh)
    if os.environ.get("KEEP_HTML"):
        Path(os.environ["KEEP_HTML"]).write_text(html, encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        html_path = Path(tmp) / "report.html"
        html_path.write_text(html, encoding="utf-8")

        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            exe = find_browser()
            browser = p.chromium.launch(executable_path=exe, headless=True) if exe else p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(html_path.resolve().as_uri(), wait_until="load")
            page.emulate_media(media="print")
            page.pdf(
                path=str(pdf_path),
                format="Letter",
                print_background=True,
                display_header_footer=True,
                header_template=HEADER,
                footer_template=FOOTER_ZH if zh else FOOTER,
                margin={"top": "0.75in", "bottom": "1in", "left": "0.625in", "right": "0.625in"},
            )
            browser.close()
    print(f"Wrote {pdf_path} ({pdf_path.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())



