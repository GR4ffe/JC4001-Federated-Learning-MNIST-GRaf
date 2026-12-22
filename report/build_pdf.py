"""Build the PDF reports from their Markdown sources.

Optional helper -- the rendered PDFs are committed, so this script is only
needed if a Markdown source is edited.  It converts the Markdown to a styled
HTML document (python-markdown) and prints it to PDF with headless
Chrome/Edge through Playwright (page numbers in the footer, A4, print CSS).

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
import sys
import tempfile
from pathlib import Path

import markdown

REPORT_DIR = Path(__file__).resolve().parent
MD_PATH = REPORT_DIR / "report.md"
PDF_PATH = REPORT_DIR / "report.pdf"

CSS = r"""
@page { size: A4; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 8.8pt;
  line-height: 1.26;
  color: #1a1a1a;
  margin: 0;
  hyphens: auto;
}
p { margin: 0 0 3.2pt; text-align: justify; }

.titleblock {
  text-align: center;
  border-bottom: 2.2px solid #1f3a5f;
  padding-bottom: 7pt;
  margin-bottom: 10pt;
}
.courseline { font-size: 8.6pt; letter-spacing: .06em; text-transform: uppercase; color: #1f3a5f; margin-bottom: 4pt; }
h1.title { font-size: 17.5pt; line-height: 1.2; margin: 0 0 5pt; color: #10233a; font-weight: 700; }
.authorline { font-size: 9.8pt; margin-top: 1pt; }
.authorline.small { font-size: 8.2pt; color: #444; }

h2 { font-size: 11.6pt; color: #1f3a5f; border-bottom: 0.8px solid #b8c4d4; padding-bottom: 1.5pt;
     margin: 8pt 0 3pt; page-break-after: avoid; }
h3 { font-size: 9.8pt; color: #1f3a5f; margin: 6pt 0 2pt; page-break-after: avoid; }
h2 + p, h3 + p { margin-top: 0; }

.eq { text-align: center; margin: 5pt 0 6pt; font-size: 9.8pt; }
.eq i { font-style: italic; }

pre.algorithm, pre.log, pre.cmd, pre.tree {
  font-family: Consolas, "Courier New", monospace;
  font-size: 7.8pt;
  line-height: 1.3;
  background: #f7f9fb;
  border: 1px solid #d5dde6;
  border-left: 3px solid #1f3a5f;
  padding: 4.5pt 7pt;
  white-space: pre-wrap;
  page-break-inside: avoid;
  margin: 3pt 0 5pt;
}
pre.log, pre.cmd, pre.tree { border-left-color: #8a99ab; font-size: 7.4pt; }
pre.tree { background: #fafafa; }
span.cm { color: #66707c; font-style: italic; }

table { width: 100%; border-collapse: collapse; font-size: 7.6pt; margin: 2pt 0 6pt; }
thead { display: table-header-group; }
th { background: #eef2f7; border-top: 1.4px solid #1f3a5f; border-bottom: 1px solid #1f3a5f;
     padding: 1.6pt 4pt; text-align: left; font-weight: 700; }
td { border-bottom: 0.5px solid #c9d2dc; padding: 1.6pt 4pt; vertical-align: top; }
tr:last-child td { border-bottom: 1.4px solid #1f3a5f; }
table tr { page-break-inside: avoid; }

p.tabcap { font-size: 8.3pt; margin: 7pt 0 1.5pt; text-align: left; page-break-after: avoid; color: #1a1a1a; }

figure { margin: 5pt 0 6pt; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 8.2pt; text-align: justify; color: #2b2b2b; margin-top: 2pt; line-height: 1.3; }

.figgrid { display: grid; grid-template-columns: 1fr 1fr; column-gap: 8pt; row-gap: 1pt;
           page-break-inside: avoid; margin: 4pt 0 0; }
.subfig img { width: 86%; }
.subcap { font-size: 7.7pt; color: #333; text-align: center; margin-top: 0.5pt; }
p.figcap { font-size: 8.2pt; text-align: justify; margin: 1pt 0 7pt; line-height: 1.3; page-break-before: avoid; }

p.figcap + p.tabcap, p.figcap + p { margin-top: 4pt; }
.refs p { padding-left: 14pt; text-indent: -14pt; margin-bottom: 2.6pt; font-size: 8.4pt; text-align: left; line-height: 1.28; }
p.wordcount { text-align: right; font-size: 8.6pt; margin-top: 0.5pt; margin-bottom: 0; }
.small { font-size: 8.2pt; color: #444; }
code { font-family: Consolas, "Courier New", monospace; font-size: 8pt; background: #f3f5f7; padding: 0 1pt; }
"""

FOOTER = (
    '<div style="width:100%; font-family:Georgia,serif; font-size:8px; color:#66707c; '
    'text-align:center;">Page <span class="pageNumber"></span> of '
    '<span class="totalPages"></span></div>'
)
HEADER = '<div></div>'

# Overrides appended after CSS when a Chinese source is rendered: CJK fonts,
# a slightly larger body and a more generous line height.
CSS_ZH = r"""
body { font-family: Georgia, "Times New Roman", "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif;
       font-size: 9.7pt; line-height: 1.58; }
p { margin: 0 0 4pt; }
h1.title { font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif;
           font-size: 17pt; line-height: 1.34; }
h2, h3 { font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif; }
h2 { font-size: 12pt; margin: 11pt 0 4pt; }
h3 { font-size: 10.3pt; margin: 8pt 0 3pt; }
.courseline { font-size: 8.8pt; }
.authorline.small { font-size: 8.4pt; line-height: 1.45; }
table { font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif; font-size: 8.3pt; }
th, td { padding: 2pt 4pt; }
figcaption, p.figcap, p.tabcap, .subcap, p.wordcount, .small {
  font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif; }
figcaption, p.figcap { font-size: 8.3pt; line-height: 1.5; }
p.tabcap { font-size: 8.5pt; line-height: 1.5; }
pre.algorithm, pre.log, pre.cmd, pre.tree, code {
  font-family: Consolas, "Courier New", "Microsoft YaHei", monospace; }
.refs p { font-family: Georgia, "Times New Roman", "Microsoft YaHei", serif; font-size: 8.5pt; line-height: 1.36; }
.figgrid { row-gap: 2pt; }
p.figcap { margin: 2pt 0 8pt; }
"""
FOOTER_ZH = (
    '<div style="width:100%; font-family:\'Microsoft YaHei\',Georgia,serif; font-size:8px; color:#66707c; '
    'text-align:center;">第 <span class="pageNumber"></span> 页，共 '
    '<span class="totalPages"></span> 页</div>'
)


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
    body = markdown.markdown(
        md_text,
        extensions=["tables", "md_in_html", "attr_list", "sane_lists"],
        output_format="html5",
    )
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
                format="A4",
                print_background=True,
                display_header_footer=True,
                header_template=HEADER,
                footer_template=FOOTER_ZH if zh else FOOTER,
                margin={"top": "12mm", "bottom": "11mm", "left": "14mm", "right": "14mm"},
            )
            browser.close()
    print(f"Wrote {pdf_path} ({pdf_path.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())




