"""Build ``report.pdf`` from ``report.md``.

Optional helper -- the rendered ``report.pdf`` is committed, so this script is
only needed if the Markdown source is edited.  It converts the Markdown to a
styled HTML document (python-markdown) and prints it to PDF with headless
Chrome/Edge through Playwright (page numbers in the footer, A4, print CSS).

Requirements (in addition to the main project requirements)::

    pip install markdown playwright

A locally installed Chrome or Edge is used, so no browser needs to be
downloaded.  Usage::

    python report/build_pdf.py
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


def markdown_to_html(md_text: str) -> str:
    body = markdown.markdown(
        md_text,
        extensions=["tables", "md_in_html", "attr_list", "sane_lists"],
        output_format="html5",
    )
    return (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<base href=\"{REPORT_DIR.as_uri()}/\">"
        "<title>JC4001 Federated Learning Report</title>"
        f"<style>{CSS}</style></head><body>\n{body}\n</body></html>"
    )


def main() -> int:
    md_text = MD_PATH.read_text(encoding="utf-8")
    if "[[" in md_text and "]]" in md_text:
        leftovers = [line.strip()[:90] for line in md_text.splitlines() if "[[" in line]
        raise SystemExit("Unresolved placeholders in report.md:\n  " + "\n  ".join(leftovers))

    html = markdown_to_html(md_text)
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
                path=str(PDF_PATH),
                format="A4",
                print_background=True,
                display_header_footer=True,
                header_template=HEADER,
                footer_template=FOOTER,
                margin={"top": "12mm", "bottom": "11mm", "left": "14mm", "right": "14mm"},
            )
            browser.close()
    print(f"Wrote {PDF_PATH} ({PDF_PATH.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())




