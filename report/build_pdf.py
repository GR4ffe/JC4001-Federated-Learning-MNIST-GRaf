"""Build the PDF reports from their Markdown sources (IEEE two-column layout).

Optional helper -- the rendered PDFs are committed, so this script is only
needed if a Markdown source is edited.  It converts the Markdown to a styled
HTML document (python-markdown), lays it out as an IEEE-style two-column paper
(US Letter; Times body text; Roman section numbers in the English version;
``Fig.``/``TABLE`` captions) and prints it to PDF with headless Chrome/Edge
through Playwright.

Layout strategy
---------------
Chromium's own CSS multi-column fragmentation with ``column-span: all`` is
unreliable once several full-width blocks share a page (it arranges content
in horizontal bands, so reading a column top-to-bottom jumps between sections).
Instead the script paginates the document itself: every block is measured at
column width in a real browser, blocks are assigned to pages and columns, and
the result is emitted as explicit pages (full-width blocks at the top of a
page, then two independent columns read left-then-right).  Reading order is
therefore exact and reproducible.

Requirements (in addition to the main project requirements)::

    pip install markdown beautifulsoup4 playwright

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
import time
from pathlib import Path

import markdown
from bs4 import BeautifulSoup

REPORT_DIR = Path(__file__).resolve().parent
MD_PATH = REPORT_DIR / "report.md"
PDF_PATH = REPORT_DIR / "report.pdf"

# ---------------------------------------------------------------------------
# Page geometry (points; US Letter with 0.75in / 1in / 0.625in margins)
# ---------------------------------------------------------------------------
PAGE_WIDTH_PT = 522.0     # 7.25 in text width
PAGE_HEIGHT_PT = 660.0    # 666 pt available; a little slack avoids stray pages
COL_WIDTH_PT = 253.8      # 3.525 in
COL_GAP_PT = 14.4         # 0.2 in
MIN_COL_PT = 70.0         # keep at least this much column room under top spans
EPS_PT = 0.6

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
p { margin: 0; text-indent: 0; }
p + p { text-indent: 0.18in; }

.page { width: 7.25in; break-after: page; }
.page:last-child { break-after: auto; }
.top { display: flex; flex-direction: column; }
.cols { display: flex; column-gap: 0.2in; align-items: flex-start; }
.col { width: 3.525in; flex: 0 0 3.525in; display: flex; flex-direction: column; }
.keep { display: flex; flex-direction: column; }
.keep > * { flex: 0 0 auto; }

.titleblock { text-align: center; margin: 0 0 13pt; }
.courseline { font-size: 9pt; font-style: italic; margin: 0 0 8pt; }
h1.title { font-size: 21pt; font-weight: normal; line-height: 1.14; margin: 0 0 9pt; }
.authorline { font-size: 11pt; margin: 0; }
.authorline.small { font-size: 8pt; margin-top: 2pt; line-height: 1.3; }

h2 { font-size: 10pt; font-weight: normal; font-variant: small-caps; text-align: center;
     margin: 8.5pt 0 2.5pt; line-height: 1.15; }
h3 { font-size: 10pt; font-weight: normal; font-style: italic;
     margin: 5.5pt 0 1.5pt; line-height: 1.15; }
h2 + p, h3 + p { text-indent: 0; }

.eq { text-align: center; margin: 5pt 0 6pt; font-size: 9.8pt; line-height: 1.2; }
.eq i { font-style: italic; }

pre.algorithm, pre.log, pre.cmd, pre.tree {
  font-family: Consolas, "Courier New", monospace;
  font-size: 7.4pt;
  line-height: 1.32;
  white-space: pre;
  background: #fff;
  border-top: 0.7px solid #000;
  border-bottom: 0.7px solid #000;
  padding: 4pt 2pt;
  margin: 5pt 0 6pt;
}
span.cm { color: #444; font-style: italic; }

.tbl { margin: 5pt 0 6pt; }
.tbl.wide { margin: 5pt 0 6pt; }
table { width: 100%; border-collapse: collapse; font-size: 7.4pt; line-height: 1.16; margin: 0; }
.tbl.wide table { font-size: 7.9pt; }
thead { display: table-header-group; }
th { border-top: 1.2px solid #000; border-bottom: 0.7px solid #000; padding: 1.7pt 3pt;
     text-align: left; font-weight: bold; vertical-align: bottom; }
td { padding: 1.5pt 3pt; vertical-align: top; }
tr:last-child td { border-bottom: 1.2px solid #000; }
table tr { break-inside: avoid; }

p.tabcap { text-indent: 0; text-align: center; margin: 5pt 0 3pt; font-size: 7.8pt;
           line-height: 1.22; }
.tabcap .tnum { display: block; font-size: 8pt; font-variant: small-caps; }
.tabcap .ttl { display: block; font-variant: small-caps; }

figure { margin: 5pt 0 4pt; text-align: center; }
figure.wide { margin: 6pt 0; }
figure img { max-width: 100%; height: auto; display: block; margin: 0 auto; }
.f-arch img { width: 72%; }
.f-dist img { width: 78%; }
.f-cen img { width: 64%; }
.f-bar img { width: 96%; }
figcaption { font-size: 7.9pt; text-align: justify; margin-top: 2pt; line-height: 1.22; }

.figblock.wide { margin: 6pt 0 5pt; }
.figgrid { display: grid; grid-template-columns: 1fr 1fr; column-gap: 0.25in; row-gap: 3pt; }
.subfig img { width: 86%; height: auto; display: block; margin: 0 auto; }
.subcap { font-size: 8pt; text-align: center; margin-top: 1pt; line-height: 1.15; }
p.figcap { text-indent: 0; font-size: 7.9pt; text-align: justify; margin: 3pt 0 0; line-height: 1.22; }

.refs { margin: 0; }
.refs p { font-size: 8.3pt; padding-left: 12pt; text-indent: -12pt; margin: 0 0 2.4pt;
          text-align: left; line-height: 1.24; }
p.wordcount { text-indent: 0; text-align: right; font-size: 8.5pt; margin: 2pt 0 0; }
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
p.tabcap { font-size: 8pt; line-height: 1.4; }
.tabcap .tnum { font-family: "SimHei", "Microsoft YaHei", sans-serif; font-variant: normal; font-size: 8.2pt; }
.tabcap .ttl { font-variant: normal; }
figcaption, .subcap, p.figcap { font-family: "SimSun", "Times New Roman", serif;
    font-size: 8.1pt; line-height: 1.38; }
.refs p { font-size: 8.2pt; line-height: 1.38; }
p.wordcount { font-size: 8.4pt; }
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

MEASURE_JS = r"""
window.runMeasure = async function (blocks, widthPt) {
  const c = document.getElementById('measure');
  c.style.width = widthPt + 'pt';
  c.innerHTML = blocks.join('\n');
  const imgs = Array.from(c.querySelectorAll('img'));
  await Promise.all(imgs.map(img => {
    if (img.complete) return img.decode ? img.decode().catch(() => {}) : Promise.resolve();
    return new Promise(res => { img.onload = res; img.onerror = res; });
  }));
  if (document.fonts && document.fonts.ready) { await document.fonts.ready; }
  const out = [];
  for (const el of c.children) {
    const cs = getComputedStyle(el);
    const r = el.getBoundingClientRect();
    out.push((r.height + parseFloat(cs.marginTop) + parseFloat(cs.marginBottom)) * 0.75);
  }
  return out;
};

window.splitParagraph = function (html, widthPt, maxHeightPt, indent) {
  const c = document.getElementById('measure');
  c.style.width = widthPt + 'pt';
  c.innerHTML = html;
  const el = c.firstElementChild;
  if (!el || el.tagName !== 'P') { return null; }
  const total = el.textContent.length;
  if (total < 40) { return null; }
  const heightOf = (node) => {
    c.innerHTML = '';
    c.appendChild(node);
    const cs = getComputedStyle(node);
    return (node.getBoundingClientRect().height + parseFloat(cs.marginTop) + parseFloat(cs.marginBottom)) * 0.75;
  };
  const cut = (k, mode) => {
    const clone = el.cloneNode(true);
    const walker = document.createTreeWalker(clone, NodeFilter.SHOW_TEXT);
    const remove = [];
    let count = 0;
    while (walker.nextNode()) {
      const n = walker.currentNode;
      const len = n.data.length;
      if (mode === 'prefix') {
        if (count >= k) { remove.push(n); }
        else if (count + len > k) { n.data = n.data.slice(0, k - count); }
      } else {
        if (count + len <= k) { remove.push(n); }
        else if (count < k) { n.data = n.data.slice(k - count); }
      }
      count += len;
    }
    for (const n of remove) { n.parentNode.removeChild(n); }
    if (mode === 'prefix') { clone.style.textIndent = indent ? '0.18in' : '0'; }
    else { clone.style.textIndent = '0'; }
    return clone;
  };
  let lo = 0, hi = total;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (heightOf(cut(mid, 'prefix')) <= maxHeightPt) { lo = mid; } else { hi = mid - 1; }
  }
  let k = lo;
  const raw = el.textContent;
  const isCJK = (ch) => /[\u2E80-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF]/.test(ch);
  const noStart = /[，。、；：！？）》」』】”’,.;:!?)]/;
  let guard = 0;
  while (k > 0 && k < total && guard < 200) {
    guard += 1;
    const c0 = raw[k - 1];
    const c1 = raw[k];
    if (noStart.test(c1)) { k -= 1; continue; }
    if (!isCJK(c0) && !isCJK(c1) && !/\s/.test(c0) && !/\s/.test(c1)) { k -= 1; continue; }
    break;
  }
  if (k <= 0) { return null; }
  const prefixNode = cut(k, 'prefix');
  const prefixH = heightOf(prefixNode);
  if (prefixH < 12) { return null; }
  const suffixNode = cut(k, 'suffix');
  const suffixH = heightOf(suffixNode);
  if (suffixH < 8) { return null; }
  return [prefixNode.outerHTML, suffixNode.outerHTML, prefixH, suffixH];
};
"""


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
    """Apply IEEE caption/class structure to the Markdown-generated HTML."""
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

    # 3) the 2x2 panel grids (figgrid + figcap) become one full-width block.
    html, n_grid = re.subn(
        r'<div class="figgrid">(.*?)</div>\s*<p class="figcap">(.*?)</p>',
        r'<div class="wide figblock"><div class="figgrid">\1</div><p class="figcap">\2</p></div>',
        html,
        flags=re.S,
    )
    if n_grid != 2:
        raise RuntimeError(f"expected 2 figure grids, wrapped {n_grid}")

    # 4) tables: caption and table in one block; wide ones span the page.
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
    return html


# ---------------------------------------------------------------------------
# Block extraction, measurement and pagination
# ---------------------------------------------------------------------------
def split_blocks(body_html: str):
    """Split generated HTML into the title block and a list of top-level blocks."""
    soup = BeautifulSoup(body_html, "html.parser")
    title_html = None
    blocks = []
    for el in list(soup.contents):
        if isinstance(el, str):
            if el.strip():
                raise RuntimeError(f"stray text at top level: {el[:60]!r}")
            continue
        name = el.name
        classes = el.get("class", []) or []
        if name == "div" and "titleblock" in classes:
            title_html = str(el)
            continue
        if name == "div" and "refs" in classes:
            ps = el.find_all("p", recursive=False)
            if ps:
                for p in ps:
                    blocks.append({"html": f'<div class="refs">{p}</div>', "wide": False, "tag": "div"})
            else:
                blocks.append({"html": str(el), "wide": False, "tag": name})
            continue
        wide = (name == "pre") or ("eq" in classes) or ("wide" in classes)
        blocks.append({"html": str(el), "wide": bool(wide), "tag": name})
    if title_html is None:
        raise RuntimeError("title block not found")
    return title_html, blocks


def build_units(blocks):
    """Group headings with the next text block so headings are never orphaned.

    A heading followed by a full-width block is kept with the next *column*
    block instead; the full-width block itself becomes a floating block that
    the paginator places at the top of the next page.
    """
    units = []
    i = 0
    n = len(blocks)
    while i < n:
        b = blocks[i]
        if b["tag"] in ("h2", "h3"):
            j = i + 1
            wides = []
            while j < n and blocks[j]["wide"]:
                wides.append(blocks[j])
                j += 1
            for w in wides:
                units.append({"html": w["html"], "wide": True, "kind": "float"})
            if j < n:
                nb = blocks[j]
                html = f'<div class="keep">{b["html"]}\n{nb["html"]}</div>'
                units.append({"html": html, "wide": False, "kind": "keep"})
                i = j + 1
                continue
            units.append({"html": b["html"], "wide": False, "kind": "heading"})
            i = j
            continue
        units.append({"html": b["html"], "wide": b["wide"], "kind": b["tag"]})
        i += 1
    return units


def measure_heights(page, title_html: str, units) -> float:
    normal = [u["html"] for u in units if not u["wide"]]
    wide = [u["html"] for u in units if u["wide"]]
    hs_n = page.evaluate("(a) => window.runMeasure(a[0], a[1])", [normal, COL_WIDTH_PT]) if normal else []
    hs_w = page.evaluate("(a) => window.runMeasure(a[0], a[1])", [wide, PAGE_WIDTH_PT]) if wide else []
    j = k = 0
    for u in units:
        if u["wide"]:
            u["h"] = float(hs_w[k])
            k += 1
        else:
            u["h"] = float(hs_n[j])
            j += 1
    title_h = float(page.evaluate("(a) => window.runMeasure(a[0], a[1])", [[title_html], PAGE_WIDTH_PT])[0])
    return title_h


def paginate(units, title_html: str, title_h: float, page):
    """Assign blocks to pages: full-width spans at the top, then two columns."""
    pages = []
    pending = [{"html": title_html, "h": title_h, "wide": True, "title": True}]

    # height of the next column-width unit after position i (used to leave room
    # under the top spans so the first block below them always fits)
    n = len(units)
    next_normal = [MIN_COL_PT] * n
    nxt = MIN_COL_PT
    for i in range(n - 1, -1, -1):
        next_normal[i] = nxt
        if not units[i]["wide"]:
            nxt = units[i]["h"]

    def try_split(u, rem, indent=False):
        """Split a paragraph so that its first part fills the remaining space."""
        if u.get("kind") != "p" or rem < 28.0:
            return None
        res = page.evaluate(
            "(a) => window.splitParagraph(a[0], a[1], a[2], a[3])",
            [u["html"], COL_WIDTH_PT, max(10.0, rem - 0.3), bool(indent)],
        )
        if not res:
            return None
        prefix_html, suffix_html, ph, sh = res
        if ph > rem + EPS_PT or ph < 10.0 or sh < 8.0:
            return None
        return prefix_html, suffix_html, float(ph), float(sh)

    def new_page(min_col=MIN_COL_PT, extra=None):
        p = {"top": [], "top_h": 0.0, "left": [], "right": [], "used1": 0.0, "used2": 0.0,
             "left_closed": False}
        pages.append(p)
        queue = pending[:]
        pending.clear()
        if extra is not None:
            queue.append(extra)
        reserve = max(MIN_COL_PT, min(PAGE_HEIGHT_PT - MIN_COL_PT, min_col))
        if os.environ.get("LAYOUT_DEBUG"):
            print(f"[layout] new page reserve={reserve:.1f}, queue:",
                  [(w.get("kind", "wide"), round(w["h"], 1)) for w in queue])
        for k, w in enumerate(queue):
            if w.get("title"):
                p["top"].append(w)
                p["top_h"] += w["h"]
            elif p["top_h"] + w["h"] <= PAGE_HEIGHT_PT - reserve:
                p["top"].append(w)
                p["top_h"] += w["h"]
            elif not p["top"]:
                # a single very tall full-width block owns the top of the page
                p["top"].append(w)
                p["top_h"] += w["h"]
            else:
                # strict FIFO: once one float does not fit, the rest wait as well
                pending.extend(queue[k:])
                break
        return p

    def place_in_column(cur, col_name, u):
        """Try to place u in a column (whole, or split); return leftover unit or None."""
        b = PAGE_HEIGHT_PT - cur["top_h"]
        used_key = "used1" if col_name == "left" else "used2"
        rem = b - cur[used_key]
        if u["h"] <= rem + EPS_PT:
            cur[col_name].append(u)
            cur[used_key] += u["h"]
            return None
        prev = cur[col_name][-1]["html"].lstrip() if cur[col_name] else ""
        sp = try_split(u, rem, indent=prev.startswith("<p"))
        if sp is not None:
            prefix_html, suffix_html, ph, sh = sp
            cur[col_name].append({"html": prefix_html, "h": ph, "kind": "p"})
            cur[used_key] += ph
            return {"html": suffix_html, "h": sh, "kind": "p"}
        return u

    cur = None
    for idx, u0 in enumerate(units):
        if u0["wide"]:
            u = u0
            if cur is None:
                cur = new_page(min_col=next_normal[idx])
            fresh = (cur["used1"] == 0.0 and cur["used2"] == 0.0)
            reserve = max(MIN_COL_PT, min(PAGE_HEIGHT_PT - MIN_COL_PT, next_normal[idx]))
            if fresh and (cur["top_h"] + u["h"] <= PAGE_HEIGHT_PT - reserve or not cur["top"]):
                cur["top"].append(u)
                cur["top_h"] += u["h"]
            elif fresh:
                cur = new_page(min_col=next_normal[idx], extra=u)
            else:
                if os.environ.get("LAYOUT_DEBUG"):
                    print("[layout] defer:", u.get("kind"), round(u["h"], 1))
                pending.append(u)
            continue

        u = u0
        if cur is None:
            cur = new_page(min_col=u["h"])
        while True:
            placed = False
            if not cur["left_closed"]:
                res = place_in_column(cur, "left", u)
                if res is None:
                    placed = True
                elif res is not u:
                    u = res
                    continue  # suffix goes to the next column/page
                else:
                    cur["left_closed"] = True
            if not placed and cur["used2"] < PAGE_HEIGHT_PT - cur["top_h"] + EPS_PT:
                res = place_in_column(cur, "right", u)
                if res is None:
                    placed = True
                elif res is not u:
                    u = res
                    continue
            if placed:
                break
            cur = new_page(min_col=u["h"])
            b = PAGE_HEIGHT_PT - cur["top_h"]
            if cur["used1"] + u["h"] <= b + EPS_PT:
                cur["left"].append(u)
                cur["used1"] += u["h"]
                break
            prev = cur["left"][-1]["html"].lstrip() if cur["left"] else ""
            sp = try_split(u, b - cur["used1"], indent=prev.startswith("<p"))
            if sp is not None:
                prefix_html, suffix_html, ph, sh = sp
                cur["left"].append({"html": prefix_html, "h": ph, "kind": "p"})
                cur["used1"] += ph
                u = {"html": suffix_html, "h": sh, "kind": "p"}
                continue
            guard = 0
            while cur["used1"] + u["h"] > b + EPS_PT and guard < 12:
                movable = [i for i, t in enumerate(cur["top"]) if not t.get("title")]
                if not movable:
                    break
                idx2 = movable[-1]
                w = cur["top"].pop(idx2)
                cur["top_h"] -= w["h"]
                pending.insert(0, w)
                b = PAGE_HEIGHT_PT - cur["top_h"]
                guard += 1
            if cur["used1"] + u["h"] > b + EPS_PT:
                raise RuntimeError(f"block too tall for a column ({u['h']:.1f} pt vs {b:.1f} pt): {u['html'][:80]!r}")
            cur["left"].append(u)
            cur["used1"] += u["h"]
            break

    if cur is None:
        cur = new_page()
    guard = 0
    while pending:
        new_page()
        guard += 1
        if guard > 20:
            raise RuntimeError("full-width blocks do not fit on a page")
    return pages


def render_document(pages, zh: bool) -> str:
    parts = []
    for p in pages:
        inner = ""
        if p["top"]:
            inner += '<div class="top">' + "\n".join(u["html"] for u in p["top"]) + "</div>"
        if p["left"] or p["right"]:
            inner += (
                '<div class="cols"><div class="col">'
                + "\n".join(u["html"] for u in p["left"])
                + '</div><div class="col">'
                + "\n".join(u["html"] for u in p["right"])
                + "</div></div>"
            )
        parts.append(f'<div class="page">{inner}</div>')
    body = "\n".join(parts)
    css = CSS + (CSS_ZH if zh else "")
    lang = "zh-CN" if zh else "en"
    title = "JC4001 联邦学习实验报告（中文译本）" if zh else "JC4001 Federated Learning Report"
    return (
        f"<!DOCTYPE html>\n<html lang=\"{lang}\"><head><meta charset=\"utf-8\">"
        f"<base href=\"{REPORT_DIR.as_uri()}/\">"
        f"<title>{title}</title>"
        f"<style>{css}</style></head><body>\n{body}\n</body></html>"
    )


def make_measure_html(zh: bool) -> str:
    css = CSS + (CSS_ZH if zh else "")
    return (
        f"<!DOCTYPE html>\n<html lang=\"{'zh-CN' if zh else 'en'}\"><head><meta charset=\"utf-8\">"
        f"<base href=\"{REPORT_DIR.as_uri()}/\">"
        f"<style>{css}\n#measure {{ position: absolute; left: -9999px; top: 0; "
        f"display: flex; flex-direction: column; visibility: hidden; }}</style>"
        f"<script>{MEASURE_JS}</script></head><body>\n"
        f'<div id="measure"></div>\n</body></html>'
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


def launch_browser(p):
    exe = find_browser()
    last = None
    for attempt in range(3):
        try:
            return p.chromium.launch(executable_path=exe, headless=True) if exe else p.chromium.launch(headless=True)
        except Exception as exc:  # transient spawn EPERM on Windows
            last = exc
            time.sleep(2 + 2 * attempt)
    raise last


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

    source = md_text if zh else ieee_headings(md_text)
    raw = markdown.markdown(
        source,
        extensions=["tables", "md_in_html", "attr_list", "sane_lists"],
        output_format="html5",
    )
    raw = stretch_layout(raw, zh)
    title_html, blocks = split_blocks(raw)
    units = build_units(blocks)

    from playwright.sync_api import sync_playwright

    with tempfile.TemporaryDirectory() as tmp:
        measure_html = Path(tmp) / "measure.html"
        measure_html.write_text(make_measure_html(zh), encoding="utf-8")

        with sync_playwright() as p:
            browser = launch_browser(p)
            page = browser.new_page()
            page.goto(measure_html.resolve().as_uri(), wait_until="load")
            title_h = measure_heights(page, title_html, units)
            pages = paginate(units, title_html, title_h, page)
            if os.environ.get("LAYOUT_DEBUG"):
                for _i, _p in enumerate(pages, 1):
                    _tops = ", ".join(f"{u.get('kind', 'wide')}={u['h']:.0f}" for u in _p["top"])
                    print(f"[layout] p{_i}: top[{_tops}] H={_p['top_h']:.1f} "
                          f"L={_p['used1']:.1f} R={_p['used2']:.1f}")
            final_html = render_document(pages, zh)
            if os.environ.get("KEEP_HTML"):
                Path(os.environ["KEEP_HTML"]).write_text(final_html, encoding="utf-8")

            html_path = Path(tmp) / "report.html"
            html_path.write_text(final_html, encoding="utf-8")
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
    print(f"Wrote {pdf_path} ({pdf_path.stat().st_size / 1024:.0f} KB, {len(pages)} pages)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

