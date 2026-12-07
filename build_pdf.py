#!/usr/bin/env python3
"""Compile Academic Preprint Markdown to Typeset PDF via Headless Chrome + Verify Pages.

Features:
- Portable Chrome binary detection (zero hardcoded user paths).
- Scopes compact `ol.references { font-size: 8.1pt; }` strictly to Section 6 References.
- Merges table section sub-banner rows into `<td colspan="...">` with `break-after: avoid`.
- Applies text-node-safe `.nowrap` spans to CIs, scientific exponents, ISO dates, and
  bracketed counts without altering HTML tags or attributes.
- Enforces `hyphens: none` on `code`, `code { font-size: 0.86em; padding: 0 1pt; }`,
  and `p { orphans: 3; widows: 3; }`.
- Renders every compiled PDF page to `proof_pages/page_XX.png` (gitignored) for visual audit.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from html.parser import HTMLParser
from pathlib import Path

import pymupdf
import markdown

from preprint_pdf_css import ACADEMIC_PRINT_CSS

ROOT = Path(__file__).resolve().parent
MD_PATH = ROOT / "MS_Anti_CD20_Cladribine_Pharmacovigilance_Preprint.md"
PDF_PATH = ROOT / "MS_Anti_CD20_Cladribine_Pharmacovigilance_Preprint.pdf"
PROOF_DIR = ROOT / "proof_pages"

EXTRA_PRINT_CSS = """
@page {
  size: letter;
  margin: 0.68in 0.68in 0.74in 0.68in;
}
body {
  font-size: 9.5pt;
  line-height: 1.44;
  text-align: left;
}
h1 {
  font-size: 14.5pt;
  line-height: 1.24;
  margin-top: 0;
  margin-bottom: 10px;
  border-bottom: 1.5px solid #1e3a8a;
  padding-bottom: 8px;
}
h2 {
  font-size: 11.4pt;
  color: #1e3a8a;
  margin-top: 16px;
  margin-bottom: 6px;
  border-bottom: 0.6px solid #cbd5e1;
  padding-bottom: 2px;
  break-after: avoid;
  page-break-after: avoid;
}
h3 {
  font-size: 10.1pt;
  color: #111827;
  margin-top: 12px;
  margin-bottom: 4px;
  break-after: avoid;
  page-break-after: avoid;
}
p {
  orphans: 3;
  widows: 3;
  margin: 5px 0 7px 0;
}
p.leadin {
  break-after: avoid;
  page-break-after: avoid;
  break-inside: avoid;
  page-break-inside: avoid;
}
code {
  font-size: 0.86em;
  padding: 0 1pt;
  background: #f8fafc;
  border-radius: 2px;
  hyphens: none;
  -webkit-hyphens: none;
}
.nowrap {
  white-space: nowrap;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 7.55pt;
  line-height: 1.28;
  margin: 8px 0 10px 0;
  page-break-inside: auto;
}
table.compact-table {
  break-inside: avoid;
  page-break-inside: avoid;
}
thead {
  display: table-header-group;
}
tr {
  break-inside: avoid;
  page-break-inside: avoid;
}
th, td {
  border: 0.75px solid #cbd5e1;
  padding: 3.2px 4.5px;
  vertical-align: top;
}
th {
  background: #eff6ff;
  color: #1e3a8a;
  font-weight: 600;
  text-align: left;
}
td.tbl-subbanner {
  background: #f1f5f9;
  color: #0f172a;
  font-weight: 700;
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 7.7pt;
  padding: 4px 5px;
  break-after: avoid;
  page-break-after: avoid;
}
tr.tbl-subbanner-row {
  break-after: avoid;
  page-break-after: avoid;
}
img {
  max-width: 100%;
  max-height: 5.5in;
  object-fit: contain;
  margin: 8px auto 4px auto;
  break-inside: avoid;
  page-break-inside: avoid;
}
p > em:first-child:last-child {
  display: block;
  font-size: 8.3pt;
  line-height: 1.35;
  color: #374151;
  margin-top: 2px;
  margin-bottom: 10px;
}
ol.references {
  font-size: 8.1pt;
  line-height: 1.36;
  padding-left: 20px;
  margin-top: 6px;
}
ol.references li {
  margin-bottom: 3.2px;
  break-inside: avoid;
  page-break-inside: avoid;
}
sup, sub {
  font-size: 0.72em;
  line-height: 0;
}
"""

NOWRAP_PATTERNS = re.compile(
    r"("
    r"\b\d{4}-\d{2}-\d{2}\b"  # ISO dates
    r"|\[\d[\d,]*[\u2013-]\d[\d,]*\]"  # bracketed bounds [152–152]
    r"|\[LB[\u2013-]UB\]"
    r"|\(\d+(?:\.\d+)?[\u2013-]\d+(?:\.\d+)?\)"  # numeric CIs (1.04–1.72)
    r"|\d+(?:\.\d+)?\s*\u00d7\s*10[\u207b\u2212-]?[\u2070-\u2079\u00b9\u00b2\u00b3]+"  # scientific notation
    r"|<1e[\u2212-]\d+"
    r"|PMID:\d{7,9}"
    r"|(?:[\u2264\u2265<>]=?\s*)\d+(?:\.\d+)?(?:%|(?:\s*\u00d7\s*10[\u207b\u2212-]?[\u2070-\u2079\u00b9\u00b2\u00b3]+))?"  # bound operators + numbers
    r"|\bPillars\s+\d+[\u2013-]\d+:?"  # prevent orphan "1–3:" wraps
    r"|\b\d+[\u2013-]\d+%?"  # short numeric ranges like 1–3 or 46–80%
    r")"
)


def find_chrome_binary() -> str:
    env_bin = os.environ.get("CHROME_BIN", "").strip()
    if env_bin and Path(env_bin).exists():
        return env_bin
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
        shutil.which("chromium-browser") or "",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise RuntimeError("Could not locate Google Chrome / Chromium binary for PDF compilation.")


def wrap_text_nodes_nowrap(html_str: str) -> str:
    """Wrap numeric CIs, exponents, ISO dates, and bracketed bounds ONLY inside safe text nodes."""
    out: list[str] = []
    skip_stack: list[str] = []
    skip_tags = {"pre", "style", "script", "title", "a"}

    class SafeNoWrapParser(HTMLParser):
        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag.lower() in skip_tags:
                skip_stack.append(tag.lower())
            attr_s = "".join(f' {k}="{v}"' if v is not None else f" {k}" for k, v in attrs)
            out.append(f"<{tag}{attr_s}>")

        def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            attr_s = "".join(f' {k}="{v}"' if v is not None else f" {k}" for k, v in attrs)
            out.append(f"<{tag}{attr_s}/>")

        def handle_endtag(self, tag: str) -> None:
            if skip_stack and skip_stack[-1] == tag.lower():
                skip_stack.pop()
            out.append(f"</{tag}>")

        def handle_data(self, data: str) -> None:
            if skip_stack:
                out.append(data)
            else:
                out.append(NOWRAP_PATTERNS.sub(r'<span class="nowrap">\1</span>', data))

        def handle_entityref(self, name: str) -> None:
            out.append(f"&{name};")

        def handle_charref(self, name: str) -> None:
            out.append(f"&#{name};")

    parser = SafeNoWrapParser(convert_charrefs=False)
    parser.feed(html_str)
    parser.close()
    return "".join(out)


def upgrade_prose_typography(html_str: str) -> str:
    """Replace stray prose ASCII <=, >=, q_BH, Q_between outside code/pre/style/script tags."""
    out: list[str] = []
    skip_stack: list[str] = []
    skip_tags = {"pre", "code", "style", "script", "title", "a"}

    class TypoParser(HTMLParser):
        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag.lower() in skip_tags:
                skip_stack.append(tag.lower())
            attr_s = "".join(f' {k}="{v}"' if v is not None else f" {k}" for k, v in attrs)
            out.append(f"<{tag}{attr_s}>")

        def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            attr_s = "".join(f' {k}="{v}"' if v is not None else f" {k}" for k, v in attrs)
            out.append(f"<{tag}{attr_s}/>")

        def handle_endtag(self, tag: str) -> None:
            if skip_stack and skip_stack[-1] == tag.lower():
                skip_stack.pop()
            out.append(f"</{tag}>")

        def handle_data(self, data: str) -> None:
            if skip_stack:
                out.append(data)
            else:
                s = data.replace("<=", "\u2264").replace(">=", "\u2265")
                s = re.sub(r"\bq_BH\b", "<i>q</i><sub>BH</sub>", s)
                s = re.sub(r"\bQ_between\b", "<i>Q</i><sub>between</sub>", s)
                out.append(s)

        def handle_entityref(self, name: str) -> None:
            out.append(f"&{name};")

        def handle_charref(self, name: str) -> None:
            out.append(f"&#{name};")

    parser = TypoParser(convert_charrefs=False)
    parser.feed(html_str)
    parser.close()
    return "".join(out)


def tag_leadin_paragraphs(html_str: str) -> str:
    """Keep colon-terminated lead-in paragraphs glued to immediately following lists or tables."""
    return re.sub(
        r"<p>((?:(?!</p>).)*?:\s*)</p>(\s*<(?:ul|ol|table)\b)",
        r'<p class="leadin">\1</p>\2',
        html_str,
        flags=re.S,
    )


def merge_table_subbanners(html_str: str) -> str:
    """Merge table section sub-banner rows (first cell bold, remaining cells empty) into <td colspan=...>."""
    row_re = re.compile(r"<tr>\s*(<td><strong>.*?</strong></td>)((?:\s*<td>\s*</td>)+)\s*</tr>", re.S)

    def _repl(m: re.Match[str]) -> str:
        first_td = m.group(1)
        empties = re.findall(r"<td>\s*</td>", m.group(2))
        colspan = 1 + len(empties)
        inner = re.sub(r"^<td>(.*)</td>$", r"\1", first_td, flags=re.S)
        return f'<tr class="tbl-subbanner-row"><td colspan="{colspan}" class="tbl-subbanner">{inner}</td></tr>'

    return row_re.sub(_repl, html_str)


def scope_references_ol(html_str: str) -> str:
    """Apply `class="references"` strictly to the <ol> immediately following Section 6 References."""
    return re.sub(
        r"(<h2[^>]*>\s*6\.\s*References\s*</h2>\s*)<ol>",
        r'\1<ol class="references">',
        html_str,
        count=1,
        flags=re.I,
    )


def absolutize_local_images(html_str: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        src = m.group(1)
        if src.startswith(("http://", "https://", "file://", "data:")):
            return m.group(0)
        abs_p = (ROOT / src).resolve()
        return f'src="{abs_p.as_uri()}"'

    return re.sub(r'src="([^"]+)"', _repl, html_str)


def tag_compact_tables(html_str: str) -> str:
    """Keep compact tables (<=10 rows) unbroken on a single page; let long tables flow naturally."""
    def _repl(m: re.Match[str]) -> str:
        tbl = m.group(0)
        n_rows = len(re.findall(r"<tr\b", tbl, flags=re.I))
        if n_rows <= 10:
            return tbl.replace("<table>", '<table class="compact-table">', 1)
        return tbl

    return re.sub(r"<table>.*?</table>", _repl, html_str, flags=re.S)


def render_proof_pages(pdf_path: Path) -> int:
    PROOF_DIR.mkdir(parents=True, exist_ok=True)
    for old in PROOF_DIR.glob("page_*.png"):
        old.unlink()
    doc = pymupdf.open(str(pdf_path))
    n_pages = len(doc)
    for i, page in enumerate(doc, 1):
        pix = page.get_pixmap(dpi=150)
        pix.save(str(PROOF_DIR / f"page_{i:02d}.png"))
    doc.close()
    return n_pages


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    html_body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists", "smarty"],
        output_format="html5",
    )
    html_body = merge_table_subbanners(html_body)
    html_body = tag_compact_tables(html_body)
    html_body = tag_leadin_paragraphs(html_body)
    html_body = scope_references_ol(html_body)
    html_body = upgrade_prose_typography(html_body)
    html_body = wrap_text_nodes_nowrap(html_body)
    html_body = absolutize_local_images(html_body)

    full_html = (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\"/>\n"
        "<title>MS Anti-CD20 and Cladribine Pharmacovigilance Preprint</title>\n"
        f"<style>\n{ACADEMIC_PRINT_CSS}\n{EXTRA_PRINT_CSS}\n</style>\n"
        "</head>\n<body>\n"
        f"{html_body}\n"
        "</body>\n</html>\n"
    )

    chrome = find_chrome_binary()
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(full_html)
        tmp_html = Path(tf.name)

    try:
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF_PATH}",
            tmp_html.as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    finally:
        if tmp_html.exists():
            tmp_html.unlink()

    n_pages = render_proof_pages(PDF_PATH)
    size_kb = PDF_PATH.stat().st_size / 1024.0
    print(f"[build_pdf] Compiled {PDF_PATH.name} ({size_kb:.1f} KB, {n_pages} pages)")
    print(f"[build_pdf] Rendered {n_pages} proof page PNGs into {PROOF_DIR.name}/")


if __name__ == "__main__":
    main()
