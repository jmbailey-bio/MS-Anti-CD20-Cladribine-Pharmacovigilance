"""Battle-Tested Academic Preprint PDF CSS & Formatting Helpers (Golden Science Kit).

Eliminates recurring Proof Run 2 visual defects:
- Zero mid-exponent or CI line wraps (white-space: nowrap helpers)
- Zero hyphenated code tokens or SMILES strings (hyphens: none)
- Proper Unicode minus (U+2212) and en-dash formatting
"""

from __future__ import annotations

UNICODE_MINUS = "\u2212"
EN_DASH = "\u2013"

ACADEMIC_PRINT_CSS = """
@page {
  size: letter;
  margin: 0.72in 0.72in 0.78in 0.72in;
  @bottom-center {
    content: counter(page);
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8.5pt;
    color: #555;
  }
}
body {
  font-family: Georgia, "Times New Roman", serif;
  font-size: 9.8pt;
  line-height: 1.46;
  color: #1a1a1a;
}
h1, h2, h3, h4 {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  color: #111827;
  page-break-after: avoid;
}
code, pre {
  font-family: "SFMono-Regular", Menlo, Consolas, monospace;
  hyphens: none;
  -webkit-hyphens: none;
  word-break: break-word;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 8.3pt;
  margin: 10px 0 14px 0;
  page-break-inside: auto;
}
tr { page-break-inside: avoid; }
th, td {
  border: 1px solid #d1d5db;
  padding: 4px 6px;
  vertical-align: top;
}
th {
  background: #f3f4f6;
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-weight: 600;
}
td em, .nowrap {
  white-space: nowrap;
}
img {
  max-width: 100%;
  height: auto;
  display: block;
  margin: 10px auto;
}
"""


def fmt_minus(val: float, digits: int = 2) -> str:
    s = f"{val:.{digits}f}"
    return s.replace("-", UNICODE_MINUS)


def nowrap_ci(lo: float, hi: float, digits: int = 2) -> str:
    return f'<span style="white-space:nowrap;">({fmt_minus(lo, digits)}{EN_DASH}{fmt_minus(hi, digits)})</span>'


def nowrap_sci(mantissa: float, exponent: int, digits: int = 2) -> str:
    exp_str = str(exponent).replace("-", UNICODE_MINUS)
    return f'<span style="white-space:nowrap;">{fmt_minus(mantissa, digits)} &times; 10<sup>{exp_str}</sup></span>'
