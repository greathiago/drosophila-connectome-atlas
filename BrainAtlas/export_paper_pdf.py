#!/usr/bin/env python3
"""
Convert a scientific Markdown manuscript into a publication-grade, print-styled
PDF using a self-contained HTML+CSS renderer and headless Chromium/Edge.

100% offline: converts Markdown, tables, figures, and LaTeX math into clean
native HTML typography (zero CDN dependencies).

Usage:
  python BrainAtlas/export_paper_pdf.py \
      --md papers/FlyWire_Drosophila_Whole_Brain_Functional_Atlas.md \
      --pdf papers/FlyWire_Drosophila_Whole_Brain_Functional_Atlas.pdf \
      --lang en
"""

from __future__ import annotations

import argparse
import html
import re
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MD = REPO_ROOT / "papers" / "FlyWire_Drosophila_Whole_Brain_Functional_Atlas.md"
DEFAULT_PDF = REPO_ROOT / "papers" / "FlyWire_Drosophila_Whole_Brain_Functional_Atlas.pdf"

BROWSER_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
]

LANG_DEFAULTS = {
    "en": {
        "html_lang": "en",
        "title": "Whole-Brain Functional Atlas & Virtual Neurophysiology — Drosophila melanogaster (FlyWire FAFB v783)",
        "footer": "Whole-Brain Functional Atlas & Causal Virtual Neurophysiology — Drosophila melanogaster (FlyWire FAFB v783)",
        "kicker": "ORIGINAL RESEARCH ARTICLE • CONNECTOMICS & COMPUTATIONAL NEUROPHYSIOLOGY",
        "page_counter": '"Page " counter(page) " of " counter(pages)',
    },
    "pt": {
        "html_lang": "pt-BR",
        "title": "Atlas Funcional e Neurofisiologia Virtual — Drosophila melanogaster (FlyWire FAFB v783)",
        "footer": "Atlas Funcional e Neurofisiologia Virtual — Drosophila melanogaster (FlyWire FAFB v783)",
        "kicker": "ARTIGO ORIGINAL • CONECTÔMICA & NEUROFISIOLOGIA COMPUTACIONAL",
        "page_counter": '"Página " counter(page) " de " counter(pages)',
    },
}


def _latex_to_html(expr: str) -> str:
    """Convert LaTeX math snippets used in the manuscript to clean HTML typography."""
    s = expr.strip()

    for _ in range(4):
        m = re.search(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", s)
        if not m:
            break
        num, den = m.group(1), m.group(2)
        s = (
            s[: m.start()]
            + f'<span class="math-frac"><span class="num">{num}</span><span class="den">{den}</span></span>'
            + s[m.end() :]
        )

    s = re.sub(r"\\(?:text|mathrm)\{([^{}]+)\}", r'<span class="math-rm">\1</span>', s)
    s = re.sub(r"\\mathbf\{([^{}]+)\}", r'<strong class="math-rm">\1</strong>', s)

    s = s.replace(r"\left", "").replace(r"\right", "").replace(r"\!", "").replace(r"\%", "%")

    replacements = [
        (r"\\tau", "&tau;"),
        (r"\\Delta", "&Delta;"),
        (r"\\delta", "&delta;"),
        (r"\\Sigma", "&Sigma;"),
        (r"\\sum", "&sum;"),
        (r"\\mu", "&mu;"),
        (r"\\alpha", "&alpha;"),
        (r"\\beta", "&beta;"),
        (r"\\gamma", "&gamma;"),
        (r"\\sigma", "&sigma;"),
        (r"\\lambda", "&lambda;"),
        (r"\\infty", "&infin;"),
        (r"\\times", "&times;"),
        (r"\\cdot", "&middot;"),
        (r"\\pm", "&plusmn;"),
        (r"\\approx", "&approx;"),
        (r"\\le(?![a-zA-Z])", "&le;"),
        (r"\\ge(?![a-zA-Z])", "&ge;"),
        (r"\\to(?![a-zA-Z])", "&rarr;"),
        (r"\\rightarrow", "&rarr;"),
        (r"\\leftarrow", "&larr;"),
        (r"\\leftrightarrow", "&harr;"),
        (r"\\in(?![a-zA-Z])", "&isin;"),
        (r"\\log", '<span class="math-rm">log</span>'),
        (r"\\exp", '<span class="math-rm">exp</span>'),
        (r"\\quad", "&emsp;"),
        (r"\\,", "&thinsp;"),
        (r"\\;", "&ensp;"),
        (r"\\ ", "&nbsp;"),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s)

    s = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^\{([^{}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9])", r"<sup>\1</sup>", s)

    s = s.replace("{", "").replace("}", "")
    return s


def _inline_md(text: str) -> str:
    """Convert inline Markdown (code, math, bold, italic, links) to HTML."""
    tokens: List[str] = []

    def stash(html_frag: str) -> str:
        idx = len(tokens)
        tokens.append(html_frag)
        return f"\x00TOK{idx}\x00"

    def repl_code(m: re.Match) -> str:
        return stash(f"<code>{html.escape(m.group(1))}</code>")

    s = re.sub(r"`([^`]+)`", repl_code, text)

    def repl_math(m: re.Match) -> str:
        return stash(f'<span class="math-inline">{_latex_to_html(m.group(1))}</span>')

    s = re.sub(r"\$([^$\n]+)\$", repl_math, s)

    def repl_link(m: re.Match) -> str:
        label = html.escape(m.group(1))
        url = html.escape(m.group(2))
        return stash(f'<a href="{url}">{label}</a>')

    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, s)

    s = html.escape(s)
    s = s.replace(r"\*", "\x00AST\x00")

    s = re.sub(r"\*\*\*((?:(?!\*\*\*).)+)\*\*\*", r"<strong><em>\1</em></strong>", s)
    s = re.sub(r"\*\*((?:(?!\*\*).)+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", s)

    s = s.replace("\x00AST\x00", "*")

    for i, frag in enumerate(tokens):
        s = s.replace(f"\x00TOK{i}\x00", frag)
    return s


def _split_table_row(line: str) -> List[str]:
    row = line.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|"):
        row = row[:-1]
    return [c.strip() for c in row.split("|")]


def markdown_to_html_body(md_text: str, base_dir: Path, kicker: str) -> str:
    lines = md_text.splitlines()
    out: List[str] = []
    i = 0
    n = len(lines)
    is_first_h1 = True

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            out.append("<hr />")
            i += 1
            continue

        if stripped.startswith("$$"):
            math_lines: List[str] = []
            if stripped == "$$":
                i += 1
                while i < n and not lines[i].strip().startswith("$$"):
                    math_lines.append(lines[i])
                    i += 1
                i += 1
            else:
                inner = stripped[2:]
                if inner.endswith("$$"):
                    math_lines.append(inner[:-2])
                    i += 1
                else:
                    math_lines.append(inner)
                    i += 1
                    while i < n and not lines[i].strip().endswith("$$"):
                        math_lines.append(lines[i])
                        i += 1
                    if i < n:
                        math_lines.append(lines[i].strip()[:-2])
                        i += 1
            raw_math = " ".join(x.strip() for x in math_lines)
            out.append(f'<div class="math-block">{_latex_to_html(raw_math)}</div>')
            continue

        if stripped.startswith("```"):
            i += 1
            code_lines: List[str] = []
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            out.append("<pre><code>" + html.escape("\n".join(code_lines)) + "</code></pre>")
            continue

        hm = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if hm:
            lvl = len(hm.group(1))
            title_html = _inline_md(hm.group(2).strip())
            if lvl == 1 and is_first_h1:
                is_first_h1 = False
                meta_lines: List[str] = []
                i += 1
                while i < n and not lines[i].strip():
                    i += 1
                while i < n and lines[i].strip() and not lines[i].strip().startswith("---"):
                    meta_lines.append(_inline_md(lines[i].strip()))
                    i += 1
                out.append('<header class="paper-header">')
                out.append(f'<div class="paper-kicker">{html.escape(kicker)}</div>')
                out.append(f"<h1>{title_html}</h1>")
                if meta_lines:
                    out.append('<div class="paper-meta">' + "<br/>".join(meta_lines) + "</div>")
                out.append("</header>")
                continue
            else:
                out.append(f"<h{lvl}>{title_html}</h{lvl}>")
                i += 1
                continue

        if stripped.startswith(">"):
            bq_lines: List[str] = []
            while i < n and lines[i].strip().startswith(">"):
                bq_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            out.append(f'<blockquote class="callout">{_inline_md(" ".join(bq_lines))}</blockquote>')
            continue

        im = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped)
        if im:
            alt = html.escape(im.group(1))
            rel_path = im.group(2)
            abs_img = (base_dir / rel_path).resolve()
            img_uri = abs_img.as_uri()
            caption_html = ""
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            if j < n and re.match(r"^\*{1,2}(?:Figure|Figura)\b", lines[j].strip()):
                cap_parts = []
                while j < n and lines[j].strip():
                    cap_parts.append(lines[j].strip())
                    j += 1
                caption_html = f"<figcaption>{_inline_md(' '.join(cap_parts))}</figcaption>"
                i = j
            else:
                i += 1
            out.append(
                f'<figure class="paper-figure"><img src="{img_uri}" alt="{alt}" />{caption_html}</figure>'
            )
            continue

        if "|" in stripped and i + 1 < n and re.match(r"^\|?[\s:\-|\+]+\|?$", lines[i + 1].strip()):
            headers = _split_table_row(lines[i])
            align_cells = _split_table_row(lines[i + 1])
            aligns: List[str] = []
            for ac in align_cells:
                if ac.startswith(":") and ac.endswith(":"):
                    aligns.append("center")
                elif ac.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            rows: List[List[str]] = []
            while i < n and lines[i].strip() and "|" in lines[i]:
                rows.append(_split_table_row(lines[i]))
                i += 1

            ncols = len(headers)
            table_cls = "wide-table" if ncols >= 7 else "std-table"
            tbl = [f'<div class="table-wrap"><table class="{table_cls}"><thead><tr>']
            for ci, hcell in enumerate(headers):
                al = aligns[ci] if ci < len(aligns) else "left"
                tbl.append(f'<th style="text-align:{al}">{_inline_md(hcell)}</th>')
            tbl.append("</tr></thead><tbody>")
            for r in rows:
                tbl.append("<tr>")
                for ci in range(ncols):
                    cell_txt = r[ci] if ci < len(r) else ""
                    al = aligns[ci] if ci < len(aligns) else "left"
                    tbl.append(f'<td style="text-align:{al}">{_inline_md(cell_txt)}</td>')
                tbl.append("</tr>")
            tbl.append("</tbody></table></div>")
            out.append("".join(tbl))
            continue

        if re.match(r"^[-*]\s+", stripped):
            items: List[str] = []
            while i < n and re.match(r"^[-*]\s+", lines[i].strip()):
                items.append(re.sub(r"^[-*]\s+", "", lines[i].strip()))
                i += 1
            out.append("<ul>" + "".join(f"<li>{_inline_md(it)}</li>" for it in items) + "</ul>")
            continue

        if re.match(r"^\d+\.\s+", stripped):
            start_num = int(re.match(r"^(\d+)\.\s+", stripped).group(1))
            items_ol: List[str] = []
            while i < n and re.match(r"^\d+\.\s+", lines[i].strip()):
                items_ol.append(re.sub(r"^\d+\.\s+", "", lines[i].strip()))
                i += 1
            start_attr = f' start="{start_num}"' if start_num != 1 else ""
            out.append(f"<ol{start_attr}>" + "".join(f"<li>{_inline_md(it)}</li>" for it in items_ol) + "</ol>")
            continue

        para_lines: List[str] = []
        while i < n:
            cur = lines[i].strip()
            if (
                not cur
                or cur == "---"
                or cur.startswith("#")
                or cur.startswith(">")
                or cur.startswith("$$")
                or cur.startswith("```")
                or cur.startswith("![")
                or re.match(r"^[-*]\s+", cur)
                or re.match(r"^\d+\.\s+", cur)
                or ("|" in cur and i + 1 < n and re.match(r"^\|?[\s:\-|\+]+\|?$", lines[i + 1].strip()))
            ):
                break
            para_lines.append(cur)
            i += 1
        out.append(f"<p>{_inline_md(' '.join(para_lines))}</p>")

    return "\n".join(out)


def build_css(footer_text: str, page_counter_css: str) -> str:
    safe_footer = footer_text.replace("\\", "\\\\").replace('"', '\\"')
    return f"""
@page {{
    size: A4;
    margin: 18mm 16mm 19mm 16mm;
    @bottom-left {{
        content: "{safe_footer}";
        font-family: "Segoe UI", Arial, sans-serif;
        font-size: 7.5pt;
        color: #64748b;
    }}
    @bottom-right {{
        content: {page_counter_css};
        font-family: "Segoe UI", Arial, sans-serif;
        font-size: 7.5pt;
        color: #475569;
        font-weight: 600;
    }}
}}
@page :first {{
    @bottom-left {{ content: ""; }}
}}
* {{ box-sizing: border-box; }}
body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Arial, sans-serif;
    font-size: 9.2pt;
    line-height: 1.48;
    color: #1e293b;
    margin: 0;
    padding: 0;
}}
.paper-header {{
    border-top: 3.5px solid #0f294a;
    border-bottom: 1.5px solid #cbd5e1;
    padding: 10pt 0 10pt 0;
    margin-bottom: 12pt;
}}
.paper-kicker {{
    font-size: 7.5pt;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #1d4ed8;
    margin-bottom: 5pt;
}}
h1 {{
    font-size: 16.5pt;
    line-height: 1.24;
    color: #0f172a;
    margin: 0 0 8pt 0;
    font-weight: 700;
}}
.paper-meta {{
    font-size: 8.5pt;
    line-height: 1.5;
    color: #475569;
}}
blockquote.callout {{
    margin: 7pt 0 8pt 0;
    padding: 6.5pt 10pt;
    background: #f8fafc;
    border-left: 3px solid #1d4ed8;
    border-radius: 0 3pt 3pt 0;
    font-size: 8.6pt;
    line-height: 1.42;
    color: #334155;
    text-align: justify;
    break-inside: avoid;
    page-break-inside: avoid;
}}
h2 {{
    font-size: 12.2pt;
    color: #0f294a;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 3pt;
    margin: 14pt 0 6pt 0;
    break-after: avoid;
    page-break-after: avoid;
}}
h3 {{
    font-size: 10.2pt;
    color: #1e3a5f;
    margin: 10pt 0 4pt 0;
    break-after: avoid;
    page-break-after: avoid;
}}
h4 {{
    font-size: 9.4pt;
    color: #334155;
    margin: 8pt 0 3pt 0;
    break-after: avoid;
    page-break-after: avoid;
}}
p {{
    margin: 0 0 6pt 0;
    text-align: justify;
    hyphens: auto;
}}
ul, ol {{
    margin: 3pt 0 7pt 0;
    padding-left: 16pt;
}}
li {{
    margin-bottom: 3pt;
    text-align: justify;
}}
hr {{
    border: none;
    border-top: 0.8px solid #e2e8f0;
    margin: 10pt 0;
}}
code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.1pt;
    background: #f1f5f9;
    color: #0f172a;
    padding: 0.5pt 3pt;
    border-radius: 2.5pt;
}}
.math-inline {{
    font-family: "Cambria Math", "Segoe UI Symbol", serif;
    font-style: italic;
}}
.math-rm {{
    font-style: normal;
}}
.math-block {{
    font-family: "Cambria Math", "Segoe UI Symbol", serif;
    font-size: 9.6pt;
    text-align: center;
    background: #f8fafc;
    border-left: 3px solid #1d4ed8;
    padding: 7pt 10pt;
    margin: 7pt 0;
    break-inside: avoid;
    page-break-inside: avoid;
}}
.math-frac {{
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    vertical-align: middle;
    margin: 0 2pt;
    font-size: 0.9em;
    line-height: 1.1;
}}
.math-frac .num {{
    border-bottom: 0.8px solid #1e293b;
    padding: 0 2pt 1pt 2pt;
}}
.math-frac .den {{
    padding: 1pt 2pt 0 2pt;
}}
.paper-figure {{
    margin: 10pt 0 11pt 0;
    padding: 6pt;
    background: #ffffff;
    border: 0.8px solid #e2e8f0;
    border-radius: 4pt;
    break-inside: avoid;
    page-break-inside: avoid;
    text-align: center;
}}
.paper-figure img {{
    max-width: 100%;
    max-height: 155mm;
    width: auto;
    height: auto;
    display: block;
    margin: 0 auto;
}}
.paper-figure figcaption {{
    margin-top: 5pt;
    font-size: 8.0pt;
    line-height: 1.38;
    color: #334155;
    text-align: justify;
}}
.table-wrap {{
    margin: 7pt 0 9pt 0;
    width: 100%;
}}
table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.7pt;
    line-height: 1.32;
}}
table.wide-table {{
    font-size: 6.9pt;
    line-height: 1.26;
}}
thead {{
    display: table-header-group;
}}
tr {{
    break-inside: avoid;
    page-break-inside: avoid;
}}
th {{
    background: #0f294a;
    color: #ffffff;
    font-weight: 600;
    padding: 4pt 4.5pt;
    border: 0.5px solid #0f294a;
    vertical-align: bottom;
}}
th code {{
    background: rgba(255, 255, 255, 0.16);
    color: #ffffff;
}}
td {{
    padding: 3.5pt 4.5pt;
    border-bottom: 0.5px solid #cbd5e1;
    border-left: 0.4px solid #e2e8f0;
    border-right: 0.4px solid #e2e8f0;
    vertical-align: top;
    word-wrap: break-word;
    overflow-wrap: break-word;
}}
table.wide-table th, table.wide-table td {{
    padding: 2.6pt 3.2pt;
}}
table.wide-table code {{
    font-size: 6.5pt;
    padding: 0.3pt 1.8pt;
}}
tbody tr:nth-child(even) {{
    background: #f8fafc;
}}
a {{
    color: #1d4ed8;
    text-decoration: none;
}}
"""


def find_browser() -> Path:
    for cand in BROWSER_CANDIDATES:
        if cand.exists():
            return cand
    raise FileNotFoundError("Neither Google Chrome nor Microsoft Edge was found for PDF rendering.")


def build_pdf(
    md_path: Path = DEFAULT_MD,
    pdf_path: Optional[Path] = None,
    lang: str = "en",
    title: Optional[str] = None,
    footer: Optional[str] = None,
    kicker: Optional[str] = None,
) -> Path:
    if lang not in LANG_DEFAULTS:
        raise ValueError(f"Unsupported --lang '{lang}'. Choose 'en' or 'pt'.")
    defaults = LANG_DEFAULTS[lang]

    md_path = md_path.resolve()
    if pdf_path is None:
        pdf_path = md_path.with_suffix(".pdf")
    else:
        pdf_path = pdf_path.resolve()

    eff_title = title or defaults["title"]
    eff_footer = footer or defaults["footer"]
    eff_kicker = kicker or defaults["kicker"]

    md_text = md_path.read_text(encoding="utf-8")
    body_html = markdown_to_html_body(md_text, md_path.parent, kicker=eff_kicker)
    css = build_css(eff_footer, defaults["page_counter"])

    full_html = f"""<!DOCTYPE html>
<html lang="{defaults['html_lang']}">
<head>
<meta charset="utf-8" />
<title>{html.escape(eff_title)}</title>
<style>{css}</style>
</head>
<body>
{body_html}
</body>
</html>
"""
    browser = find_browser()
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="connectome_pdf_") as tmp:
        html_file = Path(tmp) / "paper.html"
        html_file.write_text(full_html, encoding="utf-8")
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--allow-file-access-from-files",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_file.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if res.returncode != 0 or not pdf_path.exists():
            raise RuntimeError(f"PDF build failed (rc={res.returncode}): {res.stderr}")

    return pdf_path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Export a scientific Markdown manuscript to a publication-grade PDF.")
    ap.add_argument("--md", type=Path, default=DEFAULT_MD, help="Path to source Markdown file.")
    ap.add_argument("--pdf", type=Path, default=None, help="Path to output PDF file (default: <md>.pdf).")
    ap.add_argument("--lang", choices=["en", "pt"], default="en", help="Language preset for page counters and defaults.")
    ap.add_argument("--title", type=str, default=None, help="Override HTML document title.")
    ap.add_argument("--footer", type=str, default=None, help="Override running page footer text.")
    ap.add_argument("--kicker", type=str, default=None, help="Override header kicker label.")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    out = build_pdf(
        md_path=args.md,
        pdf_path=args.pdf,
        lang=args.lang,
        title=args.title,
        footer=args.footer,
        kicker=args.kicker,
    )
    print(f"PDF generated: {out} ({out.stat().st_size:,} bytes)")
