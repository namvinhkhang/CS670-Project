#!/usr/bin/env python3
"""Assemble the poster panels (poster/panels/*.md) and figures into a 24x36 in portrait draft and print it with headless Chromium.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/build_poster.py --poster poster [--chromium /usr/bin/chromium]

Writes poster/poster_draft.html, poster_draft.pdf (vector text, 300 dpi figures) and poster_preview.png (96 dpi) and prints the word count.
The draft checks that the text and the figures fit one 24x36 page at the README font sizes: every figure is placed at its native print
width (pixels / 300 dpi), so the point sizes inside it are true. Fails if the PDF has more than one page (content overflow).
Only the markdown subset used by the panels is converted: #/##/### headings, '- ' bullets, '> ' quote, paragraphs, images, **bold**.
"""
import argparse
import html
import re
import subprocess
from pathlib import Path

from PIL import Image

DPI = 300
LAYOUT = {"header": ["00_header.md"], "banner": ["00_banner.md"], "q": ["01_question.md"], "m": ["02_method.md"],
          "band": ["03_results.md"], "l2": ["04_signal.md", "06_contribution.md"], "r2": ["05_failures.md"],
          "footer": ["08_footer.md"]}
CSS = """
@page { size: 24in 36in; margin: 0 }
* { box-sizing: border-box; margin: 0; padding: 0 }
body { width: 24in; min-height: 36in; display: flex; flex-direction: column; background: #FFFFFF; color: #1A1A1A;
       font-family: Arial, "Liberation Sans", Helvetica, sans-serif; font-size: 26pt; line-height: 1.18 }
b { font-weight: 700 }
header { background: #0B2545; color: #FFFFFF; padding: 0.3in 0.75in 0.25in; text-align: center }
header h1 { font-size: 120pt; line-height: 1.0; letter-spacing: -1pt }
header h3 { font-size: 40pt; font-weight: 400; margin: 0.06in 0 0.1in; color: #B9D6F2 }
header p { font-size: 40pt } header p + p { font-size: 32pt; margin-top: 0.05in }
.banner { margin: 0.3in 0.75in 0; padding: 0.22in 0.35in; background: #DCEBF7; border-left: 0.2in solid #0072B2; font-size: 32pt }
main { flex: 1; display: grid; grid-template-columns: 10.9in 10.9in; column-gap: 0.7in; row-gap: 0.3in; padding: 0.3in 0.75in 0;
       align-content: start }
.band { grid-column: 1 / 3; display: grid; grid-template-columns: auto 1fr; column-gap: 0.5in; align-items: start;
        border-top: 4pt solid #0B2545; border-bottom: 4pt solid #0B2545; padding: 0.2in 0 }
.band > * { grid-column: 2 } .band > .fig { grid-column: 1; grid-row: 1 / span 9 }
h2 { font-size: 46pt; color: #0B2545; margin-bottom: 0.12in; line-height: 1.1 }
h3 { font-size: 34pt; color: #0B2545; margin: 0.15in 0 0.06in }
section + section { margin-top: 0.35in }
p { margin-bottom: 0.1in } .fig { margin: 0.08in 0 0.12in }
ul { padding-left: 0.42in; margin-bottom: 0.05in } li { margin-bottom: 0.07in }
footer { display: grid; grid-template-columns: 9.6in 1fr; column-gap: 0.7in; padding: 0.18in 0.75in 0.25in; margin-top: 0.25in;
         background: #F2F2F2; font-size: 20pt }
footer h3 { font-size: 26pt; margin-top: 0 } footer .sub:first-child { font-size: 24pt }
"""


# writes the height of each block (inches) into the title, read back with --dump-dom to show what to cut when the page overflows
MEASURE = ("<script>onload=()=>{const h=s=>[...document.querySelectorAll(s)].map(e=>+(e.getBoundingClientRect().height/96).toFixed(2));"
           "document.title=JSON.stringify({page:+(document.documentElement.scrollHeight/96).toFixed(2),header:h('header'),"
           "banner:h('.banner'),main:h('main > *'),sections:h('main section'),footer:h('footer')})}</script>")


def inline(s: str) -> str:
    s = html.escape(s, quote=False)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)


def md_to_html(text: str, poster: Path, words: list[str]) -> str:
    """Convert the panel markdown subset; images are placed at their native print width. Collects visible words."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)  # source notes stay in the md only
    out, ul, sub = [], False, False
    for line in text.splitlines() + [""]:
        if ul and not line.startswith("- "):
            out.append("</ul>")
            ul = False
        m = re.match(r"!\[.*?\]\((.+?)\)", line)
        if m:
            src = (poster / "panels" / m.group(1)).resolve()
            w = Image.open(src).width / DPI
            out.append(f'<div class="fig"><img src="{src.relative_to(poster.resolve())}" style="width:{w:.2f}in"></div>')
            continue
        if line.strip():
            words += re.sub(r"[#>*\-]", " ", line).split()
        if line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            if level == 3:  # a ### heading opens a sub-block (footer columns)
                out.append(("</div>" if sub else "") + '<div class="sub">')
                sub = True
            out.append(f"<h{level}>{inline(line[level:].strip())}</h{level}>")
        elif line.startswith("- "):
            out.append(("" if ul else "<ul>") + f"<li>{inline(line[2:])}</li>")
            ul = True
        elif line.startswith("> "):
            out.append(f"<p>{inline(line[2:])}</p>")
        elif line.strip():
            out.append(f"<p>{inline(line)}</p>")
    return "\n".join(out + (["</div>"] if sub else []))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poster", required=True, type=Path)
    ap.add_argument("--chromium", default="/usr/bin/chromium")
    a = ap.parse_args()
    words: list[str] = []
    part = {}
    for k, fs in LAYOUT.items():
        blocks = [md_to_html((a.poster / "panels" / f).read_text(), a.poster, words) for f in fs]
        # band and footer children must be direct grid items, so they get no <section> wrapper
        part[k] = "\n".join(blocks) if k in ("band", "footer") else "\n".join(f"<section>{b}</section>" for b in blocks)
    n_body = len(words)
    page = (f"<!doctype html><meta charset='utf-8'><title>Poster draft</title><style>{CSS}</style>"
            f"<header>{part['header']}</header><div class='banner'>{part['banner']}</div>"
            f"<main><div>{part['q']}</div><div>{part['m']}</div><div class='band'>{part['band']}</div>"
            f"<div>{part['l2']}</div><div>{part['r2']}</div></main><footer>{part['footer']}</footer>{MEASURE}")
    out = a.poster / "poster_draft.html"
    out.write_text(page)
    pdf, png = a.poster / "poster_draft.pdf", a.poster / "poster_preview.png"
    common = [a.chromium, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars"]
    subprocess.run(common + ["--no-pdf-header-footer", f"--print-to-pdf={pdf.resolve()}", out.resolve().as_uri()], check=True,
                   capture_output=True)
    subprocess.run(common + [f"--screenshot={png.resolve()}", "--window-size=2304,3456", out.resolve().as_uri()], check=True,
                   capture_output=True)
    pages = len(re.findall(rb"/Type\s*/Page[^s]", pdf.read_bytes()))
    dom = subprocess.run(common + ["--window-size=2304,3456", "--virtual-time-budget=3000", "--dump-dom", out.resolve().as_uri()],
                         check=True, capture_output=True, text=True).stdout
    print("block heights (in):", html.unescape(re.search(r"<title>(.*?)</title>", dom).group(1)))
    print(f"{n_body} words of panel text (incl. references); PDF pages: {pages}; wrote {out}, {pdf}, {png}")
    assert pages == 1, "content overflows the 24x36 page: shorten text or shrink a figure"


if __name__ == "__main__":
    main()
