"""Show Urdu + English text the right way round (right-to-left) in the web browser.

Editors like VS Code and the terminal lay every line out left-to-right, which scrambles the
order of mixed Urdu/English lines. This writes the text as a web page with right-to-left lines,
the Noto Naskh Arabic font (Noto Nastaliq Urdu leaves gaps in some letter pairs, e.g. آدھی), and
English words in colour: urdu_view.html in the project folder.

In VS Code: open urdu_view.html once, then click the "Show Preview" button (top right; Live
Preview extension). The preview tab stays open and refreshes by itself every time you run this
script on another file. Add --browser to open the page in Firefox instead.

Usage:
    python -m medquill.tools.show_urdu eval_sets/pakistan_rx_sentences.txt          # any text file
    python -m medquill.tools.show_urdu results/own_voice_medical_2__omni-ft.txt # benchmark results (REF/HYP)
    python -m medquill.tools.show_urdu transcripts/live_20261013_214109         # a folder: all its .txt files
    python -m medquill.tools.show_urdu eval_sets/pakistan_rx_ali eval_sets/pakistan_rx_sara   # several at once
    python -m medquill.tools.show_urdu eval_sets/pakistan_rx_sentences.txt --browser      # open in Firefox
"""

import html
import re
import sys
import webbrowser
from pathlib import Path

from medquill.paths import ROOT

OUT = ROOT / "urdu_view.html"

URDU = re.compile(r"[؀-ۿ]")
LATIN_RUN = re.compile(r"[A-Za-z][A-Za-z0-9/'.\-]*(?:\s+[A-Za-z0-9][A-Za-z0-9/'.\-]*)*")
LABELS = {"REF:": "correct", "HYP:": "model"}

STYLE = """
body { font-family: 'Noto Naskh Arabic', 'Noto Nastaliq Urdu', serif; font-size: 22px;
       line-height: 2.1; max-width: 1000px; margin: 24px auto; padding: 0 16px;
       background: #fdfdfb; color: #1b1b1b; }
h1 { font-family: sans-serif; font-size: 18px; color: #555; border-bottom: 1px solid #ddd; }
h2 { font-family: sans-serif; font-size: 15px; color: #777; margin: 18px 0 0; direction: ltr; }
p { margin: 2px 0; }
.en { font-family: sans-serif; font-size: 19px; color: #0b5cad; }
.tag { font-family: sans-serif; font-size: 13px; color: #fff; background: #888; border-radius: 4px;
       padding: 1px 6px; margin-left: 8px; }
.tag.correct { background: #2e7d32; } .tag.model { background: #ad5b0b; }
@media (prefers-color-scheme: dark) {
  body { background: #1d1d1f; color: #eee; } .en { color: #7cb8ff; } h1, h2 { color: #aaa; }
}
"""


def render_line(line):
    tag = ""
    for prefix, kind in LABELS.items():
        if line.startswith(prefix):
            tag, line = f'<span class="tag {kind}">{kind}</span>', line[len(prefix):].strip()
    if line.startswith("### "):
        return f"<h2>{html.escape(line[4:])}</h2>"
    parts, last = [], 0
    for m in LATIN_RUN.finditer(line):
        parts.append(html.escape(line[last:m.start()]))
        parts.append(f'<span class="en" dir="ltr">{html.escape(m.group(0))}</span>')
        last = m.end()
    parts.append(html.escape(line[last:]))
    direction = "rtl" if URDU.search(line) else "ltr"
    return f'<p dir="{direction}">{tag}{"".join(parts)}</p>'


def text_files(path):
    if path.is_dir():
        return sorted(path.glob("*.txt"))
    return [path]


def main():
    paths = [Path(p) for p in sys.argv[1:] if p != "--browser"]
    if not paths:
        sys.exit(__doc__)
    body = []
    for path in paths:
        if not path.exists():
            sys.exit(f"not found: {path}")
        body.append(f"<h1>{html.escape(str(path))}</h1>")
        for f in text_files(path):
            if path.is_dir():
                body.append(f"<h2>{html.escape(f.name)}</h2>")
            for line in f.read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    body.append(render_line(line.strip()))
    page = (f'<!doctype html><html><head><meta charset="utf-8"><title>{html.escape(paths[0].name)}</title>'
            f"<style>{STYLE}</style></head><body>{''.join(body)}</body></html>")
    OUT.write_text(page, encoding="utf-8")
    if "--browser" in sys.argv:
        webbrowser.open(OUT.as_uri())
        print(f"opened in the browser: {OUT}")
    else:
        print(f"written to {OUT.name}: the VS Code preview of it updates by itself "
              f"(first time: open {OUT.name}, then click Show Preview at the top right)")


if __name__ == "__main__":
    main()
