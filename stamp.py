"""Stamp a content version onto the page's CSS / JS / shader URLs (?v=...).

GitHub Pages lets browsers cache every file for 10 minutes, and a reload only re-checks the page itself - so a phone
can end up with the new index.html but the old style.css / app.js. Run this after editing any of them; the URLs then
change with the content and the browser fetches the new files.

usage: python stamp.py
"""
import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = ["index.html", "style.css", "js/app.js", "js/pipeline.js", "js/viewer.js",
         "shaders/parallax.vert", "shaders/parallax.frag"]
# references that get the version (each may already carry an old ?v=)
REFS = {
    "index.html": [r'style\.css', r'js/app\.js'],
    "js/app.js": [r'\./pipeline\.js', r'\./viewer\.js'],
    "js/viewer.js": [r'\./pipeline\.js', r'shaders/parallax\.vert', r'shaders/parallax\.frag'],
}
STAMP = r'(?:\?v=[0-9a-f]+)?'


def main():
    texts = {f: (ROOT / f).read_text(encoding="utf-8") for f in FILES}
    h = hashlib.sha256()
    for f in FILES:   # hash the content without any old stamps, so re-running is a no-op
        h.update(re.sub(r'\?v=[0-9a-f]+', '', texts[f]).encode())
    v = h.hexdigest()[:10]
    for f, refs in REFS.items():
        s = texts[f]
        for r in refs:
            s, n = re.subn(f"({r}){STAMP}(?=['\"])", rf"\g<1>?v={v}", s)
            assert n, f"{r} not found in {f}"
        if s != texts[f]:
            (ROOT / f).write_text(s, encoding="utf-8")
    print("version", v)


if __name__ == "__main__":
    main()
