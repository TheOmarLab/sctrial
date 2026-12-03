"""Write the copy of the standalone atlas that is served at https://www.omar-lab.com/sctrial/atlas/.

The hosted copy is the standalone atlas with two additions: the canonical address of the page and
the usage statistics script (``hosted-usage-statistics.js``). The standalone itself, the installed
package and the local launcher are not changed and send no usage data.

Usage::

    python design/interactive-mode/build_hosted_atlas.py docs/build/html/atlas/index.html
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STANDALONE = HERE / "sctrial-interactive-preview.html"
STATISTICS = HERE / "hosted-usage-statistics.js"
CANONICAL = '<link rel="canonical" href="https://www.omar-lab.com/sctrial/atlas/">\n'


def build_hosted_atlas(standalone: bytes | None = None) -> bytes:
    """Return the hosted copy of the standalone atlas."""
    page = (STANDALONE.read_bytes() if standalone is None else standalone).decode("utf-8")
    script = STATISTICS.read_text(encoding="utf-8")
    for fragment in ("</script", "<!--"):
        if fragment in script.lower():
            raise ValueError(f"The usage statistics script must not contain {fragment!r}.")
    for tag in ("</head>", "</body>"):
        if page.count(tag) != 1:
            raise ValueError(
                f"Expected one {tag} in the standalone atlas, found {page.count(tag)}."
            )
    page = page.replace("</head>", CANONICAL + "</head>")
    page = page.replace("</body>", "<script>\n" + script + "</script>\n</body>")
    return page.encode("utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python build_hosted_atlas.py OUTPUT.html")
    target = Path(sys.argv[1])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(build_hosted_atlas())
