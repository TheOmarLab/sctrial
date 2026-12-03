"""Assemble a self-contained workspace for both the local server and offline use."""

from __future__ import annotations

import base64
import json
from importlib.resources import files

_STYLES = (
    "dialog",
    "cohort",
    "results",
    "pins",
    "canvas",
    "mapping",
    "studio",
    "sheets",
    "editor",
    "evidence",
    "matrix",
    "app-menu",
    "atlas",
    "atlas-signal",
    "embedded-worksheet",
)
_SCRIPTS = (
    "csv",
    "cohort",
    "results",
    "pins",
    "canvas",
    "mapping",
    "chrome",
    "sheets",
    "matrix",
    "evidence",
    "app-menu",
    "cell-art",
    "gene-sets",
    "atlas-data",
    "atlas-signal",
    "atlas-scene",
    "atlas",
    "studio",
)


def build_workspace() -> bytes:
    """Return the offline document with its data, scripts, styles and font embedded."""
    assets = files("sctrial.interactive").joinpath("assets")

    def read(name: str) -> str:
        return assets.joinpath(name).read_text(encoding="utf-8")

    sample = json.loads(read("example.json"))
    molecular = json.loads(read("molecular-demo.json"))
    sample["cellDistributions"] = json.loads(read("cell-distributions.json"))
    for feature in sample["features"]:
        feature.update(kind="module", unit="Mean module score")
    sample["features"].extend(molecular["features"])
    sample["populations"].extend(molecular.get("additionalPopulations", []))
    # The molecular example uses the original study's participant, visit, and population keys.
    scores = {
        (row["id"], row["visit"], row["population"]): row["scores"]
        for row in molecular["observations"]
    }
    for row in sample["observations"]:
        row["scores"].update(scores[(row["id"], row["visit"], row["population"])])
    for contrast, rows in molecular["results"].items():
        sample["results"].setdefault(contrast, []).extend(rows)
    sample["resultWarnings"] = molecular["resultWarnings"]
    sample["study"]["molecular"] = {
        **molecular["provenance"],
        "additionalPopulations": molecular["additionalPopulations"],
    }
    fixture = json.dumps(sample, separators=(",", ":"), ensure_ascii=False)

    fonts = files("sctrial.interactive").joinpath("atlas").joinpath("fonts")
    font = base64.b64encode(fonts.joinpath("inter-variable.woff2").read_bytes()).decode("ascii")
    license_text = fonts.joinpath("OFL-Inter.txt").read_text(encoding="utf-8").strip()
    font_style = read("font.css").replace("/*LICENSE*/", f"/* {license_text} */")
    font_style = font_style.replace("__INTER_WOFF2__", font)
    style = "\n".join([font_style, *(read(name + ".css") for name in _STYLES)])
    scripts = "\n".join(read(name + ".js") for name in _SCRIPTS)
    return (
        read("shell.html")
        .replace("/*STYLE*/", style)
        .replace("/*SCRIPT*/", scripts)
        .replace("/*FIXTURE*/", fixture)
        .replace("/*ATLAS_FIXTURE*/", read("atlas-example.json").replace("<", r"\u003c"))
        .encode("utf-8")
    )
