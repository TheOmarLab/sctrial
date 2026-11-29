"""Verify the pinned official gene symbol catalogs without network access."""

import ast
import hashlib
import json
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / "src/sctrial/interactive/atlas/data"


def records():
    module = (DATA / "msigdb-collections.js").read_text(encoding="utf-8")
    rows = ast.literal_eval(module.split("export const collections =", 1)[1].strip().rstrip(";"))
    return {
        (species, code): (name, count, size, sha) for species, code, name, count, size, sha in rows
    }


@pytest.mark.parametrize(
    ("species", "total", "count", "size", "sha"),
    [
        (
            "Hs",
            35,
            35092,
            29811152,
            "dfaa03d6061cb060ba6430fbf3f19fe5ff74bb58bdfaf7f3ea767e6b70f17c09",
        ),
        (
            "Mm",
            22,
            23881,
            16767213,
            "10ef5fa078473fba9d17196cec8b08e4221ddedf30b4d14da80bd3ce5f01c691",
        ),
    ],
)
def test_full_release_metadata(species, total, count, size, sha):
    catalog = records()
    assert sum(sp == species for sp, _ in catalog) == total
    assert catalog[species, "msigdb"][1:] == (count, size, sha)


@pytest.mark.parametrize(
    ("species", "code", "symbol", "expected_sha"),
    [
        (
            "Hs",
            "h.all",
            "ABCA1",
            "56bba1300555fb6302844fc8cdca63406eb50fa1a2472ec86468747efb3fb89b",
        ),
        (
            "Mm",
            "mh.all",
            "Abca1",
            "a3068abd9d5cba5c4415109dbe5233de27e5e51b027ad7d1e8451251ce67491f",
        ),
    ],
)
def test_bundled_hallmarks_match_official_gmt(species, code, symbol, expected_sha):
    _, count, size, sha = records()[species, code]
    data = (DATA / f"{code}.v2026.2.{species}.symbols.gmt").read_bytes()
    bundled = (DATA / "bundled-hallmarks.js").read_text(encoding="utf-8")
    embedded = json.loads(bundled.split("export const hallmarks =", 1)[1].strip().rstrip(";"))
    assert embedded[f"{species}:{code}"].encode("utf-8") == data
    assert size == len(data)
    assert hashlib.sha256(data).hexdigest() == sha == expected_sha
    rows = [line.split("\t") for line in data.decode("utf-8").splitlines()]
    assert len(rows) == len({row[0] for row in rows}) == count == 50
    assert all(len(row) >= 3 and row[1].startswith("https://www.gsea-msigdb.org/") for row in rows)
    assert symbol in next(row[2:] for row in rows if row[0] == "HALLMARK_ADIPOGENESIS")
