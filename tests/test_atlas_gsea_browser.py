"""The packaged TNBC example opens paired enrichment without a network gene-set download."""

from __future__ import annotations

import csv
import re
from urllib.parse import urlsplit

import pytest
import test_interactive_atlas as atlas

chromium_browser = atlas.browser


def test_bundled_tnbc_paired_hallmark(chromium_browser):
    from playwright.sync_api import expect

    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as context:
        rejected = []

        def local_assets_only(route):
            request = route.request
            url = urlsplit(request.url)
            if (
                request.method != "GET"
                or url.netloc != urlsplit(server.origin).netloc
                or url.path.endswith(".symbols.gmt")
            ):
                rejected.append(request.url)
                route.abort()
            else:
                route.continue_()

        context.route("**/*", local_assets_only)
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(server.origin)
        expect(page.locator("#atlasTitle")).to_have_text("Tumor immune atlas")
        expect(page.locator("#popName")).to_have_text("CD8 T cell")
        page.get_by_role("button", name="Paired GSEA").click()
        dialog = page.get_by_role("dialog", name="Gene set enrichment")
        expect(dialog.get_by_label("Gene set collection")).to_have_value("Hs:h.all")
        expect(dialog.get_by_label("Null model")).to_have_value("paired")
        dialog.get_by_role("button", name="Run GSEA").click()
        expect(dialog.locator('[data-gs="cohort"]')).to_contain_text(
            "5 paired participants · 18,637 ranked genes · 50 tested sets", timeout=30_000
        )
        expect(dialog.locator('[data-gs="cohort"]')).to_contain_text("Precomputed")
        dialog.locator('[data-gs="tableSection"] summary').click()
        dialog.get_by_label("Search tested pathways").fill("PROTEIN SECRETION")
        dialog.locator('[data-gs="table"] button').click()
        expect(dialog.locator("canvas")).to_have_attribute(
            "aria-label", re.compile(r"18,637 ranked genes.*rank 2,507.*94 matched genes")
        )
        with page.expect_download() as exported:
            dialog.get_by_role("button", name="Download TSV").click()
        download = exported.value
        with download.path().open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        assert len(rows) == 50
        assert {row["executed_permutations"] for row in rows} == {"32"}
        assert {row["paired_participants"] for row in rows} == {"5"}
        assert {row["exact"] for row in rows} == {"true"}
        selected = next(row for row in rows if row["pathway"] == "HALLMARK_PROTEIN_SECRETION")
        assert selected["reference_cells"] == "9082"
        assert selected["comparison_cells"] == "7040"
        assert float(selected["ES"]) == pytest.approx(0.4532786939)
        assert float(selected["NES"]) == pytest.approx(0.8324855963)
        assert float(selected["FDR"]) == pytest.approx(0.8661363636)
        assert selected["leading_edge"]
        assert not rejected
        assert not errors
