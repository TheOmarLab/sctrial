"""The released public composition atlas requires a source H5AD for molecular analysis."""

from urllib.parse import urlsplit

import test_interactive_atlas as atlas
from test_atlas_h5ad_export_browser import select_result

chromium_browser = atlas.browser
public_h5ad = atlas.public_h5ad


def test_public_molecular_tabs_open_in_place_until_user_chooses_a_file(chromium_browser):
    from playwright.sync_api import expect

    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        paths = []
        page = ctx.new_page()
        ctx.on("request", lambda req: paths.append(urlsplit(req.url).path))
        page.goto(server.origin)
        expect(page.locator("#atlasTitle")).to_have_text("Tumor immune atlas")
        # Opening a source file is optional until a molecular action is requested.
        entry = page.locator("#openGsea")
        expect(entry).to_be_attached()
        dialog = page.get_by_role("dialog", name="Open an H5AD")

        def dismiss_file_picker():
            expect(dialog.get_by_label("Choose an H5AD file")).to_be_attached()
            dialog.press("Escape")
            expect(dialog).to_be_hidden()

        expect(entry).to_be_hidden()
        expression = page.get_by_role("button", name="Gene expression", exact=True)
        expression.click()
        expect(dialog).to_be_hidden()
        expect(expression).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#pathwayEmpty")).to_contain_text("expression matrix")
        page.get_by_role("button", name="Open a study with expression").click()
        dismiss_file_picker()
        expect(entry).to_be_hidden()
        pathways = page.get_by_role("button", name="Pathways", exact=True)
        pathways.click()
        expect(dialog).to_be_hidden()
        expect(pathways).to_have_attribute("aria-pressed", "true")
        expect(entry).to_be_hidden()
        page.get_by_role("button", name="Open a study with expression").click()
        dismiss_file_picker()
        expect(entry).to_be_hidden()
        page.get_by_role("button", name="Populations", exact=True).click()
        expect(entry).to_be_hidden()
        assert not any(
            p.endswith(("tnbc-paired-rankings.json.gz", "tnbc-hallmark-swaps.json.gz"))
            for p in paths
        )


def test_completed_collections_survive_remapping_and_stop_at_the_file_boundary(
    chromium_browser, public_h5ad
):
    """Use two complete collections and all observations of the local Sade-Feldman H5AD."""
    import csv
    import os
    import re
    from pathlib import Path

    import pytest
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_SADE_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_SADE_H5AD to the complete Sade-Feldman v6 H5AD.")
    path = Path(filename)
    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(server.origin)

        def upload(file):
            page.get_by_role("button", name="Open H5AD").click()
            page.get_by_label("Choose an H5AD file").set_input_files(str(file))
            page.locator("[data-im=geneCatalog]").select_option("manual")
            page.locator("[data-im=catalog]").select_option("reactome")
            page.locator("[data-im=build]").click()
            expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(file), timeout=120_000)

        upload(path)
        page.locator("#choosePop").click()
        page.locator("#popList button").filter(
            has=page.get_by_text("Exhausted CD8 T cells", exact=True)
        ).click()
        page.get_by_role("button", name="Pathways", exact=True).click()
        visible_picker = page.locator("#firstPathway")
        expect(visible_picker.locator('option:not([value=""])')).to_have_count(3)
        visible_picker.select_option(index=1)
        visible_picker = page.locator('#evidence [data-ev-select="pathway"]')
        expect(visible_picker).to_be_visible(timeout=120_000)
        gsea = page.get_by_role("dialog", name="Gene set enrichment")

        def exported_statistics():
            with page.expect_download() as event:
                gsea.locator("[data-gs=export]").click()
            download = event.value
            with download.path().open() as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            download.delete()
            return {
                row["pathway"]: [row[k] for k in ("ES", "NES", "nominal_p", "FDR")] for row in rows
            }

        by_run = []
        hallmark_stats = {}
        for collection in ("Hs:h.all", "active"):
            page.locator("#openGsea").click()
            gsea.locator("[data-gs=collection]").select_option(collection)
            gsea.locator("[data-gs=settings]").evaluate("el => el.open = true")
            gsea.locator("[data-gs=permutations]").fill("64")
            gsea.locator("[data-gs=run]").click()
            expect(gsea.locator("[data-gs=result]")).to_be_visible(timeout=150_000)
            tested = int(
                re.search(r"[\d,]+", gsea.locator("[data-gs=tableTitle]").inner_text())[0].replace(
                    ",", ""
                )
            )
            if collection == "Hs:h.all":
                assert tested == 50
                hallmark_stats = exported_statistics()
            else:
                assert 0 < tested <= 3
            by_run.append(tested)
            gsea.get_by_role("button", name="Close GSEA").click()
            # No "save" or confirmation click. Each successful run adds all of its terms.
            for key in ('#evidence [data-ev-select="pathway"]', "#quickFeature"):
                for i, n in enumerate(by_run, 1):
                    expect(page.locator(f'{key} optgroup[label^="Run {i} "] option')).to_have_count(
                        n
                    )
        wanted = "HALLMARK_INTERFERON_GAMMA_RESPONSE"
        row = visible_picker.locator('optgroup[label^="Run 1 "] option').filter(has_text=wanted)
        value = row.get_attribute("value")
        visible_picker.select_option(value)
        expect(page.locator("#resultTerm option:checked")).to_have_text(wanted)
        expect(page.locator("#resultNumbers")).to_contain_text("NES")
        expect(page.locator("#resultProjection")).to_be_visible()
        expect(page.locator("#resultTerm").locator("option")).to_have_count(by_run[0])
        page.locator("#browseFeatures").click()
        catalog = page.get_by_role("dialog", name="Gene-set library")
        catalog.get_by_role("searchbox").fill(wanted)
        catalog.get_by_role("button", name=re.compile(wanted)).click()
        expect(page.locator("#resultTerm")).to_have_value(value)

        # Remount this same File after changing visit order. Its recorded contrast is immutable.
        page.locator("#editStudyFields").click()
        settings = page.get_by_role("dialog", name="Study settings")
        settings.locator("[data-im=baseline]").select_option(label="Post")
        settings.locator("[data-im=followup]").select_option(label="Pre")
        settings.locator("[data-im=build]").click()
        expect(settings).to_be_hidden(timeout=120_000)
        page.get_by_role("button", name="Pathways", exact=True).click()
        select_result(page, value)
        expect(page.locator("#resultHeaderVisits")).to_have_text("Pre → Post")
        page.locator("#redoEnrichment").click()
        expect(gsea.locator("[data-gs=scope]")).to_contain_text("Pre → Post")
        expect(gsea.locator("[data-gs=permutations]")).to_have_value("64")
        gsea.locator("[data-gs=run]").click()
        expect(gsea.locator("[data-gs=result]")).to_be_visible(timeout=150_000)
        assert exported_statistics() == hallmark_stats
        gsea.get_by_role("button", name="View in Pathways").click()
        expect(
            page.locator("#resultTerm").locator('optgroup[label^="Run 3 "] option')
        ).to_have_count(50)
        expect(page.locator("#resultHeaderVisits")).to_have_text("Pre → Post")

        other, _ = public_h5ad
        upload(other)
        page.get_by_role("button", name="Pathways", exact=True).click()
        expect(page.locator('#firstPathway option:not([value=""])')).to_have_count(3)
        expect(page.locator("#resultSet").locator('option:not([value=""])')).to_have_count(0)
        assert not errors
