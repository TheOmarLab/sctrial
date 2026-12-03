"""Recover a native study, its recorded analyses, and the open plot after a browser refresh."""

import hashlib
import json
import os
from pathlib import Path

import anndata as ad
import pandas as pd
import pytest
import test_interactive_atlas as atlas
from test_atlas_h5ad_export_browser import (
    menu_results,
    open_study,
    read_archive,
    run_gsea,
    save_study,
    select_result,
)

chromium_browser = atlas.browser
public_h5ad = atlas.public_h5ad


def expect_saved(page):
    from playwright.sync_api import expect

    expect(page.locator("#sessionSaveStatus")).to_have_attribute(
        "data-session-state", "saved", timeout=120_000
    )


def reload_saved(page, title):
    from playwright.sync_api import expect

    expect_saved(page)
    demo_requests = []

    def track(request):
        if request.url.endswith(("/data/study.json", "/data/map.bin")):
            demo_requests.append(request.url)

    page.on("request", track)
    page.reload()
    expect(page.locator("#atlasTitle")).to_have_text(title, timeout=120_000)
    expect(page.locator("#instrument")).to_have_attribute("aria-busy", "false", timeout=120_000)
    expect(page.get_by_role("dialog", name="Review your study")).to_be_hidden()
    page.remove_listener("request", track)
    assert not demo_requests


def test_refresh_restores_native_gene_participant_and_gsea_panels(
    chromium_browser, public_h5ad, tmp_path
):
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_AML_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_AML_H5AD to the complete processed GSE116256 study.")
    original = Path(filename)
    data = ad.read_h5ad(original, backed="r")
    try:
        assert data.n_obs == 38_407
        counts = data.obs[data.obs.participant_id.eq("AML314")].visit.value_counts().to_dict()
        assert counts["Pre"] > 0 and counts["Post"] > 0
    finally:
        data.file.close()

    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        page = ctx.new_page()
        errors, file_choosers = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("filechooser", lambda chooser: file_choosers.append(chooser))
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(original))
        setup = page.get_by_role("dialog", name="Review your study")
        setup.locator("[data-im=geneCatalog]").select_option("manual")
        setup.locator("[data-im=catalog]").select_option("reactome")
        setup.locator("[data-im=signalOptions] summary").click()
        for gene in ("CD3D", "GZMB"):
            setup.get_by_label("Find a gene", exact=True).fill(gene)
            setup.get_by_role("button", name="Add gene").click()
        setup.get_by_role("button", name="Explore study").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(original), timeout=120_000)

        def choose_population(label):
            page.locator("#choosePop").click()
            page.locator("#popList button").filter(has=page.get_by_text(label, exact=True)).click()

        choose_population("CTL")
        page.get_by_role("button", name="Gene expression", exact=True).click()
        gene = page.get_by_role("combobox", name="Gene", exact=True)
        gene.select_option(label="GZMB")
        browse = page.get_by_role("combobox", name="Browse by", exact=True)
        browse.select_option("participant")
        participant = page.get_by_label("Choose value", exact=True)
        participant.select_option(label="AML314")
        shown_before = page.locator("#cohortCells").inner_text()
        assert int(shown_before.replace(",", "")) in counts.values()
        reload_saved(page, atlas.default_title(original))
        scoped_evidence = page.get_by_role("region", name="Selected map panel evidence")
        expect(
            scoped_evidence.get_by_label("Gene", exact=True).locator("option:checked")
        ).to_have_text("GZMB")
        expect(page.locator("#popName")).to_have_text("CTL")
        expect(browse).to_have_value("participant")
        expect(participant.locator("option:checked")).to_have_text("AML314")
        expect(page.locator("#cohortCells")).to_have_text(shown_before)
        for visit in ("Pre", "Post"):
            expect(page.locator("#map")).to_have_attribute(
                "data-visible-" + visit.lower(), str(counts[visit])
            )
        page.get_by_role("button", name="Clear grouping", exact=True).click()
        page.get_by_role("button", name="Pathways", exact=True).click()

        tables = {}
        for population in ("CTL", "B"):
            choose_population(population)
            table = run_gsea(page, "Hs:h.all")
            (run_id,) = set(menu_results(page)) - set(tables)
            assert {row["population"] for row in table.values()} == {population}
            tables[run_id] = table
        ids = list(tables)
        common = set(tables[ids[0]]) & set(tables[ids[1]])
        pathway = next(
            k
            for k in sorted(common)
            if all(tables[i][k]["FDR"] and tables[i][k]["NES"] for i in ids)
        )
        active = ids[1]
        selected = json.dumps(["gsea", active, pathway], separators=(",", ":"))
        select_result(page, selected)
        query = menu_results(page)[active][pathway]
        page.locator("#resultSearch").fill(query)
        chart = page.locator("#resultBars")
        chart.get_by_role("button", name="Running ES", exact=True).click()
        chart.get_by_role("button", name="Side by side", exact=True).click()
        chart.locator("[data-ep-control=group]").select_option("population")

        def curve_state(choose_ranks):
            expect(page.locator("#resultSet")).to_have_value(active)
            expect(page.locator("#resultTerm")).to_have_value(selected)
            expect(chart.locator("[data-ep-control=group]")).to_have_value("population")
            expect(chart.locator(".ep-side-panel")).to_have_count(2)
            states = {}
            for offset, rid in enumerate(ids):
                panel = chart.locator(f'[data-ep-panel="{rid}"]')
                row = tables[rid][pathway]
                expect(panel.locator(".ep-panel-name")).to_have_text(row["population"])
                line = panel.locator("path[data-ep-points]")
                rug = panel.locator("path[data-ep-hits]")
                expect(line).to_have_attribute("data-ep-points", row["ranked_genes"])
                expect(rug).to_have_attribute("data-ep-hits", row["matched_genes"])
                slider = panel.get_by_role("slider", name="Inspect gene rank")
                if choose_ranks:
                    slider.press("Home")
                    for _ in range(offset + 1):
                        slider.press("ArrowRight")
                expect(slider).to_have_value(str(offset + 2))
                digest = hashlib.sha256((line.get_attribute("d") + rug.get_attribute("d")).encode())
                states[rid] = (digest.hexdigest(), slider.get_attribute("aria-valuetext"))
            return states

        menu = menu_results(page)
        before = curve_state(choose_ranks=True)
        reload_saved(page, atlas.default_title(original))
        assert menu_results(page) == menu
        expect(page.locator("#resultSearch")).to_have_value(query)
        assert curve_state(choose_ranks=False) == before
        assert not file_choosers

        saved = save_study(page, tmp_path / "restored")
        runs = read_archive(saved)
        assert set(runs) == set(tables)
        for rid, rows in tables.items():
            results = runs[rid]["results"]
            assert set(results.index) == set(rows)
            for key in ("NES", "FDR"):
                expected = pd.Series(
                    {k: float(row[key]) if row[key] else float("nan") for k, row in rows.items()}
                )
                pd.testing.assert_series_equal(
                    results[key].sort_index(),
                    expected.sort_index(),
                    check_names=False,
                    check_exact=True,
                )
        open_study(page, saved)
        assert menu_results(page) == menu

        # Loading another study in a second tab must not overwrite this tab's study or runs.
        other = ctx.new_page()
        other.goto(server.origin)
        expect(other.locator("#atlasTitle")).to_have_text(atlas.default_title(saved), timeout=120_000)
        second, _ = public_h5ad
        open_study(other, second)
        reload_saved(other, atlas.default_title(second))
        assert menu_results(other) == {}
        reload_saved(page, atlas.default_title(saved))
        expect(page.locator("[data-layer=pathway]")).to_be_visible()
        assert menu_results(page) == menu
        other.locator("#openNotes").click()
        other.once("dialog", lambda dialog: dialog.accept())
        other.locator("#forgetSession").click()
        expect(other.locator("#sessionSaveStatus")).to_have_attribute(
            "data-session-state", "cleared"
        )
        expect(other.locator("#atlasTitle")).to_have_text(atlas.default_title(second))
        other.reload()
        expect(other.locator("#atlasTitle")).to_have_text("Tumor immune atlas", timeout=120_000)
        reload_saved(page, atlas.default_title(saved))
        assert menu_results(page) == menu
        assert not errors
