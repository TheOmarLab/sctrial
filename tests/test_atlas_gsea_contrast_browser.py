"""Verify the result contrast against paired runs in the complete native GSE116256 study."""

import csv
import json
import os
from pathlib import Path

import numpy as np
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


def test_reverse_visit_contrast_and_study_group_in_all_plots(chromium_browser, tmp_path):
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_AML_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_AML_H5AD to the complete processed GSE116256 H5AD.")
    source = Path(filename)
    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(source))
        mapping = page.get_by_role("dialog", name="Review your study")
        mapping.locator("[data-im=geneCatalog]").select_option("manual")
        mapping.locator("[data-im=catalog]").select_option("reactome")
        mapping.locator("[data-im=advanced]").evaluate("el => el.open = true")
        mapping.locator("[data-im=arm]").select_option("disease_group")
        mapping.locator("[data-im=build]").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(source), timeout=120_000)
        page.locator("[data-layer=pathway]").click()
        page.locator("#choosePop").click()
        page.locator("#popList button").filter(has=page.get_by_text("CTL", exact=True)).click()
        dialog = page.get_by_role("dialog", name="Gene set enrichment")
        chart = page.locator("#resultBars")
        selector = page.locator("#resultTerm")

        def finish_run():
            dialog.locator("[data-gs=run]").click()
            expect(dialog.locator("[data-gs=result]")).to_be_visible(timeout=150_000)
            with page.expect_download() as event:
                dialog.locator("[data-gs=export]").click()
            download = event.value
            with download.path().open() as stream:
                rows = {row["pathway_id"]: row for row in csv.DictReader(stream, delimiter="\t")}
            download.delete()
            dialog.get_by_role("button", name="Close GSEA").click()
            return rows

        def verify_candidate(reference, comparison, group):
            expect(dialog.locator("[data-gs=referenceLevel]")).to_have_value(reference)
            expect(dialog.locator("[data-gs=comparisonLevel]")).to_have_value(comparison)
            expect(dialog.locator("[data-gs=arm] option:checked")).to_have_text(group)
            expect(dialog.locator("[data-gs=populationSummary]")).to_contain_text("CTL")
            expect(dialog.locator("[data-gs=permutations]")).to_have_value("64")

        def choose(run):
            select_result(page, json.dumps(["gsea", run, term], separators=(",", ":")))
            expect(page.locator("#resultSet")).to_have_value(run)

        forward = run_gsea(page, "Hs:h.all")
        (forward_id,) = menu_results(page)
        term = next(
            k
            for k, row in forward.items()
            if row["pathway"] == "HALLMARK_INTERFERON_GAMMA_RESPONSE"
        )
        # Native obs counts within participants who have CTLs at both recorded visits.
        assert (
            int(forward[term]["paired_participants"]),
            int(forward[term]["reference_cells"]),
            int(forward[term]["comparison_cells"]),
        ) == (11, 98, 902)
        all_groups = forward[term]["group"]
        choose(forward_id)
        chart.get_by_role("button", name="Side by side", exact=True).click()
        axis = chart.locator("[data-ep-control=group]")
        axis.select_option(label="Arm (disease_group)")
        single = chart.locator(".ep-side-panel")
        expect(single).to_have_count(1)
        assert single.bounding_box()["width"] == pytest.approx(
            chart.locator(".ep-side-panels").bounding_box()["width"], abs=1
        )
        chart.get_by_role("button", name="Set up arm-specific GSEA").click()
        expect(dialog.locator("[data-gs=arm]")).to_be_focused()
        dialog.get_by_role("button", name="Close GSEA").click()
        chart.get_by_role("button", name="Single plot", exact=True).click()
        chart.get_by_role("button", name="Run reverse contrast").click()
        verify_candidate("Post", "Pre", all_groups)
        reverse = finish_run()
        (reverse_id,) = set(menu_results(page)) - {forward_id}
        assert reverse[term]["reference_visit"] == "Post"
        assert reverse[term]["comparison_visit"] == "Pre"
        assert reverse[term]["reference_cells"] == forward[term]["comparison_cells"]
        assert reverse[term]["comparison_cells"] == forward[term]["reference_cells"]
        assert reverse[term]["population"] == forward[term]["population"] == "CTL"
        assert reverse[term]["paired_participants"] == forward[term]["paired_participants"]
        assert float(reverse[term]["ES"]) * float(forward[term]["ES"]) < 0

        # Swap inside the dialog, then save this actual forward run within the recorded Treatment group.
        choose(reverse_id)
        page.locator("#redoEnrichment").click()
        verify_candidate("Post", "Pre", all_groups)
        dialog.locator("[data-gs=reverse]").click()
        verify_candidate("Pre", "Post", all_groups)
        dialog.locator("[data-gs=arm]").select_option(label="Treatment")
        verify_candidate("Pre", "Post", "Treatment")
        grouped = finish_run()
        (grouped_id,) = set(menu_results(page)) - {forward_id, reverse_id}
        assert {row["group"] for row in grouped.values()} == {"Treatment"}
        assert {row["reference_visit"] for row in grouped.values()} == {"Pre"}
        assert {row["comparison_visit"] for row in grouped.values()} == {"Post"}
        tables = {forward_id: forward, reverse_id: reverse, grouped_id: grouped}

        def check_plots():
            choose(forward_id)
            control = chart.get_by_role("combobox", name="Study contrast", exact=True)
            for mode in ("NES bars", "Dot plot", "Heatmap", "Running ES"):
                chart.get_by_role("button", name=mode, exact=True).click()
                expect(chart.locator(".ep-contrast")).to_be_visible()
                assert set(
                    control.locator("option").evaluate_all("a => a.map(x => x.value)")
                ) == set(tables)
                for run in (reverse_id, grouped_id, forward_id):
                    row = tables[run][term]
                    estimates = [float(r["FDR"]) for r in tables[run].values() if r["FDR"]]
                    control.select_option(run)
                    expect(page.locator("#resultSet")).to_have_value(run)
                    summary = chart.locator(".ep-run-summary")
                    expect(summary).to_contain_text(
                        f"{sum(fdr <= 0.05 for fdr in estimates)} of {len(estimates)} pathways at FDR ≤ 0.05"
                    )
                    expect(summary).to_contain_text(
                        f"{row['paired_participants']} paired participants"
                    )
                    expect(summary).to_contain_text(
                        f"{row['comparison_visit']} − {row['reference_visit']}"
                    )
                    expect(control).to_have_value(run)
                    expect(control.locator("option:checked")).to_contain_text(
                        row["comparison_visit"] + " vs " + row["reference_visit"]
                    )
                    expect(control.locator("option:checked")).to_contain_text(row["group"])
                    expect(page.locator("#resultHeaderVisits")).to_have_text(
                        row["reference_visit"] + " → " + row["comparison_visit"]
                    )
                    expect(chart.locator(".ep-contrast")).to_contain_text(
                        f"Positive NES · upper end of the {row['comparison_visit']} − {row['reference_visit']} ranking"
                    )
                    expect(chart.locator(".ep-contrast")).to_contain_text(
                        "Negative NES · lower end"
                    )
                    assert json.loads(selector.input_value())[1:] == [run, term]
                    if mode == "Running ES":
                        expect(chart.locator("path[data-ep-points]")).to_have_attribute(
                            "data-ep-points", row["ranked_genes"]
                        )
                        expect(chart.get_by_role("slider", name="Inspect gene rank")).to_have_value(
                            row["peak_rank"]
                        )
                    else:
                        cell = chart.locator(f'button[data-ep-term="{term}"][data-ep-nes]')
                        expect(cell).to_be_visible()
                        assert float(cell.get_attribute("data-ep-nes")) == float(row["NES"])

            for mode in ("NES bars", "Dot plot", "Running ES"):
                chart.get_by_role("button", name=mode, exact=True).click()
                chart.get_by_role("button", name="Side by side", exact=True).click()
                chart.locator('[data-ep-control="group"]').select_option("contrast")
                panels = chart.locator("[data-ep-panel]")
                expect(panels).to_have_count(2)
                expect(chart.locator(".ep-contrast .ep-direction-key")).to_have_count(0)
                for run in (forward_id, reverse_id):
                    panel = chart.locator(f'[data-ep-panel="{run}"]')
                    row = tables[run][term]
                    estimates = [float(r["FDR"]) for r in tables[run].values() if r["FDR"]]
                    key = panel.locator(".ep-panel-direction")
                    expect(key).to_contain_text(
                        f"{row['comparison_visit']} − {row['reference_visit']} ranking"
                    )
                    expect(key).to_contain_text("toward the upper end")
                    expect(key).to_contain_text("Negative toward the lower end")
                    expect(panel.locator(".ep-panel-name")).to_have_text(
                        row["comparison_visit"] + " − " + row["reference_visit"]
                    )
                    expect(panel.locator(".ep-panel-context")).to_contain_text(
                        row["reference_visit"] + " → " + row["comparison_visit"]
                    )
                    if mode == "Running ES":
                        expect(panel.get_by_role("slider", name="Inspect gene rank")).to_have_value(
                            tables[run][term]["peak_rank"]
                        )
                    else:
                        cell = panel.locator(f'button[data-ep-term="{term}"]')
                        expect(cell).to_be_visible()
                        assert float(cell.get_attribute("data-ep-nes")) == float(
                            tables[run][term]["NES"]
                        )
                if mode == "Running ES":
                    chart.get_by_role("button", name="NES bars", exact=True).click()
                    turn_page = page.locator("#resultNext")
                    if turn_page.is_disabled():
                        turn_page = page.locator("#resultPrev")
                    turn_page.click()
                    chart.get_by_role("button", name="Running ES", exact=True).click()
                    for run in (forward_id, reverse_id):
                        panel = chart.locator(f'[data-ep-panel="{run}"]')
                        expect(panel.get_by_role("slider", name="Inspect gene rank")).to_have_value(
                            tables[run][term]["peak_rank"]
                        )
                chart.get_by_role("button", name="Single plot", exact=True).click()
                expect(panels).to_have_count(0)

            choose(grouped_id)
            page.get_by_role("button", name="Map analyzed cells").click()
            cell_map = page.get_by_role("dialog", name="HALLMARK_INTERFERON_GAMMA_RESPONSE")
            expect(cell_map).to_be_visible(timeout=120_000)
            expect(cell_map).to_contain_text("1,000 analyzed cells")
            canvas = cell_map.locator("canvas").first
            expect(canvas).to_have_attribute("data-visible-pre", "98")
            expect(canvas).to_have_attribute("data-visible-post", "902")
            cell_map.get_by_role("button", name="Post · 902 cells").click()
            expect(cell_map.get_by_role("button", name="Post · 902 cells")).to_have_attribute(
                "aria-pressed", "true"
            )
            cell_map.get_by_role("button", name="Close analyzed cell map").click()
            expect(page.locator("#resultSet")).to_have_value(grouped_id)

        check_plots()
        archive = save_study(page, tmp_path / "contrast")
        runs = read_archive(archive)
        assert set(runs) == set(tables)
        for run_id, table in tables.items():
            saved = runs[run_id]
            row = table[term]
            assert list(saved["visits"]) == [row["reference_visit"], row["comparison_visit"]]
            assert saved["mapping"]["baseline"] == row["reference_visit"]
            assert saved["mapping"]["followup"] == row["comparison_visit"]
            assert saved["mapping"]["arm"] == "disease_group"
            assert saved["armLabel"] == row["group"]
            assert saved["populationLabel"] == "CTL"
            assert saved["results"].loc[term, "NES"] == float(row["NES"])
            assert saved["results"].loc[term, "FDR"] == float(row["FDR"])
        # Swapping visits negates the measured paired change for each gene. Stratified GSEA
        # normalizes scores within its own null, so compare the ranking directly.
        before = runs[forward_id]["ranking"]["score"].sort_index()
        after = runs[reverse_id]["ranking"]["score"].sort_index()
        np.testing.assert_array_equal(before.index, after.index)
        np.testing.assert_array_equal(before.values, -after.values)
        page.reload()
        open_study(page, archive)
        page.set_viewport_size({"width": 390, "height": 844})
        check_plots()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
        assert not errors


def test_cell_type_pair_within_a_third_visit(chromium_browser):
    import anndata as ad
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_AML_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_AML_H5AD to the complete processed GSE116256 H5AD.")
    source = Path(filename)
    dataset = ad.read_h5ad(source, backed="r")
    try:
        selected = dataset.obs.loc[
            dataset.obs["timepoint"].eq("LatePost") & dataset.obs["cell_type"].isin(["B", "CTL"])
        ]
        counts = selected.groupby(["participant_id", "cell_type"], observed=True).size().unstack()
        complete = counts.loc[counts[["B", "CTL"]].gt(0).all(axis=1)]
    finally:
        dataset.file.close()
    assert len(complete) >= 2

    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        page = ctx.new_page()
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(source))
        mapping = page.get_by_role("dialog", name="Review your study")
        mapping.locator("[data-im=geneCatalog]").select_option("manual")
        mapping.locator("[data-im=catalog]").select_option("none")
        mapping.locator("[data-im=advanced]").evaluate("el => el.open = true")
        mapping.locator("[data-im=visit]").select_option("timepoint")
        mapping.locator("[data-im=baseline]").select_option("Pre")
        mapping.locator("[data-im=followup]").select_option("EarlyPost")
        mapping.locator("[data-im=population]").select_option("cell_type")
        mapping.locator("[data-im=build]").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(source), timeout=120_000)
        page.locator("[data-layer=pathway]").click()
        page.locator("#openGsea").click()
        dialog = page.get_by_role("dialog", name="Gene set enrichment")
        dialog.locator("[data-gs=contrastField]").select_option("obs:cell_type")
        dialog.locator("[data-gs=atVisit]").select_option("LatePost")
        expect(dialog.locator("[data-gs=referenceLevel]")).to_be_enabled()
        assert set(dialog.locator("[data-gs=referenceLevel] option").all_text_contents()) == set(
            dataset.obs.loc[dataset.obs.timepoint.eq("LatePost"), "cell_type"].dropna()
        )
        # Choose CTL as comparison before changing the reference to B.
        dialog.locator("[data-gs=comparisonLevel]").select_option("CTL")
        dialog.locator("[data-gs=referenceLevel]").select_option("B")
        expect(dialog.locator("[data-gs=design]")).to_have_value("paired")
        expect(dialog.locator("[data-gs=analysisScope]")).to_have_value("overall")
        expect(dialog.locator("[data-gs=analysisScope]")).to_be_disabled()
        dialog.locator("[data-gs=collection]").select_option("Hs:h.all")
        dialog.locator("[data-gs=settings]").evaluate("el => el.open = true")
        dialog.locator("[data-gs=permutations]").fill("64")
        dialog.locator("[data-gs=run]").click()
        expect(dialog.locator("[data-gs=result]")).to_be_visible(timeout=150_000)
        with page.expect_download() as event:
            dialog.locator("[data-gs=export]").click()
        download = event.value
        with download.path().open() as stream:
            results = list(csv.DictReader(stream, delimiter="\t"))
        download.delete()
        assert results
        for row in results:
            assert row["contrast_field"] == "cell_type"
            assert row["reference_level"] == "B"
            assert row["comparison_level"] == "CTL"
            assert row["at_visit"] == "LatePost"
            assert row["participant_design"] == "paired"
            assert row["reference_visit"] == row["comparison_visit"] == ""
            assert int(row["paired_participants"]) == len(complete)
            assert int(row["reference_cells"]) == complete["B"].sum()
            assert int(row["comparison_cells"]) == complete["CTL"].sum()
