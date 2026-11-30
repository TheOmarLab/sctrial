"""Exercise population-specific GSEA contrasts and archived running ES on the complete AML study."""

import hashlib
import json
import os
import re
from pathlib import Path

import anndata as ad
import h5py
import pandas as pd
import pytest
import test_interactive_atlas as atlas
from test_atlas_h5ad_export_browser import menu_results, open_study, run_gsea, save_study

chromium_browser = atlas.browser


def test_compare_cell_types_with_recorded_contrast(chromium_browser, tmp_path):
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_AML_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_AML_H5AD to the complete processed GSE116256 H5AD.")
    pathway = "HALLMARK_INTERFERON_GAMMA_RESPONSE"

    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(server.origin)
        open_study(page, Path(filename))
        chart = page.locator("#resultBars")
        picker = chart.locator('[data-ep-control="population"]')

        def choose_population(label):
            page.locator("#choosePop").click()
            page.locator("#popList button").filter(has=page.get_by_text(label, exact=True)).click()

        def choose_result(run_id, term_id):
            selector = page.locator("#firstPathway:visible, #resultTerm:visible").first
            selector.select_option(json.dumps(["gsea", run_id, term_id], separators=(",", ":")))
            expect(page.locator("#resultSet")).to_have_value(run_id)

        def curve_digest(tsv):
            chart.get_by_role("button", name="Running ES", exact=True).click()
            expect(chart.locator(".ep-curve h3")).to_have_attribute("title", pathway)
            expect(page.get_by_role("group", name="Browse study contrasts")).to_have_count(0)
            expect(page.locator(".contrast-nav")).to_be_hidden()
            line = chart.locator("path[data-ep-points]")
            expect(line).to_have_attribute("data-ep-points", tsv["ranked_genes"])
            rug = chart.locator("path[data-ep-hits]")
            expect(rug).to_have_attribute("data-ep-hits", tsv["matched_genes"])
            expect(chart.get_by_role("slider", name="Inspect gene rank")).to_have_value(
                tsv["peak_rank"]
            )
            data = line.get_attribute("d") + rug.get_attribute("d")
            return hashlib.sha256(data.encode()).hexdigest()

        choose_population("CTL")
        ctl_table = run_gsea(page, "Hs:h.all")
        term_id = next(key for key, row in ctl_table.items() if row["pathway"] == pathway)
        (ctl_id,) = menu_results(page)
        choose_result(ctl_id, term_id)
        ctl_curve = curve_digest(ctl_table[term_id])

        # A B-cell result for the reverse visit order must not fill a forward contrast.
        page.locator("#editStudyFields").click()
        settings = page.get_by_role("dialog", name="Study settings")
        settings.locator("[data-im=baseline]").select_option(label="Post")
        settings.locator("[data-im=followup]").select_option(label="Pre")
        settings.locator("[data-im=build]").click()
        expect(settings).to_be_hidden(timeout=120_000)
        page.locator("[data-layer=pathway]").click()
        choose_population("B")
        reverse = run_gsea(page, "Hs:h.all")
        assert reverse[term_id]["reference_visit"] == "Post"
        choose_result(ctl_id, term_id)
        picker.select_option("B")
        expect(chart.locator(".ep-empty")).to_contain_text("No matching result for B")
        chart.get_by_role("button", name="Run GSEA for B", exact=True).click()
        dialog = page.get_by_role("dialog", name="Gene set enrichment")
        expect(dialog.locator("[data-gs=scope]")).to_contain_text("Pre → Post")
        expect(dialog.locator("[data-gs=permutations]")).to_have_value("64")
        dialog.locator("[data-gs=run]").click()
        expect(dialog.locator("[data-gs=result]")).to_be_visible(timeout=150_000)
        dialog.get_by_role("button", name="Close GSEA").click()
        picker.select_option("B")
        expect(page.locator("#resultHeaderScope")).to_have_text("B")
        expect(page.locator("#resultHeaderVisits")).to_have_text("Pre → Post")
        forward_b_id = page.locator("#resultSet").input_value()
        assert forward_b_id != ctl_id
        saved = save_study(page, tmp_path / "archive")
        reopened = ad.read_h5ad(saved, backed="r")
        try:
            record = reopened.uns["sctrial_atlas_gsea"]["runs"][forward_b_id]
            assert record["populationLabel"] == "B"
            assert list(record["visits"]) == ["Pre", "Post"]
            row = record["results"].loc[term_id]
            b_reference = {
                "ranked_genes": str(len(record["ranking"])),
                "peak_rank": str(int(row.peak_rank)),
                "matched_genes": str(int(row.matched_size)),
            }
        finally:
            reopened.file.close()
        b_curve = curve_digest(b_reference)
        assert b_curve != ctl_curve

        # Original archives describe a paired visit run through its mapping and visits.
        # Preserve the actual stats and ranks and exercise both metadata formats in one file.
        with h5py.File(saved, "r+") as archive:
            legacy = archive["uns/sctrial_atlas_gsea/runs"][ctl_id]
            del legacy["contrastSpec"]
            del legacy["contrast/contrastSpec"]
        page.reload()
        open_study(page, saved)
        choose_result(ctl_id, term_id)
        assert curve_digest(ctl_table[term_id]) == ctl_curve
        picker.select_option("B")
        expect(page.locator("#resultSet")).to_have_value(forward_b_id)
        assert curve_digest(b_reference) == b_curve
        picker.select_option("CTL")
        expect(page.locator("#resultSet")).to_have_value(ctl_id)
        assert curve_digest(ctl_table[term_id]) == ctl_curve

        grouped = page.locator("#resultContrast")
        expect(grouped.locator("option")).to_have_count(3)
        forward_filter = (
            grouped.locator("option").filter(has_text="Post vs Pre").get_attribute("value")
        )
        grouped.select_option(forward_filter)
        expect(page.locator("#resultTerm optgroup")).to_have_count(2)
        assert set(
            page.locator("#resultSet optgroup option").evaluate_all(
                "items => items.map(o => o.value)"
            )
        ) == {
            forward_b_id,
            ctl_id,
        }
        expect(page.locator("#sessionSaveStatus")).to_have_attribute(
            "data-session-state", "saved", timeout=60_000
        )
        page.reload()
        expect(grouped).to_have_value(forward_filter, timeout=120_000)
        expect(page.locator("#resultTerm optgroup")).to_have_count(2)
        reverse_filter = (
            grouped.locator("option").filter(has_text="Pre vs Post").get_attribute("value")
        )
        grouped.select_option(reverse_filter)
        expect(page.locator("#resultTerm optgroup")).to_have_count(1)
        picker.select_option("CTL")
        expect(chart.locator(".ep-empty")).to_contain_text("No matching result for CTL")
        expect(chart.locator("path[data-ep-points]")).to_have_count(0)

        # Preserve the complete reported contrasts in a summary-only file without a ranking or trace.
        report = ad.AnnData()
        rows = pd.DataFrame([*ctl_table.values(), *reverse.values()])
        cols = ["pathway", "ES", "NES", "FDR", "reference_visit", "comparison_visit", "population"]
        report.uns["gsea"] = {"res2d": rows[cols].astype({"ES": float, "NES": float, "FDR": float})}
        path = tmp_path / "aml_gsea_summary.h5ad"
        report.write_h5ad(path)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        page.get_by_role(
            "button", name=f"Preview stored GSEA results ({len(rows)} pathway results)"
        ).click()
        viewer = page.get_by_role("dialog", name="Stored GSEA results")
        recorded = viewer.get_by_role("combobox", name="Saved contrast")
        expect(recorded.locator("option")).to_have_count(3)
        terms = viewer.get_by_role("combobox", name="Pathway", exact=True)
        for label, table in (("Pre vs Post", reverse), ("Post vs Pre", ctl_table)):
            recorded.select_option(
                recorded.locator("option").filter(has_text=label).get_attribute("value")
            )
            expect(terms.locator("option")).to_have_count(len(table))
            terms.select_option(label=pathway)
            selected = viewer.locator("button[data-ep-nes][aria-pressed=true]")
            expect(selected).to_have_attribute("data-ep-nes", table[term_id]["NES"])
        viewer.get_by_role("button", name="Running ES", exact=True).click()
        expect(viewer.locator(".ep-empty")).to_contain_text("no ranked genes")
        expect(viewer.locator("path[data-ep-points]")).to_have_count(0)
        assert not errors


def check_scope_navigation(page, runs):
    """Both selectors must address the same result row in the complete AML batch."""
    from playwright.sync_api import expect

    populations = {
        record["populationLabel"]: (entry, record)
        for entry, record in runs.items()
        if record["analysisScope"] == "cellType"
    }
    overall_id, overall = next((i, r) for i, r in runs.items() if r["analysisScope"] == "overall")
    b_id, b_cell = populations["B"]
    ctl_id, ctl = populations["CTL"]
    shared = overall["results"].index.intersection(ctl["results"].index)
    pathway = shared.intersection(b_cell["results"].index)[0]
    absent = shared.difference(b_cell["results"].index)[0]

    chart = page.locator("#resultBars")
    picker = chart.get_by_role("combobox", name="Cell type", exact=True)

    def choose_result(record_id, term):
        option = json.dumps(["gsea", record_id, term], separators=(",", ":"))
        page.locator("#firstPathway:visible, #resultTerm:visible").first.select_option(option)

    def inspect_type(cell):
        page.locator("#choosePop").click()
        page.locator("#popList button").filter(has=page.get_by_text(cell, exact=True)).click()

    def verify(record_id, record, term):
        expect(page.locator("#resultSet")).to_have_value(record_id)
        expect(page.locator("#resultTerm")).to_have_value(
            json.dumps(["gsea", record_id, term], separators=(",", ":"))
        )
        expect(page.locator("#popName")).to_have_text(record["populationLabel"])
        row = record["results"].loc[term]
        mark = chart.locator("[data-ep-plot=bars]").get_by_role(
            "button", name=row["label"] + ", NES"
        )
        expect(mark).to_have_attribute("aria-pressed", "true")
        assert float(mark.get_attribute("data-ep-nes")) == row["NES"]

    choose_result(overall_id, pathway)
    verify(overall_id, overall, pathway)
    chart.get_by_role("button", name="By cell type", exact=True).click()
    picker.select_option("B")
    verify(b_id, b_cell, pathway)
    inspect_type("CTL")
    verify(ctl_id, ctl, pathway)
    chart.get_by_role("button", name="Overall", exact=True).click()
    verify(overall_id, overall, pathway)
    inspect_type("B")
    verify(b_id, b_cell, pathway)

    chart.get_by_role("button", name="Compare cell types", exact=True).click()
    heatmap = chart.locator("table.ep-heat")
    expect(heatmap.first).to_be_visible()
    assert len(populations) > 4
    expect(heatmap.locator(".ep-heat-heading")).to_have_count(len(populations))
    assert set(heatmap.locator(".ep-heat-heading").all_text_contents()) == set(populations)
    for subtitle in heatmap.locator("thead .ep-panel-context").all():
        expect(subtitle).to_contain_text("Post − Pre")

    group = chart.locator("[data-ep-control=group]")
    group.select_option("record")
    group.select_option("population")
    assert set(heatmap.locator(".ep-heat-heading").all_text_contents()) == set(populations)
    chart.locator("[data-ep-control=choose]").click()
    include_overall = chart.get_by_role("checkbox", name=re.compile(r"Overall \(all cells\)"))
    expect(include_overall).not_to_be_checked()
    include_overall.check()
    expect(heatmap.locator(".ep-heat-heading")).to_have_count(len(populations) + 1)
    chart.get_by_role("button", name="Clear selection").click()
    expect(chart.locator(".ep-heat")).to_have_count(0)
    chart.get_by_role("button", name="Select all cell types").click()
    expect(heatmap.locator(".ep-heat-heading")).to_have_count(len(populations))
    chart.locator("[data-ep-control=choose]").click()

    desktop = page.viewport_size
    page.set_viewport_size({"width": 390, "height": 844})
    expect(heatmap.locator(".ep-heat-heading")).to_have_count(len(populations))
    assert chart.locator(".ep-heat-scroll").evaluate_all(
        "rows => rows.every(e => e.scrollWidth <= e.clientWidth + 1)"
    )
    page.set_viewport_size(desktop)
    for mode in ("NES bars", "Dot plot", "Running ES"):
        chart.get_by_role("button", name=mode, exact=True).click()
        chart.get_by_role("button", name="Side by side", exact=True).click()
        group.select_option("population")
        panels = chart.locator(".ep-side-panel")
        expect(panels).to_have_count(len(populations))
        assert set(panels.locator(".ep-panel-name").all_text_contents()) == set(populations)
        expect(chart.locator("[data-ep-control=next-panels]")).to_have_count(0)
        for panel in panels.all():
            label = panel.locator(".ep-panel-name").inner_text()
            expect(panel.locator(".ep-panel-context")).to_have_text("Post − Pre")
            expect(panel).to_have_attribute(
                "aria-label", re.compile(re.escape(label) + ", Post − Pre")
            )
        if mode == "NES bars":
            def select_last_panel():
                last = panels.last
                record_id = last.get_attribute("data-ep-panel")
                mark = last.locator("[data-ep-term]:enabled").last
                term_id = mark.get_attribute("data-ep-term")
                mark.click()
                expect(page.locator("#resultSet")).to_have_value(record_id)
                expect(page.locator("#popName")).to_have_text(runs[record_id]["populationLabel"])
                expect(page.locator("#resultTerm")).to_have_value(
                    json.dumps(["gsea", record_id, term_id], separators=(",", ":"))
                )

            select_last_panel()
            choose_result(b_id, pathway)
            screenshot = os.environ.get("SCTRIAL_TEST_GSEA_GRID_SCREENSHOT")
            if screenshot:
                query = page.locator("#resultSearch")
                query.fill(b_cell["results"].loc[pathway, "label"])
                expect(panels.first.locator("[data-ep-term]")).to_have_count(1)
                # Export the whole vertically scrollable grid in one image.
                chart.locator(".ep-side-panels").screenshot(
                    path=screenshot,
                    style=(
                        "body.show-result-plot .console { height: auto !important; }"
                        "body.show-result-plot #resultProjection { overflow: visible !important; }"
                    ),
                )
                query.fill("")
            page.set_viewport_size({"width": 390, "height": 844})
            expect(panels).to_have_count(len(populations))
            assert panels.evaluate_all("""items => items.every((p,i) => {
              const r = p.getBoundingClientRect();
              return r.left >= 0 && r.right <= innerWidth + 1 &&
                (!i || items[i-1].getBoundingClientRect().bottom <= r.top + 1);
            })""")
            select_last_panel()
            choose_result(b_id, pathway)
            page.set_viewport_size(desktop)
        if mode == "Running ES":
            expect(chart.locator(".ep-common-pathway")).to_have_attribute(
                "title", b_cell["results"].loc[pathway, "label"]
            )
            expect(chart.locator(".ep-side-panel .ep-curve h3")).to_have_count(0)
        chart.get_by_role("button", name="Single plot", exact=True).click()

    chart.get_by_role("button", name="NES bars", exact=True).click()
    choose_result(overall_id, absent)
    verify(overall_id, overall, absent)
    inspect_type("B")
    expect(chart.locator(".ep-scope-pending")).to_contain_text("No matching result for B")
    expect(page.locator("#popName")).to_have_text("B")
    expect(page.locator("#resultTerm")).to_have_value("")
    expect(page.locator("#resultSet")).to_have_value("")
    expect(page.locator("#resultNumbers")).to_have_text("")
    expect(page.locator("#resultStats")).to_be_hidden()
    expect(chart.get_by_role("button", name="Run GSEA for B", exact=True)).to_be_visible()
    inspect_type("CTL")
    verify(ctl_id, ctl, absent)
