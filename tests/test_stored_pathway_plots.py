"""Read saved GSEApy outputs in an uploaded H5AD and compare their actual NES."""

from __future__ import annotations

import re

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import test_interactive_atlas as atlas

atlas_browser = atlas.browser
public_h5ad = atlas.public_h5ad

# GSE169246 tumor CD8 T cells. GSEApy 1.1.11 prerank used the full
# participant-mean Post minus Pre rankings (19,639 genes across both arms,
# 18,637 under atezolizumab plus paclitaxel). Each two-set family below was
# evaluated separately using MSigDB 2026.2 Hs Hallmark, 1,000 gene-set
# permutations, weight 1, seed 1729 and size limits of 15 and 500.
COLUMNS = ["arm", "Term", "NES", "ES", "FDR q-val", "NOM p-val"]
RECORDED = [
    (
        "Both arms",
        "HALLMARK_INTERFERON_ALPHA_RESPONSE",
        -1.9440743475809699,
        -0.6997646090094407,
        0.0,
        0.0,
    ),
    (
        "Both arms",
        "HALLMARK_INTERFERON_GAMMA_RESPONSE",
        -1.3642732944974747,
        -0.45751100521872,
        0.0072992700729927005,
        0.0,
    ),
    (
        "Atezolizumab + paclitaxel",
        "HALLMARK_INFLAMMATORY_RESPONSE",
        1.2369778929157522,
        0.4920050095030444,
        0.10444743935309973,
        0.09196891191709844,
    ),
    (
        "Atezolizumab + paclitaxel",
        "HALLMARK_INTERFERON_ALPHA_RESPONSE",
        -1.0562471673916458,
        -0.4071106712501487,
        0.29844961240310075,
        0.3229166666666667,
    ),
]


@pytest.mark.parametrize(
    "viewport", [{"width": 1440, "height": 900}, {"width": 390, "height": 844}]
)
def test_saved_enrichment_tables_and_cross_arm_plots(
    atlas_browser, public_h5ad, tmp_path, viewport
):
    from playwright.sync_api import expect

    source, _ = public_h5ad
    study = ad.read_h5ad(source)
    frame = pd.DataFrame(RECORDED, columns=COLUMNS)
    study.uns["enrichment"] = {
        "scope": {"cell_type": "CD8 T cell", "baseline": "Pre", "followup": "Post"},
        "res2d": frame,
    }
    both = frame[frame.arm == "Both arms"]
    # A stripped column-dictionary export has no contrast and a generic
    # adjusted-P heading. The atlas must preserve both limitations.
    study.uns["separate_prerank"] = {
        "Term": both.Term.to_numpy(dtype=str),
        "NES": both.NES.to_numpy(),
        "padj": both["FDR q-val"].to_numpy(),
    }
    path = tmp_path / "recorded_enrichment.h5ad"
    study.write_h5ad(path)
    with (
        atlas.serve() as (server, _),
        atlas_browser.new_context(reduced_motion="reduce", viewport=viewport) as ctx,
    ):
        page = ctx.new_page()
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        page.locator("[data-im=geneCatalog]").select_option("manual")
        page.locator("[data-im=catalog]").select_option("reactome")
        page.locator("[data-im=build]").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=60_000)
        enrichment = page.get_by_role("button", name="Run GSEA", exact=True)
        expect(enrichment).to_be_hidden()
        browse = page.get_by_role("combobox", name="Browse by", exact=True)
        navigation = page.get_by_role("group", name="Browse study contrasts", exact=True)
        expect(browse).to_be_visible()
        page.locator("[data-layer=pathway]").click()
        expect(enrichment).to_be_visible()
        selector = page.locator("#resultSet")
        active = selector.locator("option").filter(has_text="Both arms").get_attribute("value")
        selector.select_option(active)
        chart = page.locator("#resultBars")
        bars = chart.locator("[data-ep-plot=bars]")
        expect(bars.locator("[data-ep-term]")).to_have_count(2)
        inspector = page.get_by_role("region", name="Pathway results")
        result_table = inspector.get_by_role("combobox", name="Result table", exact=True)
        pathway = inspector.get_by_role("combobox", name="Pathway", exact=True)
        selected_pathway = pathway.input_value()
        assert selected_pathway
        expect(result_table).to_have_value(active)
        expect(result_table).to_be_visible()
        expect(pathway).to_be_visible()
        expect(page.locator(".contrast-nav")).to_be_hidden()
        expect(page.locator("#contrastAxis option")).to_have_count(0)
        expect(navigation).to_have_count(0)
        expect(browse).to_have_count(0)
        for row in both.itertuples(index=False):
            bar = bars.get_by_role("button", name=re.compile(re.escape(row.Term) + ", NES"))
            assert float(bar.get_attribute("data-ep-nes")) == pytest.approx(row.NES, abs=1e-12)
            assert ", FDR " in bar.get_attribute("aria-label")
        expect(chart.locator(".ep-bar-key")).to_contain_text("FDR ≤ 0.05")
        expect(chart.locator(".ep-abbreviations")).to_contain_text("FDR, false discovery rate")
        expect(bars.locator(".ep-score-bar.ep-weak")).to_have_count(0)
        # Both pathways of the combination-arm table have FDR above 0.05.
        treated = selector.locator("option").filter(has_text="Atezolizumab + paclitaxel")
        selector.select_option(treated.get_attribute("value"))
        expect(bars.locator("[data-ep-term]")).to_have_count(2)
        expect(bars.locator(".ep-score-bar.ep-weak")).to_have_count(2)
        expect(chart.locator(".ep-bar-key")).to_contain_text("FDR > 0.05")
        selector.select_option(active)
        expect(bars.locator(".ep-score-bar.ep-weak")).to_have_count(0)
        chart.get_by_role("button", name="Dot plot").click()
        expect(chart.locator(".ep-dot-key")).to_contain_text("FDR")
        expect(chart.locator(".ep-score-dot")).to_have_count(2)
        expect(browse).to_have_count(0)
        expect(pathway).to_have_value(selected_pathway)
        chart.get_by_role("button", name="Heatmap").click()
        chart.locator('[data-ep-control="group"]').select_option("arm")
        table = chart.get_by_role("table")
        alpha = table.locator("tr").filter(
            has=page.get_by_role("rowheader", name="HALLMARK_INTERFERON_ALPHA_RESPONSE")
        )
        cols = table.locator(".ep-heat-heading").all_text_contents()
        for context in table.locator("thead .ep-panel-context").all():
            expect(context).to_contain_text("Pre → Post")
        expect(alpha.locator("button")).to_have_count(2)
        expect(browse).to_have_count(0)
        expect(result_table).to_have_value(active)
        expect(pathway).to_have_value(selected_pathway)
        alpha_expected = (
            frame[frame.Term == "HALLMARK_INTERFERON_ALPHA_RESPONSE"].set_index("arm").NES
        )
        np.testing.assert_allclose(
            [float(b.get_attribute("data-ep-nes")) for b in alpha.locator("button").all()],
            [alpha_expected[arm] for arm in cols],
            rtol=1e-12,
        )
        gamma = table.locator("tr").filter(
            has=page.get_by_role("rowheader", name="HALLMARK_INTERFERON_GAMMA_RESPONSE")
        )
        # The combination-arm family never tested gamma.
        expect(gamma.locator("td.ep-missing")).to_have_count(1)
        expect(gamma.locator("td.ep-missing")).to_have_attribute("data-ep-nes", "")
        source_choice = selector.locator("option").filter(has_text="separate_prerank")
        selector.select_option(source_choice.get_attribute("value"))
        chart.get_by_role("button", name="Dot plot").click()
        expect(chart.locator(".ep-dot-key")).to_contain_text("Adjusted P")
        expect(chart.locator(".ep-dot-key")).not_to_contain_text("FDR")
        expect(page.locator("#resultRecordScope")).to_contain_text("unspecified")
        page.get_by_role("button", name="Populations", exact=True).click()
        expect(enrichment).to_be_hidden()
        expect(chart).to_be_hidden()
        expect(navigation).to_be_visible()
        expect(browse).to_be_visible()
        browse.select_option("visit")
        track = navigation.get_by_role("slider")
        track.press("End")
        expect(track).to_have_attribute("aria-valuetext", "Follow-up")
        expect(page.locator("#map")).to_be_visible()


def test_open_recorded_results_without_cell_mapping(atlas_browser, tmp_path):
    from playwright.sync_api import expect

    # A summary-only export of the recorded GSE169246 enrichment table.
    report = ad.AnnData()
    report.uns["gsea"] = {"res2d": pd.DataFrame(RECORDED, columns=COLUMNS)}
    path = tmp_path / "GSE169246_enrichment.h5ad"
    report.write_h5ad(path)
    with atlas.serve() as (server, _), atlas_browser.new_context(reduced_motion="reduce") as ctx:
        page = ctx.new_page()
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        opener = page.get_by_role("button", name="Open stored GSEA results (4 pathway results)")
        opener.click()
        viewer = page.get_by_role("dialog", name="Stored GSEA results")
        select = viewer.get_by_role("combobox", name="Pathway", exact=True)
        expect(select.locator("option")).to_have_count(4)
        for arm, name, nes, *_ in RECORDED:
            option = (
                select.locator("optgroup")
                .filter(has=page.get_by_role("option", name=name, exact=True))
                .all()
            )
            group = next(g for g in option if arm in g.get_attribute("label"))
            select.select_option(
                group.get_by_role("option", name=name, exact=True).get_attribute("value")
            )
            button = viewer.get_by_role("button", name=re.compile(re.escape(name) + ", NES"))
            expect(button).to_have_attribute("aria-pressed", "true")
            expect(button).to_have_attribute("data-ep-nes", str(nes))
        viewer.get_by_role("button", name="Heatmap").click()
        expect(viewer.get_by_role("table")).to_be_visible()
        columns = viewer.locator("[data-ep-control=choose]")
        columns.click()
        for item in (
            viewer.get_by_role("group", name="Heatmap columns").get_by_role("checkbox").all()
        ):
            item.check()
        labels = viewer.locator("thead .ep-heat-heading").all_text_contents()
        assert len(set(labels)) == 2
        for context in viewer.locator("thead .ep-panel-context").all():
            expect(context).to_contain_text("Contrast unreported")
        before = select.input_value()
        expect(page.locator("#sessionSaveStatus")).to_have_attribute("data-session-state", "saved")
        page.reload()
        expect(viewer).to_be_visible(timeout=30_000)
        expect(select).to_have_value(before)
        expect(viewer.get_by_role("table")).to_be_visible()
        assert viewer.locator("thead .ep-heat-heading").all_text_contents() == labels
        viewer.get_by_role("button", name="Close stored results").click()
        expect(page.get_by_role("button", name="Open saved GSEA results")).to_be_focused()
        expect(page.get_by_role("dialog")).to_have_count(0)
        expect(page.locator("#atlasControls")).to_be_hidden()
        page.get_by_role("button", name="Study overview").click()
        expect(page.get_by_role("button", name="Clear saved session")).to_be_enabled()
        page.get_by_role("button", name="Close study overview").click()
        page.get_by_role("button", name="Open saved GSEA results").click()
        expect(viewer).to_be_visible()
        expect(select).to_have_value(before)
        expect(viewer.get_by_role("table")).to_be_visible()
