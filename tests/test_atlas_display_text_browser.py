"""Check the wording of counts, the precision of hover values and the wrapping of gene-set names."""

from __future__ import annotations

import re

import anndata as ad
import pandas as pd
import pytest
import test_interactive_atlas as atlas
from test_interactive_browser import open_csv, open_plot, select, select_population
from test_stored_pathway_plots import COLUMNS, RECORDED

from sctrial.interactive._document import build_workspace

chromium_browser = atlas.browser
public_h5ad = atlas.public_h5ad


@pytest.fixture
def worksheet(chromium_browser, tmp_path):
    document = tmp_path / "workspace.html"
    document.write_bytes(build_workspace())
    with chromium_browser.new_context(offline=True) as context:
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(document.as_uri())
        yield page
        assert not errors, errors


def significant_digits(text):
    """Count the significant digits of a decimal number written without an exponent."""
    digits = re.sub(r"[^0-9]", "", text.split("e")[0])
    return len(digits.lstrip("0")) or 1


def test_count_nouns_and_hover_values_of_the_wording_module(chromium_browser):
    with atlas.serve() as (server, _), chromium_browser.new_context() as ctx:
        page = ctx.new_page()
        page.goto(server.origin)
        nouns, values = page.evaluate(
            """async () => {
                const { nounFor, hoverNumber } = await import('./display-text.js');
                return [
                    [0, 1, 2, 1000].map(n => n + ' ' + nounFor(n, 'participant')).concat(
                        [1, 3].map(n => n + ' ' + nounFor(n, 'pathway entry', 'pathway entries')),
                        [1, 2].map(n => n + ' ' + nounFor(n, 'analysis', 'analyses'))),
                    [0.43672803172534813, 0.1 + 0.2, 12, -2.5, 0, 123456789.123, 1.23456789123e-9]
                        .map(hoverNumber),
                ];
            }"""
        )
    assert nouns == [
        "0 participants",
        "1 participant",
        "2 participants",
        "1000 participants",
        "1 pathway entry",
        "3 pathway entries",
        "1 analysis",
        "2 analyses",
    ]
    assert values == ["0.43672803", "0.3", "12", "-2.5", "0", "123456790", "1.2345679e-9"]


def test_one_stored_pathway_is_stated_in_the_singular_and_its_name_wraps_at_underscores(
    chromium_browser, public_h5ad, tmp_path
):
    from playwright.sync_api import expect

    source, _ = public_h5ad
    study = ad.read_h5ad(source)
    term = "HALLMARK_INTERFERON_GAMMA_RESPONSE"
    frame = pd.DataFrame(RECORDED, columns=COLUMNS)
    one = frame[(frame.arm == "Both arms") & (frame.Term == term)]
    assert len(one) == 1
    study.uns["enrichment"] = {
        "scope": {"cell_type": "CD8 T cell", "baseline": "Pre", "followup": "Post"},
        "res2d": one,
    }
    path = tmp_path / "one_recorded_pathway.h5ad"
    study.write_h5ad(path)
    with (
        atlas.serve() as (server, _),
        chromium_browser.new_context(reduced_motion="reduce") as ctx,
    ):
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        review = page.get_by_role("dialog", name="Review your study")
        expect(review.get_by_role("button", name=re.compile("stored GSEA results"))).to_have_text(
            re.compile(r"stored GSEA results \(1 pathway result\)$"), timeout=60_000
        )
        page.locator("[data-im=geneCatalog]").select_option("manual")
        page.locator("[data-im=catalog]").select_option("reactome")
        page.locator("[data-im=build]").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=60_000)
        page.locator("[data-layer=pathway]").click()
        selector = page.locator("#resultSet")
        selector.select_option(selector.locator("option").nth(1).get_attribute("value"))
        expect(page.locator("#resultHeaderTerms")).to_have_text("1")
        expect(page.locator("#resultHeaderTermsLabel")).to_have_text("reported pathway")
        expect(page.locator("#resultRange")).to_contain_text("1–1 of 1 pathway · ")
        chart = page.locator("#resultBars")
        summary = chart.locator(".ep-run-summary")
        expect(summary).to_contain_text("1 named pathway reported")
        expect(summary).to_contain_text("1 of 1 reported pathway at FDR ≤ 0.05")
        # The name can break after each underscore in the bar plot and in the heat map.
        bar = chart.locator("[data-ep-plot=bars] .ep-term")
        expect(bar).to_have_count(1)
        assert bar.locator("wbr").count() == term.count("_")
        chart.get_by_role("button", name="Heatmap", exact=True).click()
        name = chart.locator("table.ep-heat tbody th.ep-term")
        expect(name).to_have_count(1)
        # Read aloud or copied, the name is the identifier; only its break points are added.
        assert name.evaluate("el => el.textContent") == term
        assert name.locator("wbr").count() == term.count("_")
        lines = name.evaluate(
            """el => {
                const table = el.closest('table');
                table.style.tableLayout = 'fixed';
                table.style.width = table.style.minWidth = '220px';
                return [...el.childNodes].filter(node => node.nodeType === Node.TEXT_NODE).map(node => {
                    const range = document.createRange();
                    range.selectNodeContents(node);
                    return [node.data, [...range.getClientRects()].map(rect => Math.round(rect.top))];
                });
            }"""
        )
        assert [text for text, _ in lines] == ["HALLMARK_", "INTERFERON_", "GAMMA_", "RESPONSE"]
        # The narrow cell holds several lines, and no word continues on the next one.
        assert len({tops[0] for _, tops in lines}) > 1, lines
        assert all(len(set(tops)) == 1 for _, tops in lines), lines
        assert not errors


def test_worksheet_states_one_participant_and_rounds_hover_values(worksheet, tmp_path):
    from playwright.sync_api import expect

    page = worksheet

    study = tmp_path / "Rounded.csv"
    study.write_text(
        "participant,arm,visit,population,cells,gene:ACTB,pathway:My pathway,module:Score\n"
        "P1,A,Baseline,T,12,0.43672803172534813,1,0\nP1,A,Post,T,80,2.125,3,2\n"
        "P2,A,Baseline,T,101,10,1,1\nP2,A,Post,T,30,4,5,5\n"
        "P3,B,Baseline,T,12,2,1,1\nP3,B,Post,T,50,1,2,2\n"
        "P4,B,Baseline,T,14,3,1,1\nP4,B,Post,T,11,0.5,3,2\n",
        encoding="utf-8",
    )
    open_csv(page, study)
    expect(page.locator("#studyCount")).to_have_text("4 participants")
    page.get_by_role("button", name="Expression", exact=True).click()
    select(page, "Gene", "ACTB")
    select_population(page, "T")
    # The axis shows three significant digits; its hover text shows eight, not the stored binary value.
    lowest = page.locator(".at-signal-tick.start")
    expect(lowest).to_have_text("0.437")
    expect(lowest).to_have_attribute("title", "0.43672803 Recorded expression")
    open_plot(page)
    page.locator("#atlasPlotType").select_option("measurements")
    matrix = page.get_by_role("region", name="Participant measurements")
    titles = matrix.locator('tr[data-participant="P1"] td.mx-number').evaluate_all(
        "cells => cells.map(cell => cell.title)"
    )
    # Baseline, follow-up and their difference: the stored values at eight significant digits.
    assert titles == ["0.43672803", "2.125", "1.688272"]
    assert all(significant_digits(title) <= 8 for title in titles)
    alone = tmp_path / "One.csv"
    alone.write_text(
        "participant,arm,visit,population,cells,gene:ACTB,pathway:My pathway,module:Score\n"
        "P1,A,Baseline,T,12,1,1,0\nP1,A,Post,T,80,2,3,2\n",
        encoding="utf-8",
    )
    open_csv(page, alone)
    expect(page.locator("#studyCount")).to_have_text("1 participant")


def test_a_library_of_one_gene_set_with_one_gene_is_stated_in_the_singular(
    chromium_browser, public_h5ad
):
    from playwright.sync_api import expect

    path, _ = public_h5ad
    with (
        atlas.serve() as (server, _),
        chromium_browser.new_context(reduced_motion="reduce") as ctx,
    ):
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        page.locator("[data-im=geneCatalog]").select_option("manual")
        page.locator("[data-im=catalog]").select_option("gmt")
        page.locator("[data-im=gmt]").fill("GRANZYME_B_ALONE\tone measured gene\tGZMB")
        page.locator("[data-im=build]").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=120_000)
        page.locator("[data-layer=pathway]").click()
        browse = page.locator("#browseFeatures")
        expect(browse).to_have_text("Browse 1 gene set")
        browse.click()
        library = page.get_by_role("dialog", name="Gene-set library")
        expect(library.locator(".library-members")).to_have_text(["1 gene"])
        library.locator(".library-result").click()
        evidence = page.locator("#evidence")
        expect(evidence.locator(".ev-row-count")).to_have_text("1 measured member", timeout=60_000)
        expect(evidence.locator(".ev-member-list")).to_have_attribute(
            "aria-label", "Expression of the 1 measured pathway member"
        )
        expect(evidence.locator("details.ev-method")).to_contain_text("across 1 of 1 member gene.")
        expect(page.locator(".pw-count")).to_have_text("1 measured gene")
        expect(page.locator(".pw-matrix-scope")).to_contain_text("1 measured gene")
        # Visit means are shown at four significant digits and stated at eight on hover.
        hover = page.locator(".pw-pre-value, .pw-post-value").evaluate_all(
            "values => values.map(value => [value.textContent, value.title])"
        )
        hover += page.locator('td[title^="GZMB · "]').evaluate_all(
            "cells => cells.map(cell => [cell.textContent, cell.title])"
        )
        assert len(hover) == 4, hover
        for shown, title in hover:
            stated = re.search(r" ([0-9.]+) expression as stored$", title)[1]
            assert significant_digits(stated) <= 8, title
            assert float(shown) == pytest.approx(float(stated), rel=1e-3)
        assert not errors
