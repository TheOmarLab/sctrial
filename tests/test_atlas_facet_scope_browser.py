"""Browser regressions for counts and measured values in the selected visit and map panel."""

from __future__ import annotations

import json
import os
import re
from importlib.resources import files
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import test_interactive_atlas as atlas

chromium_browser = atlas.browser


def open_map_views(page, mode):
    page.get_by_role("button", name="Map views").click()
    dialog = page.get_by_role("dialog", name="Map views")
    dialog.get_by_label("Split maps by").select_option(mode)
    return dialog


def check_header(page, cells, participants, visit):
    from playwright.sync_api import expect

    expect(page.locator("#cohortCells")).to_have_text(f"{cells:,}")
    expect(page.locator("#cohortPeople")).to_have_text(f"{participants:,}")
    expect(page.locator("#cohortVisits")).to_have_text(visit)


def check_value(container, key, value):
    from playwright.sync_api import expect

    stat = container.locator(f'[data-mv-stat="{key}"]')
    expect(stat).to_be_visible(timeout=30_000)
    if value is None:
        expect(stat).to_have_attribute("data-value", "")
    else:
        # The UI rounds the visible text. Its numeric attribute retains the
        # measured value used for that label, including a real zero.
        expect(stat).to_have_attribute("data-value", re.compile(r"^-?\d"), timeout=30_000)
        assert float(stat.get_attribute("data-value")) == pytest.approx(value, abs=1e-8)


def test_released_atlas_header_panel_selection_and_shared_fraction_denominator(chromium_browser):
    from playwright.sync_api import expect

    assets = files("sctrial.interactive").joinpath("atlas", "data")
    study = json.loads(assets.joinpath("study.json").read_text("utf-8"))
    layout = study["map"]
    points = np.frombuffer(assets.joinpath("map.bin").read_bytes(), dtype=np.uint8).reshape(
        layout["rows"], layout["stride"]
    )
    assert len(points) == 141_553
    groups = {(g["arm"], g["visit"], g["population"]): g for g in study["groups"]}
    arms = {a["id"]: i for i, a in enumerate(study["arms"])}
    visits = {v["id"]: (i, v["label"]) for i, v in enumerate(study["visits"])}
    pops = {p["id"]: i for i, p in enumerate(study["populations"])}
    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(server.origin)
        expect(page.locator("#atlasTitle")).to_have_text("Tumor immune atlas")
        for arm in ("combo", "chemo"):
            page.locator("#arm").select_option(arm)
            for visit, (code, label) in visits.items():
                page.locator(f'button[data-visit="{visit}"]').click()
                mask = (points[:, 5] == arms[arm]) & (points[:, 6] == code)
                check_header(
                    page, int(mask.sum()), groups[arm, visit, "cd8_t"]["totalParticipants"], label
                )

        dialog = open_map_views(page, "armVisit")
        # The previously chosen arm remains selected until both arms are requested.
        expect(dialog.locator("[data-mv=preview]")).to_have_text("2 panels")
        dialog.get_by_role("button", name="Select all study arms", exact=True).click()
        expect(dialog.locator("[data-mv=preview]")).to_have_text("4 panels")
        dialog.get_by_role("button", name="Clear cell types", exact=True).click()
        dialog.get_by_role("checkbox", name="CD8 T cell", exact=True).check()
        dialog.get_by_role("checkbox", name="B cell", exact=True).check()
        dialog.get_by_role("button", name="Apply views").click()
        grid = page.locator("#facetMaps")
        expect(grid.locator(".mv-panel")).to_have_count(4)
        for arm, visit, key in (("combo", "post", "Enter"), ("chemo", "pre", "Space")):
            code, label = visits[visit]
            arm_mask = points[:, 5] == arms[arm]
            visit_mask = arm_mask & (points[:, 6] == code)
            cd8 = points[:, 4] == pops["cd8_t"]
            visible = visit_mask & np.isin(points[:, 4], [pops["cd8_t"], pops["b_cell"]])
            panel = grid.locator(f'.mv-panel[data-visit="{visit}"][data-arm="{arm}"]')
            select = panel.locator(".mv-select")
            select.press(key)
            expect(select).to_have_attribute("aria-pressed", "true")
            expect(grid.locator(".mv-select[aria-pressed=true]")).to_have_count(1)
            # The released pre/post pairs have a common participant ordering
            # within arm across populations. Count the union over visible types.
            aligned_pairs = [
                groups[arm, visit, pop]["participantPairs"] for pop in ("cd8_t", "b_cell")
            ]
            people = sum(
                any(p[visit]["cells"] for p in records)
                for records in zip(*aligned_pairs, strict=True)
            )
            check_header(page, int(visible.sum()), people, label)
            expect(panel.locator(".mv-panel-count")).to_contain_text(f"{visible.sum():,}")
            check_value(panel, "cells", int((visit_mask & cd8).sum()))
            check_value(panel, "totalCells", int(visit_mask.sum()))
            by_visit = [
                ((points[:, 6] == v) & cd8 & arm_mask).sum()
                / ((points[:, 6] == v) & arm_mask).sum()
                for v, _ in visits.values()
            ]
            check_value(panel, "fraction", by_visit[code])
            check_value(panel, "delta", 100 * (by_visit[1] - by_visit[0]))
            for other, (v, _) in visits.items():
                denominator = (points[:, 6] == v) & arm_mask
                expect(page.locator(f"#evidence .ev-end.ev-{other}")).to_contain_text(
                    f"{(denominator & cd8).sum():,} / {denominator.sum():,} cells"
                )

        page.locator('[data-mv-display="change"]').click()
        expect(grid.locator(".mv-panel")).to_have_count(2)
        for arm in ("chemo", "combo"):
            denominator = points[:, 5] == arms[arm]
            frac = [
                np.mean(points[denominator & (points[:, 6] == v), 4] == pops["cd8_t"])
                for v in (0, 1)
            ]
            change = 100 * (frac[1] - frac[0])
            panel = grid.locator(f'.mv-panel[data-arm="{arm}"]')
            check_value(panel, "delta", change)
            # The signed mass of all bins must equal the observed fraction change.
            canvas = panel.locator("canvas")
            expect(canvas).to_have_attribute("data-binned-change", re.compile(r"^-?\d"))
            assert float(canvas.get_attribute("data-binned-change")) == pytest.approx(
                change, abs=1e-8
            )
        page.locator('[data-mv-display="cells"]').click()

        assert not errors


def test_comparison_routes_preserve_layout_scope_and_encoding(chromium_browser):
    from playwright.sync_api import expect

    with atlas.serve() as (server, _), chromium_browser.new_context(
        viewport={"width": 1280, "height": 800}, reduced_motion="reduce"
    ) as ctx:
        page = ctx.new_page()
        panels = page.locator(".mv-panel")
        signatures = []
        for route in ("dialog", "toolbar"):
            page.goto(server.origin)
            expect(page.locator("#atlasTitle")).to_have_text("Tumor immune atlas")
            if route == "dialog":
                dialog = open_map_views(page, "armVisit")
                expect(dialog.locator("[data-mv=preview]")).to_have_text("4 panels")
                dialog.get_by_role("button", name="Apply views").click()
            else:
                page.locator("#contrastSide").click()
                page.locator("#contrastSplit").select_option("armVisit")
            expect(panels).to_have_count(4)
            expect(page.locator("#mapPanelCount")).to_have_text("4 panels")
            expect(page.locator("#facetMaps")).to_have_attribute("data-display", "cells")
            signatures.append(panels.locator(".mv-select").all_inner_texts())
            for pane in ("#facetMaps", ".inspector"):
                assert page.locator(pane).evaluate("e => e.clientHeight >= e.scrollHeight - 1")
            assert page.locator(".contrast-nav").evaluate(
                "e => e.getBoundingClientRect().bottom <= document.querySelector('.mv-grid').getBoundingClientRect().top"
            )
            expect(panels.first).to_be_in_viewport(ratio=0.99)
        assert signatures[0] == signatures[1]

        page.locator("#contrastArmFilter").select_option("chemo")
        page.get_by_role("button", name="Population density", exact=True).click()
        expect(panels).to_have_count(2)
        page.locator("#contrastSingle").click()
        page.locator("#contrastSide").click()
        expect(page.locator("#contrastSplit")).to_have_value("armVisit")
        expect(page.locator("#contrastArmFilter")).to_have_value("chemo")
        expect(page.locator("#facetMaps")).to_have_attribute("data-display", "density")
        dialog = open_map_views(page, "armVisit")
        expect(dialog.locator("[data-mv=preview]")).to_have_text("2 panels")
        expect(dialog.get_by_label("Map display")).to_have_value("density")
        dialog.get_by_label("Map display").select_option("change")
        expect(dialog.locator("[data-mv=preview]")).to_have_text("1 panel")
        dialog.get_by_role("button", name="Apply views").click()
        expect(panels).to_have_count(1)
        expect(page.locator("#mapPanelCount")).to_have_text("1 panel")


def test_filtered_density_survives_clearing_highlight_and_reports_both_visits(chromium_browser):
    from playwright.sync_api import expect

    assets = files("sctrial.interactive").joinpath("atlas", "data")
    study = json.loads(assets.joinpath("study.json").read_text("utf-8"))
    groups = {
        g["visit"]: g for g in study["groups"] if g["arm"] == "combo" and g["population"] == "mast"
    }
    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        page = ctx.new_page()
        page.goto(server.origin)
        page.locator("#arm").select_option("combo")
        page.locator("#choosePop").click()
        page.locator("#populationDialog").get_by_role(
            "button", name=re.compile("^Mast cell")
        ).click()
        percentage = 100 * groups["pre"]["cells"] / groups["pre"]["totalCells"]
        expect(page.locator("#evidence .ev-metric strong").first).to_have_text(f"{percentage:.3g}%")

        page.locator("#focus").click()
        expect(page.locator("#focus")).to_have_attribute("aria-pressed", "true")
        page.locator("#contrastSide").click()
        expect(page.locator("#populationInspector")).to_be_visible()
        expect(page.locator("#focus")).to_have_attribute("aria-pressed", "false")
        dialog = open_map_views(page, "visit")
        dialog.get_by_role("button", name="Clear cell types").click()
        dialog.get_by_role("checkbox", name="Mast cell", exact=True).check()
        dialog.get_by_role("button", name="Apply views").click()
        legend = page.locator("[data-mv=legend]").get_by_role(
            "button", name="Mast cell", exact=True
        )
        if legend.get_attribute("aria-pressed") != "true":
            legend.click()
        legend.click()
        expect(page.locator("#popName")).to_have_text("All cell types")

        visits = study["visits"]
        delta = 100 * (groups["post"]["fraction"] - groups["pre"]["fraction"])
        caption = " / ".join(f"{v['label']} · {groups[v['id']]['cells']:,} cells" for v in visits)
        for index in (0, 1):
            page.locator("[data-mv-display=cells]").click()
            page.locator("#contrastStops button").nth(index).click()
            page.locator("[data-mv-display=change]").click()
            panel = page.locator(".mv-panel")
            expect(panel.locator(".mv-panel-count")).to_have_text(caption)
            canvas = panel.locator("canvas")
            expect(canvas).to_have_attribute("data-binned-change", re.compile(r"^-?\d"))
            assert float(canvas.get_attribute("data-binned-change")) == pytest.approx(delta, abs=1e-9)


@pytest.mark.parametrize("width,height", [(1280, 800), (390, 844)])
def test_keyboard_entry_and_return_for_comparisons_and_lens(chromium_browser, width, height):
    from playwright.sync_api import expect

    with atlas.serve() as (server, _), chromium_browser.new_context(
        viewport={"width": width, "height": height}, reduced_motion="reduce"
    ) as ctx:
        page = ctx.new_page()
        page.goto(server.origin)
        expect(page.locator("#atlasTitle")).to_have_text("Tumor immune atlas")
        side = page.locator("#contrastSide")
        side.press("Enter")
        canvas = page.locator(".mv-panel[data-active=true] .mv-plot-box canvas")
        expect(canvas).to_be_focused()
        expect(canvas).to_be_in_viewport(ratio=0.99)
        before = canvas.screenshot()
        canvas.press("ArrowRight")
        expect(canvas).to_be_focused()
        assert canvas.screenshot() != before
        canvas.press("Escape")
        expect(side).to_be_focused()

        if width == 390:
            page.add_style_tag(content=".contrast-nav :is(button, select, label) { font-size: 20px }")
            split = page.locator("#contrastSplit")
            split.focus()
            split.select_option("armVisit")
            expect(page.locator(".mv-panel")).to_have_count(4)
            expect(page.locator(":focus")).to_be_in_viewport(ratio=0.99)
            if canvas.evaluate("e => e === document.activeElement"):
                canvas.press("Escape")
                expect(split).to_be_focused()
                expect(split).to_be_in_viewport(ratio=0.99)

        single = page.locator("#contrastSingle")
        single.press("Enter")
        canvas = page.locator("#map")
        expect(canvas).to_be_focused()
        canvas.press("Escape")
        expect(single).to_be_focused()
        lens = page.locator("#reference")
        lens.press("Enter")
        expect(canvas).to_be_focused()
        expect(canvas).to_have_attribute("data-lens-cells", re.compile(r"^\d+$"))
        before_count = canvas.get_attribute("data-lens-cells")
        canvas.press("Shift+ArrowRight")
        expect(canvas).not_to_have_attribute("data-lens-cells", before_count)
        canvas.press("Escape")
        expect(lens).to_be_focused()


def test_native_h5ad_participant_and_observation_panel_evidence(chromium_browser):
    """Run with the complete Sade-Feldman processed v6 H5AD specified by environment."""
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_SADE_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_SADE_H5AD to the original, full processed v6 H5AD.")
    path = Path(filename)
    pop = "Exhausted CD8 T cells"
    with h5py.File(path) as study:

        def labels(name):
            node = study["obs"][name]
            categories = list(node["categories"].asstr()[:]) + ["Missing value"]
            return np.asarray(categories)[node["codes"][:]]

        cells = pd.DataFrame(
            {k: labels(k) for k in ("participant_id", "visit", "cell_type", "cd8_state")}
        )
        symbols = study["var"][study["var"].attrs["_index"]].asstr()[:]
        (column,) = np.flatnonzero(symbols == "GZMB")
        # Read this gene across every observation at its native log1p(TPM) precision.
        cells["GZMB"] = study["layers/log1p_tpm"][:, column]
    assert (len(cells), len(symbols)) == (16_291, 55_330)
    target = cells["cell_type"] == pop
    participants = cells.groupby("participant_id", observed=True)
    paired = next(
        name
        for name, d in participants
        if set(d.loc[d.cell_type == pop, "visit"]) == {"Pre", "Post"}
    )
    baseline_only = next(
        name for name, d in participants if set(d.visit) == {"Pre"} and any(d.cell_type == pop)
    )

    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        dlg = page.get_by_role("dialog", name="Review your study")
        expect(dlg.locator('[data-im="geneCatalog"]')).to_have_value("top4000")
        expect(dlg.locator('[data-im="chips"] button')).to_have_count(0)
        dlg.locator('[data-im="advanced"]').evaluate("e => e.open = true")
        dlg.locator('[data-im="arm"]').select_option("")
        dlg.locator('[data-im="signalOptions"] summary').click()
        dlg.get_by_label("Find a gene", exact=True).fill("GZMB")
        dlg.get_by_role("button", name="Add gene").click()
        dlg.get_by_role("button", name="Explore study").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=120_000)
        page.locator("#choosePop").click()
        page.locator("#popList button").filter(has=page.get_by_text(pop, exact=True)).click()
        page.get_by_role("button", name="Gene expression", exact=True).click()
        genes = page.get_by_label("Gene", exact=True)
        genes.select_option(label="GZMB")
        ranked = set(genes.locator("option").all_text_contents())
        assert 4_000 <= len(ranked) <= 4_001
        outside = next(g for g in symbols if g not in ranked)
        page.get_by_role("button", name="Find any gene").click()
        measured = page.get_by_role("dialog", name="Measured genes")
        measured.get_by_role("searchbox").fill(outside)
        measured.get_by_role("button").filter(has=page.get_by_text(outside, exact=True)).click()
        expect(genes.locator("option:checked")).to_have_text(outside, timeout=30_000)
        assert set(genes.locator("option").all_text_contents()) == ranked | {outside}
        genes.select_option(label="GZMB")
        expect(genes.locator("option:checked")).to_have_text("GZMB")
        expect(
            genes.locator("option", has_text=re.compile("^" + re.escape(outside) + "$"))
        ).to_have_count(1)

        available_terms = 50
        for mode, column, values in (
            ("participantVisit", "participant_id", [paired, baseline_only]),
            ("obsVisit", "cd8_state", ["CD8_B", "Missing value"]),
        ):
            dialog = open_map_views(page, mode)
            if mode == "obsVisit":
                dialog.locator('[data-mv="column"]').select_option(column)
            box = dialog.locator(
                '[data-mv="participants"]'
                if mode == "participantVisit"
                else '[data-mv="fieldValues"]'
            )
            box.get_by_role("button", name=re.compile("^Clear ")).click()
            for value in values:
                box.get_by_role("checkbox", name=value, exact=True).check()
            dialog.get_by_role("button", name="Apply views").click()
            for value in values:
                selected = cells[column] == value
                denominator = [int((selected & (cells.visit == v)).sum()) for v in ("Pre", "Post")]
                numerator = [
                    int((selected & target & (cells.visit == v)).sum()) for v in ("Pre", "Post")
                ]
                fractions = [
                    n / d if d else None for n, d in zip(numerator, denominator, strict=True)
                ]
                for idx, label in enumerate(("Pre", "Post")):
                    mask = selected & (cells.visit == label)
                    attr = "participant" if mode == "participantVisit" else "value"
                    panel = page.locator(
                        f'.mv-panel[data-{attr}="{value}"][data-visit="{label.lower()}"]'
                    )
                    panel.locator(".mv-select").click()
                    expect(panel.locator(".mv-select")).to_have_attribute("aria-pressed", "true")
                    check_header(
                        page, int(mask.sum()), cells.loc[mask, "participant_id"].nunique(), label
                    )
                    check_value(panel, "cells", numerator[idx])
                    check_value(panel, "totalCells", denominator[idx])
                    check_value(panel, "fraction", fractions[idx])
                    delta = None if None in fractions else 100 * (fractions[1] - fractions[0])
                    check_value(panel, "delta", delta)
                    mean = cells.loc[mask & target, "GZMB"].mean() if numerator[idx] else None
                    check_value(panel, "mean", mean)
                    evidence = page.locator('[data-pe="inspector"]')
                    expect(evidence).to_have_attribute("data-pe-visit", label.lower())
                    expect(evidence.locator('[data-pe="scope"]')).to_contain_text(value)
                    for v in ("Pre", "Post"):
                        endpoint = selected & (cells.visit == v)
                        selected_cells = cells.loc[endpoint & target, "GZMB"]
                        chart = evidence.locator(f'.pe-chart-row[data-pe-visit="{v.lower()}"]')
                        mark = chart.locator('[data-pe="mean"]')
                        if selected_cells.empty:
                            expect(mark).not_to_have_attribute("data-value", re.compile(".*"))
                        else:
                            expect(mark).to_have_attribute("data-value", re.compile(r"^\d"))
                            assert float(mark.get_attribute("data-value")) == pytest.approx(
                                selected_cells.mean(), abs=1e-8
                            )
                        parent_mean = cells.loc[(cells.visit == v) & target, "GZMB"].mean()
                        assert float(
                            chart.locator('[data-pe="reference"]').get_attribute("data-value")
                        ) == pytest.approx(parent_mean, abs=1e-8)
                        ledger = evidence.locator(f'.pe-count-card[data-pe-visit="{v.lower()}"]')
                        for k, n in {
                            "cells": len(selected_cells),
                            "totalCells": endpoint.sum(),
                            "detected": (selected_cells > 0).sum(),
                            "participants": cells.loc[
                                endpoint & target, "participant_id"
                            ].nunique(),
                            "totalParticipants": cells.loc[endpoint, "participant_id"].nunique(),
                        }.items():
                            expect(ledger.locator(f'[data-pe="{k}"]')).to_have_attribute(
                                "data-value", str(n)
                            )
                page.get_by_role("button", name="Study overview", exact=True).click()
                overview = page.get_by_role("dialog", name="Study overview")
                expect(overview.locator('[data-overview="facet"]')).to_have_text(value)
                for vi, v in enumerate(("pre", "post")):
                    card = overview.locator(f'[data-overview-visit="{v}"]')
                    expect(card.locator('[data-overview="totalCells"]')).to_have_text(
                        f"{denominator[vi]:,}"
                    )
                    expect(card.locator('[data-overview="populationCells"]')).to_have_text(
                        f"{numerator[vi]:,}"
                    )
                expect(overview.locator('[data-overview-visit="post"]')).to_have_attribute(
                    "aria-current", "true"
                )
                overview.get_by_role("button", name="Close study overview").click()
                # No per-cell pathway was pinned or scored. Native participant-paired
                # enrichment remains directly accessible from the empty Pathways tab.
                entry = page.get_by_role("button", name="Run GSEA", exact=True)
                expect(entry).to_be_hidden()
                page.get_by_role("button", name="Pathways", exact=True).click()
                expect(page.get_by_role("dialog", name="Gene-set library")).to_be_hidden()
                expect(page.locator("#browseFeatures")).to_be_visible()
                initial_pathway = page.locator("#firstPathway")
                expect(initial_pathway).to_be_visible()
                expect(initial_pathway).to_have_value("")
                expect(initial_pathway.locator('option:not([value=""])')).to_have_count(
                    available_terms
                )
                expect(entry).to_be_visible()
                entry.click()
                gsea = page.get_by_role("dialog", name="Gene set enrichment")
                expect(gsea.locator('[data-gs="scope"]')).to_contain_text(value)
                expect(gsea.locator('[data-gs="result"]')).to_be_hidden()
                if mode == "participantVisit":
                    expect(gsea.get_by_role("button", name="Run GSEA")).to_be_disabled()
                else:
                    # Recompute complete participants separately for each observed field level.
                    with_population = cells.loc[selected & target]
                    pair_ids = set(
                        with_population.loc[with_population.visit == "Pre", "participant_id"]
                    ) & set(with_population.loc[with_population.visit == "Post", "participant_id"])
                    paired_cells = with_population[with_population.participant_id.isin(pair_ids)]
                    gsea.get_by_role("button", name="Run GSEA").click()
                    expect(gsea.locator('[data-gs="cohort"]')).to_contain_text(
                        f"{len(pair_ids)} paired participants", timeout=150_000
                    )
                    count_text = gsea.locator('[data-gs="tableTitle"]').inner_text()
                    available_terms += int(re.search(r"[\d,]+", count_text)[0].replace(",", ""))
                    for v in ("Pre", "Post"):
                        n = (paired_cells.visit == v).sum()
                        wording = f"{n:,} cells at {v}" if v == "Pre" else f"{n:,} at {v}"
                        expect(gsea.locator('[data-gs="coverage"]')).to_contain_text(wording)
                gsea.locator('[data-gs="close"]').click()
                page.get_by_role("button", name="Gene expression", exact=True).click()
                expect(entry).to_be_hidden()
        # CD8_B has measured cells at both visits, none labelled as B cells.
        page.locator("#choosePop").click()
        page.locator("#popList button").filter(has=page.get_by_text("B cells", exact=True)).click()
        panel = page.locator('.mv-panel[data-value="CD8_B"][data-visit="post"]')
        panel.locator(".mv-select").click()
        assert (
            cells.loc[(cells.cd8_state == "CD8_B") & (cells.visit == "Post"), "cell_type"]
            .ne("B cells")
            .all()
        )
        check_value(panel, "cells", 0)
        check_value(panel, "fraction", 0)
        check_value(panel, "mean", None)
        assert not errors
