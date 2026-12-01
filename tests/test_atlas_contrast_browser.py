"""Exercise the manual contrast controls with complete, observed atlas studies."""

import json
import os
import re
from importlib.resources import files
from pathlib import Path

import h5py
import numpy as np
import pytest
import test_interactive_atlas as atlas

from sctrial.interactive._study import read_elem

chromium_browser = atlas.browser
public_h5ad = atlas.public_h5ad


def test_p005_side_by_side_preserves_participant_and_independent_arm_filter(chromium_browser):
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_TNBC_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_TNBC_H5AD to the complete GSE169246 H5AD.")
    path = Path(filename)
    with h5py.File(path) as h5:
        obs = read_elem(h5["obs"])
    person = obs[obs.participant_id.eq("P005")]
    counts = person.groupby("visit", observed=True).size().to_dict()
    assert counts == {"Pre": 4432, "Post": 3742}
    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        settings = page.get_by_role("dialog", name="Review your study")
        settings.locator("[data-im=geneCatalog]").select_option("manual")
        settings.locator("[data-im=catalog]").select_option("reactome")
        settings.locator("[data-im=signalOptions] summary").click()
        settings.get_by_label("Find a gene", exact=True).fill("GZMB")
        settings.get_by_role("button", name="Add gene").click()
        settings.get_by_role("button", name="Explore study").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=120_000)

        page.get_by_role("button", name="Map views").click()
        maps = page.get_by_role("dialog", name="Map views")
        mode = maps.get_by_label("Split maps by")
        mode.select_option("participantVisit")
        maps.get_by_role("button", name="Clear participants").click()
        maps.get_by_role("checkbox", name="P005", exact=True).check()
        mode.select_option("participant")
        expect(maps.locator("[data-mv=participants] input:checked")).to_have_count(1)
        expect(maps.get_by_role("checkbox", name="P005", exact=True)).to_be_checked()
        expect(maps.locator("[data-mv=preview]")).to_have_text("1 panel")
        maps.get_by_role("button", name="Cancel").click()

        def reload_study():
            page.reload()
            try:
                expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=120_000)
            except AssertionError as error:
                visible = page.locator(
                    "#busy:visible, #sessionNotice:visible, #sessionSaveStatus, "
                    "dialog[open] h2, dialog[open] [data-im=error]:visible, "
                    "dialog[open] [data-im=status]:visible, dialog[open] [data-scan=live]"
                ).all_text_contents()
                raise AssertionError(
                    f"TNBC recovery stopped with browser status {visible!r} and page errors {errors!r}"
                ) from error

        nav = page.get_by_role("group", name="Browse study contrasts")
        browse = nav.get_by_label("Browse by")
        browse.select_option("participant")
        participant = nav.get_by_role("combobox", name="Choose value")
        participant.select_option(label="P005")
        expect(page.locator("#cohortCells")).to_have_text("4,432")
        single = nav.get_by_role("button", name="Single", exact=True)
        side = nav.get_by_role("button", name="Side by side", exact=True)
        arm = nav.get_by_role("combobox", name="Arm filter")
        split = nav.get_by_role("combobox", name="Split by")
        all_arms = arm.input_value()
        side.click()
        expect(split).to_have_value("visit")
        panels = page.locator(".mv-panel")

        def check_both(pre, post):
            expect(panels).to_have_count(2)
            for visit, cells in [("pre", pre), ("post", post)]:
                panel = page.locator(f".mv-panel[data-visit={visit}]")
                expect(panel.locator(".mv-panel-count")).to_have_text(f"{cells:,} cells")
                expect(panel.locator(".mv-select strong")).to_contain_text("P005")
                expect(panel).to_have_accessible_name(
                    re.compile("Participant.*P005.*" + visit.title())
                )
                expect(panel.get_by_role("img")).to_have_accessible_name(
                    re.compile("Participant.*P005.*" + visit.title())
                )
            expect(participant.locator("option:checked")).to_have_text("P005")
            expect(page.locator("#contrastContext")).to_contain_text("Participant · P005")

        check_both(counts["Pre"], counts["Post"])
        page.set_viewport_size({"width": 390, "height": 844})
        first, second = (panel.bounding_box() for panel in panels.all())
        assert first["width"] > 300 and second["width"] > 300
        assert first["y"] + first["height"] <= second["y"] + 1
        assert page.locator("#facetMaps").evaluate("el => el.scrollHeight <= el.clientHeight + 1")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
        page.set_viewport_size({"width": 1280, "height": 720})
        arm.select_option(label="Chemo")
        check_both(0, 0)
        arm.select_option(all_arms)
        check_both(counts["Pre"], counts["Post"])
        nav.get_by_role("button", name="Comparison visit, Post").click()
        expect(page.locator(".mv-panel[data-active=true]")).to_have_attribute("data-visit", "post")
        page.get_by_role("button", name="Gene expression", exact=True).click()
        check_both(counts["Pre"], counts["Post"])
        page.get_by_role("button", name="Pathways", exact=True).click()
        if page.locator("#archiveExpression").is_visible():
            page.locator("#archiveExpression").click()
        page.locator("#firstPathway").select_option(index=1)
        expect(page.locator(".mv-panel .mv-plot-box canvas").first).to_be_visible(timeout=90_000)
        expect(page.locator("#facetMaps [data-mv=legend]")).to_contain_text(
            "Interferon", timeout=90_000
        )
        check_both(counts["Pre"], counts["Post"])
        split.select_option("armVisit")
        expect(panels).to_have_count(4)
        for panel in panels.all():
            arm_label, visit = panel.locator(".mv-select strong").inner_text().split(" · ")
            expected = len(person[person.arm.eq(arm_label) & person.visit.eq(visit)])
            expect(panel.locator(".mv-panel-count")).to_have_text(f"{expected:,} cells")
        split.select_option("obsVisit")
        nav.get_by_role("combobox", name="Study field").select_option("response")
        field_panels = page.locator(".mv-panel[data-field=response]")
        expect(field_panels.first).to_be_visible(timeout=30_000)
        for panel in field_panels.all():
            response = panel.get_attribute("data-value")
            visit = panel.get_attribute("data-visit").title()
            expect(panel.locator(".mv-select strong")).to_have_text(
                f"response = {response} · {visit}"
            )
            expect(panel).to_have_accessible_name(re.compile(f"response = {response}.*P005"))
        # The selected annotation panel and its independent participant filter must survive refresh.
        active_response = field_panels.last.get_attribute("data-value")
        field_panels.last.locator(".mv-select").click()
        expect(page.locator("#sessionSaveStatus")).to_have_attribute(
            "data-session-state", "saved", timeout=120_000
        )
        reload_study()
        expect(split).to_have_value("obsVisit", timeout=120_000)
        expect(nav.get_by_role("combobox", name="Study field")).to_have_value("response")
        expect(participant.locator("option:checked")).to_have_text("P005")
        active_panel = page.locator(".mv-panel[data-active=true]")
        expect(active_panel).to_have_attribute("data-value", active_response)
        expect(active_panel).to_have_attribute("data-visit", "post")
        expected = len(person[person.response.eq(active_response) & person.visit.eq("Post")])
        expect(active_panel.locator(".mv-panel-count")).to_have_text(f"{expected:,} cells")
        split.select_option("visit")
        nav.get_by_role("button", name="Gene profile").click()
        expect(page.locator("#facetMaps")).to_be_hidden()
        expect(page.locator(".pw-matrix-scope")).to_contain_text("P005", timeout=90_000)
        expect(split).to_have_value("visit")
        single.click()
        expect(page.locator("#pathwayStage")).to_be_visible()
        expect(single).to_have_attribute("aria-pressed", "true")
        side.click()
        expect(split).to_have_value("visit")
        chart = page.get_by_role("combobox", name="Pathway member chart")
        chart.select_option("dots")
        expect(page.locator(".pw-matrix")).to_be_visible()
        measured = page.locator(".pw-matrix [data-pw-value]")
        expect(measured.first).to_be_visible(timeout=120_000)
        saved = measured.evaluate_all("nodes => nodes.map(n => n.dataset.pwValue)")
        reload_study()
        expect(chart).to_have_value("dots", timeout=120_000)
        expect(split).to_have_value("visit")
        expect(page.locator(".pw-matrix-scope")).to_contain_text("P005", timeout=90_000)
        expect(measured.first).to_be_visible()
        assert measured.evaluate_all("nodes => nodes.map(n => n.dataset.pwValue)") == saved
        page.get_by_role("button", name="Cell map", exact=True).click()
        check_both(counts["Pre"], counts["Post"])
        single.click()
        expect(page.locator("#facetMaps")).to_be_hidden()
        expect(page.locator("#map")).to_be_visible()
        expect(participant.locator("option:checked")).to_have_text("P005")
        expect(page.locator("#cohortCells")).to_have_text("3,742")
        page.get_by_role("button", name="Populations", exact=True).click()
        side.click()
        page.get_by_role("button", name="Map views").click()
        maps = page.get_by_role("dialog", name="Map views")
        maps.get_by_role("button", name="Clear cell types").click()
        maps.get_by_role("checkbox", name="CD8 T cell", exact=True).check()
        maps.get_by_role("button", name="Apply views").click()
        change = page.get_by_role("group", name="Map display").get_by_role(
            "button", name="Visit change"
        )
        change.click()
        page.get_by_role("button", name="Zoom in all maps").click()
        scale = page.locator("#facetMaps [data-mv=ruler]")
        expect(scale).to_contain_text("1.4×")
        reload_study()
        expect(change).to_have_attribute("aria-pressed", "true", timeout=120_000)
        expect(scale).to_contain_text("1.4×")
        expect(participant.locator("option:checked")).to_have_text("P005")
        page.get_by_role("button", name="Map views").click()
        expect(maps.locator("[data-mv=populations] input:checked")).to_have_count(1)
        expect(maps.get_by_role("checkbox", name="CD8 T cell", exact=True)).to_be_checked()
        assert not errors


def test_reverse_visit_contrast_for_one_arm_recomputes_signed_density(
    chromium_browser, public_h5ad
):
    from playwright.sync_api import expect

    path, _ = public_h5ad
    arm = "Paclitaxel"
    with h5py.File(path) as h5:
        obs = read_elem(h5["obs"])
    selected = obs[obs.arm == arm]
    fractions = (selected.cell_type == "CD8 T cell").groupby(selected.visit, observed=True).mean()
    delta = 100 * (fractions["Follow-up"] - fractions["Pre-treatment"])
    assert abs(delta) > 0
    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        page = ctx.new_page()
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        page.locator("[data-im=geneCatalog]").select_option("manual")
        page.locator("[data-im=build]").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=90_000)
        page.locator("#choosePop").click()
        page.locator("#popList button").filter(
            has=page.get_by_text("CD8 T cell", exact=True)
        ).click()
        page.get_by_label("Browse by").select_option("arm")
        nav = page.get_by_role("group", name="Browse study contrasts")
        choice = nav.get_by_role("combobox", name="Choose value")
        if choice.is_visible():
            choice.select_option(label=arm)
        else:
            nav.get_by_role("button", name=arm, exact=True).click()
        expect(page.locator("#contrastContext")).to_contain_text(arm)
        nav.get_by_role("button", name="Comparison visit, Follow-up").click()
        expect(nav.get_by_role("button", name="Comparison visit, Follow-up")).to_have_attribute(
            "aria-pressed", "true"
        )
        nav.get_by_role("button", name="Visit change", exact=True).click()

        def check_change(reference, comparison, target):
            expect(page.locator("#contrastContext")).to_contain_text(
                f"{arm} · {comparison} − {reference} (percentage points per bin)"
            )
            canvas = page.locator(".mv-panel[data-active=true] canvas[data-binned-change]")
            expect(canvas).to_be_visible()
            assert float(canvas.get_attribute("data-binned-change")) == pytest.approx(target)

        check_change("Pre-treatment", "Follow-up", delta)
        nav.get_by_role("button", name="Reference visit, Pre-treatment").click()
        expect(page.locator("#facetMaps")).to_have_attribute("data-display", "density")
        nav.get_by_role("button", name="Change visit pair").click()
        dialog = page.get_by_role("dialog", name="Study settings")
        dialog.get_by_role("button", name="Swap reference and comparison").click()
        expect(dialog.get_by_label("Reference visit")).to_have_value("Follow-up")
        expect(dialog.get_by_label("Comparison visit")).to_have_value("Pre-treatment")
        dialog.get_by_role("button", name="Apply changes").click()
        expect(dialog).to_be_hidden(timeout=90_000)
        page.get_by_role("button", name="Visit change", exact=True).click()
        check_change("Follow-up", "Pre-treatment", -delta)


def test_arm_and_visit_navigation_keeps_split_panels_and_exact_counts(chromium_browser):
    from playwright.sync_api import expect

    data = files("sctrial.interactive").joinpath("atlas", "data")
    study = json.loads(data.joinpath("study.json").read_text())
    points = np.frombuffer(data.joinpath("map.bin").read_bytes(), dtype=np.uint8).reshape(
        study["map"]["rows"], study["map"]["stride"]
    )
    with (
        atlas.serve() as (server, _),
        chromium_browser.new_context(
            viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True
        ) as ctx,
    ):
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(server.origin + "/#arm-change")
        axis = page.get_by_label("Browse by")
        active = page.locator(".mv-panel[data-active=true]")
        track = page.locator("#timeTrack")
        expect(axis).to_have_value("change")
        expect(track).to_be_hidden()
        expect(page.locator("#contrastStops")).to_contain_text("Follow-up minus Pre-treatment")
        canvas = active.locator("canvas")
        original_change = float(canvas.get_attribute("data-binned-change"))
        original_arm = active.get_attribute("data-arm")
        pairs = page.locator("#evidence .ev-pair")
        coordinates = "(rows) => rows.map(r => [r.dataset.yPre, r.dataset.yPost])"
        forward_pairs = pairs.evaluate_all(coordinates)
        assert forward_pairs
        reverse = page.get_by_role("button", name="Reverse visit pair")
        reverse.tap()
        expect(active).to_have_attribute("data-arm", original_arm)
        expect(page.locator("#contrastContext")).to_contain_text("Pre-treatment − Follow-up")
        assert float(canvas.get_attribute("data-binned-change")) == pytest.approx(-original_change)
        assert pairs.evaluate_all(coordinates) == [[right, left] for left, right in forward_pairs]
        reverse.tap()
        expect(active).to_have_attribute("data-arm", original_arm)
        assert float(canvas.get_attribute("data-binned-change")) == pytest.approx(original_change)
        axis.select_option("arm")
        expect(track).to_have_attribute("aria-valuetext", "Atezolizumab + paclitaxel")
        track.press("Home")
        expect(active).to_have_attribute("data-arm", "chemo")
        expect(page.locator("#arm")).to_have_value("all")
        expect(page.locator(".mv-panel")).to_have_count(2)
        expect(axis.locator('option[value="visit"]')).to_have_count(0)
        density = page.locator("[data-mv-display=density]")
        density.click()
        axis.select_option("visit")
        expect(density).to_have_attribute("aria-pressed", "true")
        expect(page.locator(".mv-panel")).to_have_count(4)
        track.press("End")
        expect(active).to_have_attribute("data-visit", "post")
        expect(active).to_have_attribute("data-arm", "chemo")
        axis.select_option("arm")
        track.press("ArrowRight")
        expect(active).to_have_attribute("data-arm", "combo")
        expect(active).to_have_attribute("data-visit", "post")
        visit_index = next(i for i, v in enumerate(study["visits"]) if v["id"] == "post")
        arm_index = next(i for i, a in enumerate(study["arms"]) if a["id"] == "combo")
        mask = (points[:, 5] == arm_index) & (points[:, 6] == visit_index)
        expect(page.locator("#cohortCells")).to_have_text(f"{mask.sum():,}")
        expect(page.locator(".mv-panel")).to_have_count(4)
        # Clicking another visible panel synchronizes its arm without filtering its peers.
        page.locator(".mv-panel[data-arm=chemo][data-visit=pre] .mv-select").tap()
        expect(track).to_have_attribute("aria-valuetext", "Paclitaxel")
        axis.select_option("visit")
        expect(track).to_have_attribute("aria-valuetext", "Pre-treatment")
        page.locator("button[data-visit=post]").tap()
        expect(track).to_have_attribute("aria-valuetext", "Follow-up")
        # Drag the labels themselves, independently of the native range control.
        handle = page.locator("button[data-visit=post]").bounding_box()
        first = page.locator("button[data-visit=pre]").bounding_box()
        y = handle["y"] + handle["height"] / 2
        page.mouse.move(handle["x"] + handle["width"] / 2, y)
        page.mouse.down()
        page.mouse.move(first["x"] + first["width"] / 2, y, steps=8)
        page.mouse.up()
        expect(track).to_have_attribute("aria-valuetext", "Pre-treatment")
        expect(active).to_have_attribute("data-visit", "pre")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
        assert not errors


@pytest.mark.parametrize("width,height", [(1536, 960), (1024, 768), (390, 844)])
def test_single_map_browses_every_participant_and_obs_level(chromium_browser, width, height):
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_SADE_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_SADE_H5AD to the complete Sade-Feldman processed v6 file.")
    path = Path(filename)
    with h5py.File(path) as f:

        def values(column):
            value = f["obs"][column]
            levels = list(value["categories"].asstr()[:]) + ["Missing value"]
            return np.asarray(levels)[value["codes"][:]]

        people, visits, states, cell_types = (
            values(c) for c in ("participant_id", "visit", "cd8_state", "cell_type")
        )
    assert len(people) == 16_291
    all_cells = np.ones(len(people), dtype=bool)
    b_cells = cell_types == "B cells"
    p1 = people == "P1"
    assert [
        (int((p1 & (visits == v)).sum()), int((p1 & (visits == v) & b_cells).sum()))
        for v in ("Pre", "Post")
    ] == [(229, 1), (644, 31)]

    with (
        atlas.serve() as (server, _),
        chromium_browser.new_context(
            reduced_motion="reduce",
            viewport={"width": width, "height": height},
            is_mobile=width < 500,
            has_touch=width < 500,
        ) as ctx,
    ):
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        dlg = page.get_by_role("dialog", name="Review your study")
        dlg.locator('[data-im="geneCatalog"]').select_option("manual")
        dlg.locator('[data-im="advanced"]').evaluate("e => e.open = true")
        dlg.locator('[data-im="arm"]').select_option("")
        dlg.get_by_role("button", name="Explore study").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=120_000)
        page.locator("#choosePop").click()
        page.locator("#popList button").filter(has=page.get_by_text("B cells", exact=True)).click()
        axis, track = page.get_by_label("Browse by"), page.locator("#timeTrack")
        canvas = page.locator("#map")
        original_canvas = canvas.element_handle()
        original_box = canvas.bounding_box()

        def check_scene(mask, visit, scoped=True):
            # Compare the actual map canvas against the original projection, independent
            # of how many panels a replacement density grid might claim to contain.
            expect(canvas).to_be_visible(timeout=8_000)
            expect(page.locator("#facetMaps")).to_be_hidden()
            expect(page.locator(".mv-panel:visible")).to_have_count(0)
            assert canvas.evaluate("(el, original) => el === original", original_canvas)
            box = canvas.bounding_box()
            projection = page.locator(".projection").bounding_box()
            assert abs(box["width"] - original_box["width"]) < 2
            assert projection["width"] - box["width"] < 3
            assert box["height"] >= 0.9 * original_box["height"]
            expect(page.get_by_role("button", name="Fit map", exact=True)).to_be_visible()
            expect(page.locator("#projectionType")).to_contain_text("UMAP", ignore_case=True)
            expect(page.locator("#cohortCells")).to_have_text(
                f"{(mask & (visits == visit)).sum():,}"
            )
            for label in ("Pre", "Post"):
                at_visit = mask & (visits == label)
                expect(canvas).to_have_attribute(
                    "data-visible-" + label.lower(), str(at_visit.sum())
                )
                if scoped:
                    counts = page.locator(f'.pe-count-card[data-pe-visit="{label.lower()}"]')
                    expect(counts.locator('[data-pe="cells"]')).to_have_attribute(
                        "data-value", str((at_visit & b_cells).sum())
                    )
                    expect(counts.locator('[data-pe="totalCells"]')).to_have_attribute(
                        "data-value", str(at_visit.sum())
                    )
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")

        check_scene(all_cells, "Pre", scoped=False)
        axis.select_option("participant")
        jump = page.get_by_label("Choose value", exact=True)
        expect(jump).to_be_visible()
        expect(jump.locator("option")).to_have_count(len(set(people)))
        labels = jump.locator("option").all_text_contents()
        assert set(labels) == set(people)
        jump.select_option(label="P1")
        check_scene(p1, "Pre")
        axis.select_option("visit")
        track.press("End")
        check_scene(p1, "Post")

        # Changing to another participant also updates both visit buffers at the original scale.
        axis.select_option("participant")
        target = next(
            name
            for name in reversed(labels)
            if name != "P1" and (visits[people == name] == "Post").any()
        )
        jump.select_option(label=target)
        check_scene(people == target, "Post")
        axis.select_option("obs:cd8_state")
        for level in ("CD8_G", "Missing value"):
            page.locator("#contrastStops").get_by_role("button", name=level, exact=True).click()
            check_scene(states == level, "Post")
        page.get_by_role("button", name="Clear grouping").click()
        check_scene(all_cells, "Post", scoped=False)
        assert not errors
