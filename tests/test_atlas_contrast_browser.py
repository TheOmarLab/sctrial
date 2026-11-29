"""Exercise the manual contrast controls with complete, observed atlas studies."""

import json
import os
from importlib.resources import files
from pathlib import Path

import h5py
import numpy as np
import pytest
import test_interactive_atlas as atlas

chromium_browser = atlas.browser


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
        expect(page.locator("#atlasTitle")).to_have_text(path.stem, timeout=120_000)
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
