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
        axis.select_option("visit")
        expect(page.locator("[data-mv-display=density]")).to_have_attribute("aria-pressed", "true")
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


def test_single_map_browses_every_participant_and_obs_level(chromium_browser):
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

        people, visits, states = (values(c) for c in ("participant_id", "visit", "cd8_state"))
    assert len(people) == 16_291
    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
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
        axis, track = page.get_by_label("Browse by"), page.locator("#timeTrack")
        panel = page.locator(".mv-panel[data-active=true]")
        axis.select_option("participant")
        expect(panel).to_be_visible()
        expect(page.locator(".mv-panel")).to_have_count(1)
        jump = page.get_by_label("Choose value", exact=True)
        labels = jump.locator("option").all_text_contents()
        assert set(labels) == set(people)
        target = next(name for name in reversed(labels) if (visits[people == name] == "Post").any())
        jump.select_option(label=target)
        expect(panel).to_have_attribute("data-participant", target)
        expect(page.locator("#cohortCells")).to_have_text(
            f"{((people == target) & (visits == 'Pre')).sum():,}"
        )
        axis.select_option("visit")
        track.press("End")
        expect(panel).to_have_attribute("data-participant", target)
        expect(page.locator("#cohortCells")).to_have_text(
            f"{((people == target) & (visits == 'Post')).sum():,}"
        )
        axis.select_option("obs:cd8_state")
        expect(panel).to_have_attribute("data-field", "cd8_state")
        track.press("End")
        level = track.get_attribute("aria-valuetext")
        expect(panel).to_have_attribute("data-value", level)
        expect(page.locator("#cohortCells")).to_have_text(
            f"{((states == level) & (visits == 'Post')).sum():,}"
        )
        page.get_by_role("button", name="Clear grouping").click()
        expect(page.locator("#field")).to_be_visible()
        expect(page.locator("#facetMaps")).to_be_hidden()
        expect(page.locator("#cohortCells")).to_have_text(f"{(visits == 'Post').sum():,}")
        assert not errors
