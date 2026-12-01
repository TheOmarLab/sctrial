"""Check the downloaded atlas directly from a local file with the complete GSE116256 H5AD."""

import csv
import os
import re
from pathlib import Path

import h5py
import pytest
from test_interactive_atlas import default_title
from test_interactive_browser import comparison_settings, menu_action

from sctrial.interactive._study import read_elem

OFFLINE = (
    Path(__file__).resolve().parents[1] / "design/interactive-mode/sctrial-interactive-preview.html"
)
FRAME = 'iframe[title="Participant analyses"]'


@pytest.fixture(scope="module")
def browser_driver():
    driver = pytest.importorskip("playwright.sync_api")
    with driver.sync_playwright() as playwright:
        yield playwright


@pytest.fixture
def chromium_browser(browser_driver):
    browser = browser_driver.chromium.launch(
        executable_path=os.environ.get("SCTRIAL_TEST_CHROMIUM")
    )
    try:
        yield browser
    finally:
        browser.close()


@pytest.fixture
def aml_file():
    filename = os.environ.get("SCTRIAL_TEST_AML_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_AML_H5AD to the original GSE116256 H5AD.")
    return Path(filename)


def add_outcome(page, kind, name):
    from playwright.sync_api import expect

    page.locator("#participantOutcomes summary").click()
    page.locator("#participantKind").select_option(kind)
    page.get_by_label("Find an outcome", exact=True).fill(name)
    page.locator("#participantFeature").select_option(label=name)
    page.get_by_role("button", name="Add to analyses").click()
    expect(page.locator("#participantFeatureForm")).not_to_have_attribute(
        "aria-busy", "true", timeout=120_000
    )
    expect(page.locator("#participantRetry")).to_be_hidden()


def test_downloaded_atlas_adds_measured_outcomes_fits_and_restores(chromium_browser, aml_file):
    from playwright.sync_api import expect

    with h5py.File(aml_file) as source:
        obs = read_elem(source["obs"])
    grouped = (
        obs[obs.disease_group.eq("Treatment")]
        .groupby(["participant_id", "visit"], observed=True)
        .CyclingScore.mean()
        .unstack()
        .dropna(subset=["Post", "Pre"])
    )
    expected = (grouped.Pre - grouped.Post).mean()
    with chromium_browser.new_context(offline=True) as ctx:
        page = ctx.new_page()
        errors, requests = [], []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.on("request", lambda req: requests.append(req.url))
        page.goto(OFFLINE.as_uri())
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(aml_file)
        review = page.get_by_role("dialog", name="Review your study")
        review.locator("[data-im=advanced]").evaluate("el => el.open = true")
        review.locator("[data-im=arm]").select_option("disease_group")
        review.locator("[data-im=geneCatalog]").select_option("manual")
        review.get_by_role("button", name="Explore study").click()
        expect(page.locator("#atlasTitle")).to_have_text(default_title(aml_file), timeout=120_000)
        page.get_by_role("button", name="Participants", exact=True).click()
        frame = page.frame_locator(FRAME)
        expect(frame.locator("#studyName")).to_contain_text(default_title(aml_file), timeout=120_000)
        add_outcome(page, "gene", "GZMB")
        add_outcome(page, "score", "CyclingScore")
        dialog = comparison_settings(frame)
        feature = dialog.get_by_label("Outcome", exact=True)
        assert {"GZMB", "CyclingScore"}.issubset(feature.locator("option").all_text_contents())
        dialog.get_by_label("Study design", exact=True).select_option("paired")
        dialog.locator("[data-setting=arm]").select_option("Treatment")
        dialog.locator("[data-setting=baseline]").select_option("Post")
        dialog.locator("[data-setting=visit]").select_option("Pre")
        dialog.locator("[data-setting=population]").select_option("All cells")
        feature.select_option(label="CyclingScore")
        dialog.get_by_role("button", name="Apply changes").click()
        menu_action(frame, "View", "Analysis plot")

        def fitted_results():
            expect(frame.locator("#effectPlot .sce-ci")).to_be_visible(timeout=90_000)
            menu_action(frame, "File", "Export results…")
            with page.expect_download() as event:
                frame.locator("#resFile").click()
            rows = list(csv.DictReader(event.value.path().read_text().splitlines()))
            event.value.delete()
            score = next(row for row in rows if row["feature"] == "CyclingScore")
            assert any(row["feature"] == "GZMB" for row in rows)
            assert score["design"] == "paired" and score["first_group"] == "Treatment"
            assert score["population"] == "All cells" and int(score["n"]) == len(grouped)
            assert float(score["estimate"]) == pytest.approx(expected, rel=2e-6)
            return score

        initial = fitted_results()

        def saved_fits():
            return page.locator(FRAME).evaluate(
                "el => el.contentWindow.sctrialParticipantWorksheet.checkpoint().fits.map(([scope, fit]) => [scope, fit.rows])"
            )

        cached = saved_fits()
        assert cached
        expect(page.locator("#sessionSaveStatus")).to_have_attribute(
            "data-session-state", "saved", timeout=120_000
        )
        page.reload()
        expect(frame.locator("#studyName")).to_contain_text(default_title(aml_file), timeout=120_000)
        # The workbook restores the selected model as well as the H5AD and added endpoints.
        assert fitted_results() == initial
        restored = dict(saved_fits())
        for scope, rows in cached:
            assert restored[scope] == rows
        assert not errors
        assert not [url for url in requests if url.startswith(("http:", "https:"))]


def test_webkit_file_origin_shows_participant_workspace_and_file_access_result(
    browser_driver, aml_file, tmp_path
):
    from playwright.sync_api import expect

    if not Path(browser_driver.webkit.executable_path).exists():
        pytest.skip("Install Playwright WebKit to exercise its local-file storage rules.")
    browser = browser_driver.webkit.launch()
    try:
        with browser.new_context() as ctx:
            # WebKit offline emulation also blocks file:// top-level navigation.
            ctx.route(re.compile(r"^https?:"), lambda route: route.abort())
            page = ctx.new_page()
            page.goto(OFFLINE.as_uri())
            page.get_by_role("button", name="Open H5AD").click()
            page.get_by_label("Choose an H5AD file").set_input_files(aml_file)
            review = page.get_by_role("dialog", name="Review your study")
            error = page.locator("[data-im=error]")
            expect(review.or_(error)).to_be_visible(timeout=60_000)
            if review.is_visible():
                review.locator("[data-im=geneCatalog]").select_option("manual")
                review.get_by_role("button", name="Explore study").click()
                expect(page.locator("#atlasTitle")).to_have_text(default_title(aml_file), timeout=120_000)
                page.get_by_role("button", name="Participants", exact=True).click()
                expect(page.frame_locator(FRAME).locator("#studyName")).to_contain_text(
                    default_title(aml_file)
                )
                add_outcome(page, "gene", "GZMB")
                add_outcome(page, "score", "CyclingScore")
            else:
                # WebKit 26 denies synchronous range reads in an opaque-origin worker.
                expect(error).to_contain_text("This browser blocked access to your H5AD")
                expect(error).to_contain_text("python -m sctrial.interactive study.h5ad")
                page.get_by_role("button", name="Close H5AD import").click()
                page.get_by_role("button", name="Participants", exact=True).click()
                frame = page.frame_locator(FRAME)
                frame.get_by_role("button", name="Open participant CSV").click()
                with h5py.File(aml_file) as source:
                    obs = read_elem(source["obs"])
                obs["cell_type"] = obs.cell_type.astype("string").fillna("Missing population label")
                table = (
                    obs.rename(
                        columns={
                            "participant_id": "participant",
                            "disease_group": "arm",
                            "cell_type": "population",
                        }
                    )
                    .groupby(["participant", "arm", "visit", "population"], observed=True)
                    .agg(cells=("CyclingScore", "size"), CyclingScore=("CyclingScore", "mean"))
                    .reset_index()
                )
                assert table.cells.sum() == len(obs)
                csv_path = tmp_path / "GSE116256-participant-scores.csv"
                table.to_csv(csv_path, index=False)
                frame.locator("#csvFile").set_input_files(csv_path)
                expect(frame.locator("#studyName")).to_contain_text(csv_path.stem, timeout=30_000)
                menu_action(frame, "View", "Participant register")
                expect(frame.locator("#atlasResultMount")).to_contain_text("AML")
    finally:
        browser.close()
