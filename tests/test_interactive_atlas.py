"""Browser regressions using every observation in the packaged public GSE169246 atlas."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sctrial.interactive._document import build_workspace
from sctrial.interactive._server import WorkspaceHandler, create_server
from sctrial.interactive._study import LocalStudy


@pytest.fixture(scope="module")
def public_h5ad(tmp_path_factory):
    """Re-encode released per-cell values at their display precision; no participant IDs were released."""
    assets = files("sctrial.interactive").joinpath("atlas").joinpath("data")
    study = json.loads(assets.joinpath("study.json").read_text("utf-8"))
    layout = study["map"]
    payload = assets.joinpath("map.bin").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == layout["sha256"]
    rows = np.frombuffer(payload, dtype=np.uint8).reshape(layout["rows"], layout["stride"])
    assert len(rows) == 141_553
    # Released v17 GSE169246 marker channels at their original display precision.
    # Only this test fixture carries the marker values. The public app loads composition.
    path = Path(__file__).parent / "fixtures" / "gse169246_display_markers.npz"
    with np.load(path) as panel:
        assert (
            str(panel["public_order_sha256"]) == hashlib.sha256(rows[:, :7].tobytes()).hexdigest()
        )
        names = panel["genes"].tolist()
        values = panel["codes"] * (panel["maxima"] / 255.0)
    assert values.shape == (len(rows), 6)
    xy = np.empty((len(rows), 2))
    for axis, domain in enumerate((layout["xDomain"], layout["yDomain"])):
        codes = rows[:, 2 * axis].astype(float) + 256.0 * rows[:, 2 * axis + 1]
        xy[:, axis] = domain[0] + (domain[1] - domain[0]) * codes / 65_535
    obs = pd.DataFrame(index=pd.Index(np.arange(len(rows)).astype(str), name="public_map_row"))
    for column, key, offset in (
        ("cell_type", "populations", 4),
        ("arm", "arms", 5),
        ("visit", "visits", 6),
    ):
        obs[column] = pd.Categorical.from_codes(
            rows[:, offset], [item["label"] for item in study[key]]
        )
    data = ad.AnnData(X=values, obs=obs, var=pd.DataFrame(index=names), obsm={"X_umap": xy})
    data.uns["source"] = "GSE169246 public sctrial atlas, 8-bit display precision, log1p(CP10K)"
    path = tmp_path_factory.mktemp("public-atlas") / "GSE169246_display.h5ad"
    data.write_h5ad(path)

    expected = {}
    for visit in study["visits"]:
        matched = (obs["visit"] == visit["label"]) & (obs["arm"] == "Atezolizumab + paclitaxel")
        pop = matched & (obs["cell_type"] == "CD8 T cell")
        marker = values[pop, names.index("GZMB")]
        interferon = values[pop][:, [names.index("IFIT1"), names.index("ISG15")]]
        expected[visit["id"]] = {
            "cells": int(pop.sum()),
            "total": int(matched.sum()),
            "all_cells": int((obs["visit"] == visit["label"]).sum()),
            "mean": marker.mean(),
            "nonzero": int(np.count_nonzero(marker)),
            "bin2": int(
                np.histogram(marker, bins=32, range=(0, values[:, names.index("GZMB")].max()))[0][1]
            ),
            "pathway": interferon.mean(axis=1).mean(),
        }
    yield path, expected


@pytest.fixture(scope="module")
def browser():
    driver = pytest.importorskip(
        "playwright.sync_api", reason="Install Playwright to run browser tests"
    )
    with driver.sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.environ.get("SCTRIAL_TEST_CHROMIUM")
        )
        try:
            yield browser
        finally:
            browser.close()


def default_title(path):
    """Return the study title that the atlas proposes for a file name."""
    stem = re.sub(r"_with_gsea$", "", Path(path).stem, flags=re.IGNORECASE)
    return re.sub(r"_+", " ", stem).strip()


@contextmanager
def serve(path=None):
    requests = []

    class RecordingHandler(WorkspaceHandler):
        def log_request(self, code="-", size="-"):
            requests.append((self.command, self.path, int(code)))

    with create_server(LocalStudy(path) if path else None, build_workspace()) as server:
        server.RequestHandlerClass = RecordingHandler
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server, requests
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("launcher", [False, True], ids=["browser-file", "launcher-file"])
def test_open_real_study(browser, public_h5ad, launcher):
    from playwright.sync_api import expect

    path, expected = public_h5ad
    with serve(path if launcher else None) as (server, requests):
        context = browser.new_context(reduced_motion="reduce")
        origins = []
        context.add_init_script(
            """window.addEventListener('DOMContentLoaded', () => {
              const observer = new MutationObserver(() => {
                const panel = document.querySelector('.im-scanning .im-progress');
                const bar = panel?.querySelector('progress');
                if (bar?.getAttribute('aria-label') === 'Ranking genes' && bar.hasAttribute('value')) {
                  window.displayedGeneRanking = {
                    cells: panel.querySelector('[data-scan=cells]').textContent,
                    features: panel.querySelector('[data-scan=genes]').textContent,
                    percent: bar.value,
                    announcement: panel.querySelector('[aria-live]').textContent
                  };
                }
              });
              observer.observe(document.body, {subtree:true, childList:true, attributes:true});
            });"""
        )
        context.on("request", lambda req: origins.append(urlsplit(req.url).netloc))
        try:
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.goto(server.origin)
            if not launcher:
                page.get_by_role("button", name="Open H5AD").click()
                page.get_by_label("Choose an H5AD file").set_input_files(str(path))
            dlg = page.get_by_role("dialog", name="Review your study")
            expect(dlg).to_be_visible(timeout=30_000)
            expect(dlg.locator('[data-im="participant"]')).to_have_value("")
            expect(dlg.locator('[data-im="population"]')).to_have_value("cell_type")
            expect(dlg.locator('[data-im="geneCatalog"]')).to_have_value("top4000")
            dlg.locator('[data-im="advanced"] summary').click()
            dlg.locator('[data-im="normalization"]').select_option("log1p")
            dlg.locator('[data-im="signalOptions"] summary').click()
            dlg.get_by_label("Find a gene", exact=True).fill("GZMB")
            dlg.get_by_role("button", name="Add gene").click()
            # The collection shown in the settings picker follows the chosen library.
            library_choice = dlg.locator('[data-im="catalog"]')
            library_choice.select_option("Hs:h.all")
            expect(dlg.locator('[data-im="pathCount"]')).to_contain_text("of 50")
            search = dlg.get_by_role("searchbox", name="Pin gene sets from this collection")
            search.fill("HALLMARK_INTERFERON")
            expect(dlg.locator('[data-im="pathways"] input')).to_have_count(2)
            dlg.locator('input[value="Hs:h.all:HALLMARK_INTERFERON_ALPHA_RESPONSE"]').check()
            library_choice.select_option("reactome")
            expect(search).to_have_value("")
            expect(dlg.locator('[data-im="pathCount"]')).to_contain_text(
                "of 3 gene sets · 1 pinned"
            )
            dlg.get_by_role("button", name="Unpin HALLMARK_INTERFERON_ALPHA_RESPONSE").click()
            dlg.locator('input[value="Reactome_2022:ifn_ab"]').check()
            dlg.get_by_role("button", name="Explore study").click()
            expect(page.locator("#atlasTitle")).to_have_text(default_title(path), timeout=45_000)
            expect(page.locator("#cohortCells")).to_have_text(f"{expected['pre']['all_cells']:,}")
            stage = page.evaluate("window.displayedGeneRanking")
            assert stage["cells"] == "141,553" and stage["features"] == "6"
            assert 0 <= stage["percent"] <= 100 and "Ranking genes" in stage["announcement"]
            expect(page.locator("#participantStat")).to_be_hidden()
            page.locator("#arm").select_option(label="Atezolizumab + paclitaxel")
            page.locator("#choosePop").click()
            page.locator("#popList button").filter(
                has=page.get_by_text("CD8 T cell", exact=True)
            ).click()
            for visit in ("pre", "post"):
                page.locator(f'button[data-visit="{visit}"]').click()
                g = expected[visit]
                expect(page.locator("#popMeta")).to_contain_text(f"{g['cells']:,} cells")
                expect(page.locator("#captureCount")).to_contain_text(f"{g['total']:,} cells")
                expect(page.locator(f".ev-end.ev-{visit}")).to_contain_text(
                    f"{g['cells']:,} / {g['total']:,}"
                )
            expect(page.locator(".ev-pair")).to_have_count(0)
            page.get_by_role("button", name="Visit lens", exact=True).click()
            expect(page.locator("#map")).to_have_attribute(
                "aria-label", re.compile("Follow-up.*Visit lens active")
            )
            expect(page.locator("#reference")).to_have_attribute(
                "aria-describedby", "visitLensHelp"
            )
            expect(page.locator("#visitLensHelp")).to_have_text(
                "Shows one visit inside a movable circle and the other visit outside it."
            )
            expect(page.locator("#projectionType")).to_have_attribute(
                "title", "Uniform manifold approximation and projection"
            )
            page.locator("#map").press("ArrowRight")
            page.get_by_role("button", name="Gene expression", exact=True).click()
            expect(page.get_by_role("button", name="Run GSEA")).to_be_hidden()
            gene_control = page.get_by_label("Gene", exact=True)
            assert set(gene_control.locator("option").all_text_contents()) == {
                "GZMB",
                "NKG7",
                "ISG15",
                "IFIT1",
                "MS4A1",
                "CD79A",
            }
            gene_control.select_option(label="NKG7")
            expect(gene_control.locator("option:checked")).to_have_text("NKG7")
            gene_control.select_option(label="GZMB")
            expect(page.locator(".ev-metric strong").first).to_contain_text(
                f"{expected['post']['mean']:.2f}"
            )
            # Legends and inspectors name the scale in plain words; Study overview keeps it exact.
            expect(page.locator(".ev-metric small").first).to_have_text("expression (log scale)")
            expect(page.locator("#fieldLegend")).to_contain_text("expression (log scale)")
            page.get_by_role("button", name="Study overview", exact=True).click()
            overview = page.get_by_role("dialog", name="Study overview", exact=True)
            expect(overview.locator('[data-overview="unit"]')).to_contain_text(
                "stored log1p expression"
            )
            overview.get_by_role("button", name="Close study overview").click()
            for visit, g in expected.items():
                expect(page.locator(f".ev-end.ev-{visit}")).to_contain_text(
                    f"{g['nonzero']:,} / {g['cells']:,}"
                )
            hist = page.locator("[data-ev-hist]")
            hist.press("Home")
            hist.press("ArrowRight")
            for key, visit in (("pre", "Pre-treatment"), ("post", "Follow-up")):
                expect(page.locator("[data-ev-bin]")).to_contain_text(
                    f"{visit} {expected[key]['bin2']:,}"
                )
            page.get_by_role("button", name="Browse 6 ranked genes").click()
            catalog = page.get_by_role("dialog", name="Ranked genes")
            catalog.get_by_role("searchbox").fill("GZMB")
            catalog.get_by_role("button", name=re.compile("GZMB")).click()
            expect(catalog).not_to_be_visible()
            expect(page.locator(".ev-metric strong").first).to_contain_text(
                f"{expected['post']['mean']:.2f}"
            )
            page.get_by_role("button", name="Pathways", exact=True).click()
            expect(page.get_by_role("button", name="Run GSEA")).to_be_visible()
            assert sorted(page.locator(".pw-menu option").all_text_contents()) == ["IFIT1", "ISG15"]
            for visit, g in expected.items():
                expect(page.locator(f".ev-end.ev-{visit} strong")).to_have_text(
                    f"{g['pathway']:.3f}"
                )
            assert not errors
            assert set(origins) <= {server.host_header, ""}
            assert {method for method, _, _ in requests} <= {"GET", "HEAD"}
            assert (
                any(route == "/local/h5ad" and code == 206 for _, route, code in requests)
                == launcher
            )
        finally:
            context.close()


def test_edit_uploaded_study_and_change_collection_without_rebuilding(browser, public_h5ad):
    from playwright.sync_api import expect

    path, expected = public_h5ad
    with serve() as (server, _):
        context = browser.new_context(reduced_motion="reduce")
        try:
            # Hosted studies must still load their bundled Hallmark definitions
            # when the server blocks direct downloads of .symbols.gmt files.
            context.route(re.compile(r"\.symbols\.gmt(?:$|\?)"), lambda route: route.abort())
            context.add_init_script(
                """window.atlasBuilds = 0;
                const original = Worker.prototype.postMessage;
                Worker.prototype.postMessage = function(message, ...rest) {
                  if (message?.type === "build") window.atlasBuilds++;
                  if (message?.type === "measure" && window.holdNextMeasurement) {
                    window.holdNextMeasurement = false;
                    window.releaseMeasurement = () => new Promise(resolve => {
                      const done = event => {
                        if (event.data.id !== message.id || event.data.progress) return;
                        this.removeEventListener("message", done);
                        resolve();
                      };
                      this.addEventListener("message", done);
                      original.call(this, message, ...rest);
                    });
                    return;
                  }
                  return original.call(this, message, ...rest);
                };"""
            )
            page = context.new_page()
            page.goto(server.origin)
            page.get_by_role("button", name="Open H5AD").click()
            page.get_by_label("Choose an H5AD file").set_input_files(str(path))
            dlg = page.get_by_role("dialog", name="Review your study")
            dlg.locator('[data-im="geneCatalog"]').select_option("manual")
            dlg.locator('[data-im="catalog"]').select_option("Hs:h.all")
            dlg.get_by_role("button", name="Explore study").click()
            expect(page.locator("#atlasTitle")).to_have_text(default_title(path), timeout=45_000)
            expect(page.locator("#cohortCells")).to_have_text(f"{expected['pre']['all_cells']:,}")

            page.get_by_role("button", name="Find any gene").click()
            genes = page.get_by_role("dialog", name="Measured genes")
            genes.get_by_role("searchbox").fill("MS4A1")
            genes.get_by_role("button", name=re.compile("MS4A1")).click()
            expect(page.locator("#quickFeature option:checked")).to_have_text("MS4A1")

            def measure(name):
                page.get_by_role("button", name="Pathways", exact=True).click()
                library = page.get_by_role("dialog", name="Gene-set library")
                expect(library).to_be_hidden()
                page.locator("#browseFeatures").click()
                library.get_by_role("searchbox").fill(name)
                library.get_by_role("button", name=re.compile(re.escape(name))).click()
                expect(library).to_be_hidden()

            measure("HALLMARK_INTERFERON_ALPHA_RESPONSE")
            chosen = page.locator("#evidence").get_by_label("Pathway", exact=True)
            expect(chosen.locator("option")).to_have_count(50)
            # An arm change while a real H5AD read is waiting must keep the new selection.
            page.evaluate("window.holdNextMeasurement = true")
            chosen.select_option(label="HALLMARK_INTERFERON_GAMMA_RESPONSE")
            page.locator("#arm").select_option(index=1)
            page.evaluate("window.releaseMeasurement()")
            expect(page.locator("#quickFeature option:checked")).to_have_text(
                "HALLMARK_INTERFERON_GAMMA_RESPONSE"
            )
            chosen.select_option(label="HALLMARK_INTERFERON_ALPHA_RESPONSE")
            expect(page.locator("#quickFeature option:checked")).to_have_text(
                "HALLMARK_INTERFERON_ALPHA_RESPONSE"
            )
            # ISG15 is the one matched member in this released six-gene matrix.
            expect(page.locator(".pw-menu option")).to_have_text(["ISG15"])

            # None of the six released marker channels belongs to this Hallmark set.
            chosen.select_option(label="HALLMARK_ADIPOGENESIS")
            expect(page.locator("#measurementStatus")).to_contain_text(re.compile("match|measured"))
            expect(chosen.locator("option:checked")).to_have_text(
                "HALLMARK_INTERFERON_ALPHA_RESPONSE"
            )
            expect(page.locator("#quickFeature option:checked")).to_have_text(
                "HALLMARK_INTERFERON_ALPHA_RESPONSE"
            )
            expect(page.locator(".pw-menu option")).to_have_text(["ISG15"])
            # A late worker response cannot reopen Pathways after switching sections.
            page.evaluate("window.holdNextMeasurement = true")
            chosen.select_option(label="HALLMARK_INTERFERON_GAMMA_RESPONSE")
            page.get_by_role("button", name="Populations", exact=True).click()
            page.evaluate("window.releaseMeasurement()")
            expect(page.locator('[data-layer="composition"]')).to_have_attribute(
                "aria-pressed", "true"
            )
            expect(page.locator("#measurementStatus")).to_have_text("")

            page.get_by_role("button", name="Pathways", exact=True).click()
            for members in (["GZMB", "NKG7"], ["CD79A", "MS4A1"]):
                page.locator("#editCollection").click()
                collection = page.get_by_role("dialog", name="Change gene set collection")
                collection.locator('[data-im="catalog"]').select_option("gmt")
                collection.locator('[data-im="gmt"]').fill(
                    "\t".join(["Measured marker panel", "GSE169246 public atlas", *members])
                )
                collection.get_by_role("button", name="Apply collection").click()
                expect(collection).to_be_hidden()
                # The second GMT reuses the same name for a different measured
                # panel. Its predecessor must disappear before it can be selected.
                expect(page.locator('button[data-layer="pathway"]')).to_have_attribute(
                    "aria-pressed", "true"
                )
                measure("Measured marker panel")
                assert sorted(page.locator(".pw-menu option").all_text_contents()) == sorted(
                    members
                )
            assert page.evaluate("window.atlasBuilds") == 1

            page.locator("#editStudyFields").click()
            settings = page.get_by_role("dialog", name="Study settings")
            settings.locator('[data-im="title"]').fill("GSE169246 paired tumor biopsies")
            settings.get_by_role("button", name="Apply changes").click()
            expect(page.locator("#atlasTitle")).to_have_text(
                "GSE169246 paired tumor biopsies", timeout=45_000
            )
            assert page.evaluate("window.atlasBuilds") == 2

            # Selecting raw counts for released non-integer log-expression must
            # restore the editable controls and focus after the failed import.
            page.locator("#editStudyFields").click()
            settings.locator('[data-im="normalization"]').select_option("counts")
            settings.locator('[data-im="signalOptions"] summary').click()
            settings.get_by_label("Find a gene", exact=True).fill("MS4A1")
            settings.get_by_role("button", name="Add gene").click()
            settings.get_by_role("button", name="Apply changes").click()
            expect(settings.get_by_role("alert")).to_contain_text("integer counts")
            expect(settings.get_by_role("button", name="Apply changes")).to_be_focused()
            settings.get_by_role("button", name="Cancel", exact=True).click()
            expect(page.locator("#editStudyFields")).to_be_focused()
        finally:
            context.close()


def test_launcher_byte_ranges_read_the_original_file(public_h5ad):
    path, _ = public_h5ad
    digest = hashlib.sha256(path.read_bytes()).digest()
    opener = build_opener(ProxyHandler({}))
    with serve(path) as (server, _):
        url = server.origin + "/local/h5ad"
        token = {"X-sctrial-session": server.session}
        with opener.open(Request(url, headers=token, method="HEAD")) as response:
            assert response.status == 200
            assert int(response.headers["Content-Length"]) == path.stat().st_size
            assert response.headers["Accept-Ranges"] == "bytes"
        first, last = 123, 8193
        with opener.open(
            Request(url, headers={**token, "Range": f"bytes={first}-{last}"})
        ) as response:
            assert response.status == 206
            assert (
                response.headers["Content-Range"] == f"bytes {first}-{last}/{path.stat().st_size}"
            )
            with path.open("rb") as source:
                source.seek(first)
                assert response.read() == source.read(last - first + 1)
        with pytest.raises(HTTPError) as invalid_range:
            opener.open(
                Request(
                    url,
                    headers={
                        **token,
                        "Range": f"bytes={path.stat().st_size}-{path.stat().st_size}",
                    },
                )
            )
        assert invalid_range.value.code == 416
        with pytest.raises(HTTPError) as missing_token:
            opener.open(Request(url, headers={"Range": "bytes=0-7"}))
        assert missing_token.value.code == 403
    assert hashlib.sha256(path.read_bytes()).digest() == digest


def test_lens_direction_and_filtered_visit_panels(browser):
    from playwright.sync_api import expect

    atlas = files("sctrial.interactive").joinpath("atlas", "data")
    study = json.loads(atlas.joinpath("study.json").read_text("utf-8"))
    layout = study["map"]
    points = np.frombuffer(atlas.joinpath("map.bin").read_bytes(), dtype=np.uint8).reshape(
        layout["rows"], layout["stride"]
    )
    selected = {"b_cell", "cd8_t"}
    pop_mask = np.isin(
        points[:, 4],
        [i for i, pop in enumerate(study["populations"]) if pop["id"] in selected],
    )

    with serve() as (server, _), browser.new_context(reduced_motion="reduce") as context:
        page = context.new_page()
        page.goto(server.origin)
        expect(page.locator("#atlasTitle")).to_have_text("Tumor immune atlas")
        page.locator("#reference").click()
        expect(page.locator("#visitBadge")).to_have_text("Outside · Pre-treatment")
        page.locator("#swapLens").click()
        expect(page.locator("#visitBadge")).to_have_text("Outside · Follow-up")
        expect(page.locator("#reference")).to_have_attribute("aria-pressed", "true")
        page.locator("button[data-visit=pre]").click()
        expect(page.locator("#reference")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#visitBadge")).to_have_text("Outside · Pre-treatment")

        page.locator("#mapViews").click()
        boxes = page.locator('[data-mv="populations"] input[type="checkbox"]')
        assert boxes.count() == len(study["populations"])
        for box in boxes.all():
            box.set_checked(box.input_value() in selected)
        page.locator('[data-mv="apply"]').click()
        combo = next(i for i, a in enumerate(study["arms"]) if a["id"] == "combo")
        for i, visit in enumerate(study["visits"]):
            n = int((pop_mask & (points[:, 5] == combo) & (points[:, 6] == i)).sum())
            page.locator(f'button[data-visit="{visit["id"]}"]').click()
            expect(page.locator("#captureCount")).to_have_text(f"{n:,} cells in selection")
            expect(page.locator("#cohortCellsLabel")).to_have_text(
                f"{visit['label']} cells in selection of {layout['rows']:,} in study"
            )
            expect(page.locator("#cohortPeopleLabel")).to_have_text(
                f"participants in selection at {visit['label']} "
                f"of {study['study']['participants']:,} in study"
            )

        page.locator("#mapViews").click()
        page.locator('[data-mv="mode"]').select_option("armVisit")
        page.locator('[data-mv="apply"]').click()
        expect(page.locator("#facetMaps")).to_be_visible()
        expect(page.locator("#arm")).to_have_value("all")
        cards = page.locator("#facetMaps .mv-panel")
        expect(cards).to_have_count(4)
        # Each arm's follow-up panel reports its change, pooled over the cells of the arm.
        expect(cards.locator(".mv-change-line").filter(has_text="pooled change")).to_have_count(2)
        expect(page.locator("#cohortCellsLabel")).to_have_text(
            re.compile(rf"^\S.* cells in selected panel\s+of {layout['rows']:,} in study$")
        )
        expect(page.locator("#cohortPeopleLabel")).to_have_text(
            re.compile(
                rf"^participants? in selected panel\s+of {study['study']['participants']:,} in study$"
            )
        )
        for arm_index, arm in enumerate(study["arms"][1:], start=1):
            for visit_index, visit in enumerate(study["visits"]):
                n = int(
                    (pop_mask & (points[:, 5] == arm_index) & (points[:, 6] == visit_index)).sum()
                )
                card = cards.locator(
                    f'xpath=self::*[@data-arm="{arm["id"]}" and @data-visit="{visit["id"]}"]'
                )
                expect(card.locator(".mv-panel-count")).to_contain_text(f"{n:,}")
        for layer in ("expression", "pathway"):
            page.locator(f'[data-layer="{layer}"]').click()
            expect(page.locator("#chooseFeatureSource")).to_be_visible()
            for selector in ("#mapViews", "#contrastSide", "#reference", "#facetMaps"):
                expect(page.locator(selector)).to_be_hidden()
        page.locator('[data-layer="composition"]').click()
        expect(cards).to_have_count(4)
        page.set_viewport_size({"width": 390, "height": 844})
        assert cards.nth(0).locator("canvas").bounding_box()["width"] > 300
        cards.last.get_by_role("button", name="View evidence").click()
        expect(page.locator("#populationInspector")).to_be_focused()
        page.locator("#mapViews").click()
        page.locator('[data-mv="mode"]').select_option("single")
        page.locator('[data-mv="apply"]').click()
        expect(page.locator("#field")).to_be_visible()
        expect(page.locator("#facetMaps")).to_be_hidden()
        expect(page.locator("#mapSelectionValue")).to_contain_text(page.locator("#popName").inner_text())


def test_atlas_and_worksheet_fonts_load_locally_and_offline(browser):
    offline = Path(__file__).resolve().parents[1] / "design" / "interactive-mode"
    with serve() as (server, _), browser.new_context() as context:
        page = context.new_page()
        responses = []
        page.on("response", lambda response: responses.append(response))
        for name, url in (
            ("atlas", server.origin),
            ("worksheet", server.origin + "/workspace.html"),
            ("offline atlas", (offline / "sctrial-interactive-preview.html").as_uri()),
            ("offline worksheet", (offline / "sctrial-analysis-worksheet.html").as_uri()),
        ):
            responses.clear()
            page.goto(url)
            faces = page.evaluate(
                """async () => {
                    const loaded = await document.fonts.load('500 14px Inter');
                    return {
                        names: loaded.map(face => [face.family, face.status]),
                        applied: getComputedStyle(document.body).fontFamily.split(',')[0].trim(),
                    };
                }"""
            )
            assert ["Inter", "loaded"] in faces["names"], name
            assert faces["applied"].strip("'\"") == "Inter", name
            fonts = [
                r
                for r in responses
                if r.request.resource_type == "font" and r.url.startswith("http")
            ]
            if name == "atlas":
                assert len(fonts) == 1 and fonts[0].url.startswith(server.origin + "/fonts/")
                assert fonts[0].ok and fonts[0].headers["content-type"].startswith("font/woff2")
            else:
                assert not fonts, name


def test_participant_section_keeps_atlas_selection_without_mapped_participants(
    browser, public_h5ad
):
    from playwright.sync_api import expect

    path, expected = public_h5ad
    with serve() as (server, _), browser.new_context(reduced_motion="reduce") as context:
        page = context.new_page()
        page.goto(server.origin)
        header = page.locator("header")
        expect(
            header.get_by_role("link", name=re.compile(r"workspace|worksheet", re.I))
        ).to_have_count(0)
        expect(
            header.locator('a[href*="workspace.html"], a[href*="worksheet.html"]')
        ).to_have_count(0)

        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        review = page.get_by_role("dialog", name="Review your study")
        review.locator('[data-im="geneCatalog"]').select_option("manual")
        review.locator('[data-im="signalOptions"] summary').click()
        review.get_by_label("Find a gene", exact=True).fill("NKG7")
        review.get_by_role("button", name="Add gene").click()
        review.get_by_role("button", name="Explore study").click()
        expect(page.locator("#atlasTitle")).to_have_text(default_title(path), timeout=45_000)
        page.locator("#arm").select_option(label="Atezolizumab + paclitaxel")
        page.locator("#choosePop").click()
        page.locator("#popList button").filter(has=page.get_by_text("B cell", exact=True)).click()
        page.locator('button[data-visit="post"]').click()
        page.get_by_role("button", name="Gene expression", exact=True).click()
        page.get_by_label("Gene", exact=True).select_option(label="NKG7")
        statistic = page.locator(".ev-metric strong").first.inner_text()
        atlas_document = page.evaluate("performance.timeOrigin")

        page.get_by_role("button", name="Study overview", exact=True).click()
        notes = page.get_by_role("dialog", name="Study overview")
        expect(notes.get_by_role("link", name="Participant worksheet")).to_have_count(0)
        notes.get_by_role("button", name="Close study overview").click()
        page.get_by_role("button", name="Participants", exact=True).click()
        expect(page.get_by_role("heading", name="Participant analyses", exact=True)).to_be_visible()
        frame = page.frame_locator('iframe[title="Participant analyses"]')
        expect(frame.locator(".worksheet-empty")).to_contain_text("require participant identifiers")
        expect(frame.get_by_role("button", name="Open participant CSV")).to_be_visible()
        assert len(context.pages) == 1
        page.get_by_role("button", name="Gene expression", exact=True).click()
        assert page.evaluate("performance.timeOrigin") == atlas_document
        expect(page.locator("#atlasTitle")).to_have_text(default_title(path))
        expect(page.locator("#cohortCells")).to_have_text(f"{expected['post']['total']:,}")
        expect(page.locator("#arm option:checked")).to_have_text("Atezolizumab + paclitaxel")
        expect(page.locator("#popName")).to_have_text("B cell")
        expect(page.locator('button[data-visit="post"]')).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#quickFeature option:checked")).to_have_text("NKG7")
        expect(page.locator(".ev-metric strong").first).to_have_text(statistic, use_inner_text=True)


def test_study_overview_uses_active_file_selection_visit_mapping_and_provenance(
    browser, public_h5ad, tmp_path
):
    from playwright.sync_api import expect

    path, _ = public_h5ad
    release = json.loads(
        files("sctrial.interactive").joinpath("atlas", "data", "study.json").read_text("utf-8")
    )["study"]
    first = ad.read_h5ad(path)
    # Re-encode all released observations, changing only field names and
    # attaching the actual source accession and citation stored in the release.
    second = first.copy()
    second.obs = second.obs.rename(
        columns={"visit": "timepoint", "arm": "trial_arm", "cell_type": "cell_annotation"}
    )
    second.uns.update(
        {
            "dataset": release["accession"],
            "doi": release["doi"].removeprefix("https://doi.org/"),
            "citation": release["citation"],
        }
    )
    annotated = tmp_path / "public_marker_panel_with_provenance.h5ad"
    second.write_h5ad(annotated)
    assert first.shape == second.shape == (141_553, 6)

    with serve() as (server, _), browser.new_context(reduced_motion="reduce") as context:
        page = context.new_page()
        page.goto(server.origin)
        overview = page.get_by_role("dialog", name="Study overview", exact=True)
        close = overview.get_by_role("button", name="Close study overview")
        header = page.get_by_role("button", name="Study overview", exact=True)

        def fact(key):
            return overview.locator(f'[data-overview="{key}"]')

        def upload(source):
            page.get_by_role("button", name="Open H5AD").click()
            page.get_by_label("Choose an H5AD file").set_input_files(str(source))
            review = page.get_by_role("dialog", name="Review your study")
            review.locator('[data-im="geneCatalog"]').select_option("manual")
            review.get_by_role("button", name="Explore study").click()
            expect(page.locator("#atlasTitle")).to_have_text(default_title(source), timeout=45_000)

        def expect_no_publication():
            for key in ("citation", "doi", "pmid", "accession"):
                expect(fact(key)).to_have_count(0)
            expect(overview.get_by_role("link", name="Participant worksheet")).to_have_count(0)
            assert not any(
                "doi.org" in link or "ncbi.nlm.nih.gov" in link
                for link in overview.locator("a").evaluate_all("items => items.map(a => a.href)")
            )
            assert release["citation"] not in overview.inner_text()

        header.click()
        expect(fact("citation")).to_contain_text(release["citation"])
        expect(fact("doi").get_by_role("link")).to_have_attribute("href", release["doi"])
        close.click()

        upload(path)
        page.locator("#arm").select_option(label="Atezolizumab + paclitaxel")
        page.locator("#choosePop").click()
        page.locator("#popList button").filter(has=page.get_by_text("B cell", exact=True)).click()
        page.locator("#mapViews").click()
        view = page.get_by_role("dialog", name="Map views")
        view.get_by_role("button", name="Clear cell types", exact=True).click()
        for label in ("B cell", "CD8 T cell"):
            view.get_by_role("checkbox", name=label, exact=True).check()
        view.get_by_role("button", name="Apply views").click()
        scope = first.obs["arm"] == "Atezolizumab + paclitaxel"
        b_cells = first.obs["cell_type"] == "B cell"
        two_types = first.obs["cell_type"].isin(["B cell", "CD8 T cell"])

        def expect_counts(reference, comparison, filtered=False):
            for visit, label in (("pre", reference), ("post", comparison)):
                ledger = overview.locator(f'[data-overview-visit="{visit}"]')
                selected = (first.obs["visit"] == label) & scope
                expect(ledger.locator('[data-overview="visitName"]')).to_contain_text(label)
                expect(ledger.locator('[data-overview="totalCells"]')).to_contain_text(
                    f"{selected.sum():,}"
                )
                if filtered:
                    expect(ledger.locator('[data-overview="visibleCells"]')).to_contain_text(
                        f"{(selected & two_types).sum():,}"
                    )
                expect(ledger.locator('[data-overview="populationCells"]')).to_contain_text(
                    f"{(selected & b_cells).sum():,}"
                )

        header.click()
        expect(fact("fileName")).to_contain_text(path.name)
        expect(fact("fileCells")).to_contain_text("141,553")
        expect(fact("fileFeatures")).to_have_text("6")
        expect(fact("selectedMatrixFeatures")).to_have_text("6")
        expect(fact("matrix")).to_have_text("X")
        expect(fact("embedding")).to_have_text("X_umap")
        expect(fact("participants")).to_have_count(0)
        expect(fact("participantField")).to_have_count(0)
        expect(fact("visitField")).to_contain_text("visit")
        expect(fact("populationField")).to_contain_text("cell_type")
        expect(fact("arm")).to_contain_text("Atezolizumab + paclitaxel")
        expect(fact("population")).to_contain_text("B cell")
        expect_counts("Pre-treatment", "Follow-up", filtered=True)
        expect_no_publication()
        close.click()

        page.locator("#editStudyFields").click()
        settings = page.get_by_role("dialog", name="Study settings")
        settings.locator('[data-im="baseline"]').select_option("Follow-up")
        settings.locator('[data-im="followup"]').select_option("Pre-treatment")
        settings.get_by_role("button", name="Apply changes").click()
        expect(settings).to_be_hidden(timeout=45_000)
        page.get_by_role("button", name="About this study", exact=True).click()
        expect_counts("Follow-up", "Pre-treatment")
        expect_no_publication()
        close.click()

        upload(annotated)
        header.click()
        expect(fact("fileName")).to_contain_text(annotated.name)
        expect(fact("populationField")).to_contain_text("cell_annotation")
        expect(fact("visitField")).to_contain_text("timepoint")
        expect(fact("armField")).to_contain_text("trial_arm")
        expect(fact("citation")).to_contain_text(release["citation"])
        expect(fact("doi").get_by_role("link")).to_have_attribute("href", release["doi"])
        expect(fact("accession")).to_contain_text(release["accession"])
        close.click()

        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        saved = page.get_by_role("region", name="Saved studies")
        expect(saved.get_by_role("heading", name="Saved studies for this file")).to_be_visible()
        record = saved.locator(".im-saved-study")
        expect(record).to_have_count(1)
        expect(record).to_contain_text(path.name)
        record.get_by_role("button", name="Resume").click()
        expect(page.locator("#atlasTitle")).to_have_text(default_title(path), timeout=45_000)
        header.click()
        expect(fact("fileName")).to_contain_text(path.name)
        expect(fact("visitField")).to_contain_text("visit")
        expect_counts("Follow-up", "Pre-treatment")
        expect_no_publication()


def test_file_that_is_not_hdf5_gets_a_plain_message(browser, tmp_path):
    from playwright.sync_api import expect

    source = tmp_path / "participant_table.h5ad"
    source.write_text("participant,visit\nP1,Pre\n", encoding="utf-8")
    with serve() as (server, _), browser.new_context(reduced_motion="reduce") as context:
        page = context.new_page()
        page.goto(server.origin)
        expect(page.locator("#exampleTag")).to_have_text("Example study")
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(source))
        alert = page.locator("[data-im=error]")
        expect(alert).to_contain_text("This file is not an HDF5 file.", timeout=60_000)
        details = alert.locator("details")
        expect(details.locator("summary")).to_have_text("Technical details")
        assert details.get_attribute("open") is None
        assert "Not an HDF5 file" in details.locator("pre").text_content()
        expect(page.locator("[data-im=pick]")).to_be_visible()
        expect(page.locator("#atlasTitle")).to_have_text("Tumor immune atlas")


def test_pooled_change_states_its_participants_and_opens_participant_analyses(browser):
    from playwright.sync_api import expect

    atlas = files("sctrial.interactive").joinpath("atlas", "data")
    study = json.loads(atlas.joinpath("study.json").read_text("utf-8"))
    with serve() as (server, _), browser.new_context(reduced_motion="reduce") as context:
        page = context.new_page()
        page.goto(server.origin)
        expect(page.locator("#atlasTitle")).to_have_text("Tumor immune atlas")
        arm = page.locator("#arm").input_value()
        groups = {
            g["visit"]: g
            for g in study["groups"]
            if g["arm"] == arm and g["totalParticipants"] is not None
        }
        paired = sum(
            p["pre"]["fraction"] is not None and p["post"]["fraction"] is not None
            for p in groups["pre"]["participantPairs"]
        )
        first, second = (visit["label"] for visit in study["visits"])
        note = page.locator("#evidence [data-ev-pooled]")
        expect(note).to_contain_text("Pooled across cells, in percentage points (pp)")
        expect(note).to_contain_text(
            f"{groups['pre']['totalParticipants']} participants at {first}, "
            f"{groups['post']['totalParticipants']} at {second}, {paired} at both visits."
        )
        expect(page.locator("#evidence .ev-metric").nth(1)).to_contain_text("Change, pooled cells")
        note.get_by_role("button", name="Participant-level estimate").click()
        expect(page.locator("#openParticipants")).to_have_attribute("aria-pressed", "true")
