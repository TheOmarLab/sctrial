"""Exercise two-of-N participant contrasts and responsive dialog controls on GSE169246."""

import csv
import os
from pathlib import Path

import h5py
import pytest
import test_interactive_atlas as atlas
from test_atlas_participant_analyses_browser import participant_means

from sctrial.interactive._fit import fit_scores
from sctrial.interactive._study import read_elem

chromium_browser = atlas.browser


def test_choose_two_biopsy_sites_across_worksheet_views(chromium_browser):
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_TNBC_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_TNBC_H5AD to the complete native GSE169246 file.")
    path = Path(filename)
    population, gene = "CD8 T cell", "NKG7"
    with h5py.File(path) as handle:
        sites = read_elem(handle["obs"])[["participant_id", "biopsy_site"]].drop_duplicates()
    summary = participant_means(path, [gene], population).rename(columns={gene: "outcome"})
    summary["arm"] = summary["participant"].map(sites.set_index("participant_id").biopsy_site)
    model = {
        "studyId": "reference",
        "features": [{"id": "outcome", "label": gene}],
        "participants": summary[["participant", "arm"]].drop_duplicates().to_dict("records"),
        "populations": [population],
        "visits": ["Pre", "Post"],
        "unit": "stored log1p expression",
    }
    with atlas.serve() as (server, _), chromium_browser.new_context() as context:
        context.add_init_script("""(() => {
          // Count actual model calls, including work started during restoration.
          window.fitCalls = 0;
          Object.defineProperty(window, 'sctrialParticipantWorksheet', {
            configurable: true,
            set(api) {
              Object.defineProperty(window, 'sctrialParticipantWorksheet', {value: {...api,
                mount(study, options) {
                  const fit = options.fit;
                  if (fit) options = {...options, fit(...args) { window.fitCalls++; return fit(...args); }};
                  return api.mount(study, options);
                }
              }});
            }
          });
        })()""")
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        settings = page.get_by_role("dialog", name="Review your study")
        settings.get_by_text("Study design and matrix", exact=True).click()
        settings.locator("[data-im=arm]").select_option("biopsy_site")
        settings.locator("[data-im=geneCatalog]").select_option("manual")
        settings.locator("[data-im=signalOptions]").evaluate("element => element.open = true")
        settings.get_by_label("Find a gene", exact=True).fill(gene)
        settings.get_by_role("button", name="Add gene").click()
        settings.get_by_role("button", name="Explore study").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=120_000)
        page.get_by_role("button", name="Participants", exact=True).click()
        frame = page.frame_locator('iframe[title="Participant analyses"]')
        expect(frame.locator("#worksheetView")).to_be_visible(timeout=120_000)

        for width, arm, reference in ((1280, "lymph_node", "breast"), (390, "liver", "lymph_node")):
            page.set_viewport_size({"width": width, "height": 720})
            frame.locator(".worksheet-controls").get_by_role(
                "button", name="Configure comparison"
            ).click()
            dialog = frame.get_by_role("dialog", name="Configure comparison")
            dialog.get_by_label("Study design", exact=True).select_option("did")
            dialog.get_by_label("Comparison group", exact=True).select_option(arm)
            dialog.get_by_label("Reference group", exact=True).select_option(reference)
            dialog.get_by_label("Reference visit", exact=True).select_option("Pre")
            dialog.get_by_label("Comparison visit", exact=True).select_option("Post")
            dialog.get_by_label("Cell population", exact=True).select_option(population)
            dialog.get_by_label("Outcome", exact=True).select_option(label=gene)
            dialog.get_by_role("button", name="Apply changes").click()
            frame.locator("#worksheetView").select_option("comparison")
            expect(frame.locator("#effectPlot .sce-ci")).to_be_visible()
            labels = frame.locator(".sce-arm-label").all_text_contents()
            assert labels == [arm, reference]
            if width == 1280:
                frame.locator("#pinButton").click()
            frame.get_by_role("button", name="Export", exact=True).click()
            with page.expect_download() as event:
                frame.locator("#resFile").click()
            row = next(csv.DictReader(event.value.path().read_text().splitlines()))
            request = {
                "design": "did",
                "arm": arm,
                "reference": reference,
                "baseline": "Pre",
                "visit": "Post",
                "population": population,
            }
            fitted = fit_scores(model, summary, request)["rows"][0]
            assert row["first_group"] == arm and row["second_group"] == reference
            assert float(row["estimate"]) == pytest.approx(fitted["estimate"], rel=2e-6)
            assert int(row["n"]) == fitted["n"]
            frame.get_by_role("combobox", name="Result figure").select_option("trajectory")
            legend = frame.locator("#plot .cc-legend")
            expect(legend).to_contain_text("Mean at each visit")
            assert legend.evaluate("el => parseFloat(getComputedStyle(el).fontSize)") >= 13
        get_saved = "node => window.sctrialParticipantWorksheet.checkpoint()"
        before = frame.locator("#worksheetView").evaluate(get_saved)
        assert len(before["fits"]) >= 2
        assert len(before["pins"]["pins"]) == 1
        assert frame.locator("#worksheetView").evaluate("node => window.fitCalls") >= 2
        expect(page.locator("#sessionSaveStatus")).to_have_attribute(
            "data-session-state", "saved", timeout=120_000
        )
        page.reload()
        expect(frame.locator("#worksheetView")).to_have_value("trajectory", timeout=120_000)
        expect(frame.locator("#plot .cc-legend")).to_contain_text(reference)
        after = frame.locator("#worksheetView").evaluate(get_saved)
        assert [result["rows"] for _, result in after["fits"]] == [
            result["rows"] for _, result in before["fits"]
        ]
        assert after["workbook"] == before["workbook"] and after["pins"] == before["pins"]
        assert frame.locator("#worksheetView").evaluate("node => window.fitCalls") == 0
        assert not errors


def test_hosted_worksheet_follows_same_origin_redirect_and_retries(chromium_browser, monkeypatch):
    from playwright.sync_api import expect

    from sctrial.interactive._server import WorkspaceHandler

    original_get = WorkspaceHandler.do_GET
    serve_worksheet = False

    def get_canonical_route(self):
        if self.path == "/workspace.html":
            self.send_response(307)
            self.send_header("Location", "/workspace")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path == "/workspace":
            # Some hosts return the atlas shell for a missing or unauthenticated route.
            document = self.server.workbook if serve_worksheet else self.server.document
            self._send(200, document, "text/html; charset=utf-8")
        else:
            original_get(self)

    monkeypatch.setattr(WorkspaceHandler, "do_GET", get_canonical_route)
    with atlas.serve() as (server, requests), chromium_browser.new_context() as context:
        page = context.new_page()
        page.goto(server.origin)
        page.get_by_role("button", name="Participants", exact=True).click()
        expect(page.locator("#participantStatus")).to_contain_text(
            "did not return the participant worksheet"
        )
        serve_worksheet = True
        page.locator("#participantRetry").click()
        frame = page.frame_locator('iframe[title="Participant analyses"]')
        frame.get_by_role("button", name="Open participant CSV").click()
        expect(frame.get_by_role("dialog", name="Open study")).to_be_visible()
        assert requests.count(("GET", "/workspace.html", 307)) == 2
        assert requests.count(("GET", "/workspace", 200)) == 2
