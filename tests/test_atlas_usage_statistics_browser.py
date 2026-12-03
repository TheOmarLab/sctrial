"""Check the usage statistics of the hosted atlas: only the hosted copy reports, and only fixed values."""

from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

import anndata as ad
import pandas as pd
import pytest
import test_interactive_atlas as atlas
from test_stored_pathway_plots import COLUMNS, RECORDED

from sctrial.interactive._document import build_workspace

chromium_browser = atlas.browser
public_h5ad = atlas.public_h5ad

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "design" / "interactive-mode"
PACKAGE = ROOT / "src" / "sctrial" / "interactive"
HOSTED = "https://www.omar-lab.com/sctrial/atlas/"
SERVICE = "https://gateway.umami.is/api/send"
WEBSITE = "de8aa470-fd28-451e-a955-748a7112b2f4"
NOTICE = (
    "This page records anonymous visit and feature-use counts with Umami, without cookies. "
    "No study data, file name or result is transmitted."
)
FRAME = 'iframe[title="Participant analyses"]'
NO_MINUTES = "document.hasFocus = () => false"
LISTEN = (
    "window.announced = [];"
    "document.addEventListener('sctrial:activity', event => window.announced.push(event.detail.action));"
)


def hosted_builder():
    spec = importlib.util.spec_from_file_location(
        "build_hosted_atlas", DESIGN / "build_hosted_atlas.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def statistics_page(footer=True):
    """A page that holds only the usage statistics script, under a title that must never be sent."""
    script = (DESIGN / "hosted-usage-statistics.js").read_text(encoding="utf-8")
    return (
        "<!doctype html><title>GSE169246 trial of a named sponsor</title>"
        + ('<footer class="site-footer"></footer>' if footer else "")
        + "<script>"
        + script
        + "</script>"
    )


def host(context, body, address=HOSTED, answer=None):
    """Serve ``body`` at ``address``; record the requests to the statistics service and to any other host."""
    sent, elsewhere = [], []

    def service(route):
        request = route.request
        if request.method == "OPTIONS":
            route.fulfill(
                status=204,
                headers={
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Headers": "*",
                    "Access-Control-Allow-Methods": "POST, OPTIONS",
                },
            )
            return
        sent.append({"headers": request.headers, "body": json.loads(request.post_data)})
        status, reply = (
            answer(len(sent))
            if answer
            else (200, {"cache": f"token-{len(sent)}", "sessionId": "s", "visitId": "v"})
        )
        route.fulfill(
            status=status,
            content_type="application/json",
            headers={"Access-Control-Allow-Origin": "*"},
            body=json.dumps(reply),
        )

    def other(route):
        elsewhere.append(route.request.url)
        route.abort()

    context.route(re.compile(r"^https?://"), other)
    context.route(SERVICE, service)
    context.route(
        lambda url: url.split("#")[0].split("?")[0] == address,
        lambda route: route.fulfill(status=200, content_type="text/html; charset=utf-8", body=body),
    )
    return sent, elsewhere


def until(page, condition, seconds=20):
    for _ in range(int(seconds * 20)):
        if condition():
            return
        page.wait_for_timeout(50)
    raise AssertionError("The expected state was not reached.")


def names(sent):
    return [item["body"]["payload"].get("name") for item in sent]


def visit_of(page):
    language, screen = page.evaluate("[navigator.language, screen.width + 'x' + screen.height]")
    return {
        "website": WEBSITE,
        "hostname": "www.omar-lab.com",
        "url": "/sctrial/atlas/",
        "title": "sctrial cell atlas",
        "language": language,
        "screen": screen,
        "referrer": "",
    }


def announce(page, *actions):
    page.evaluate(
        """actions => { for (const action of actions)
            document.dispatchEvent(new CustomEvent('sctrial:activity', { detail: { action } })); }""",
        list(actions),
    )


def open_h5ad(page, path):
    from playwright.sync_api import expect

    page.get_by_role("button", name="Open H5AD").click()
    page.get_by_label("Choose an H5AD file").set_input_files(str(path))
    review = page.get_by_role("dialog", name="Review your study")
    review.locator('[data-im="geneCatalog"]').select_option("manual")
    review.locator('[data-im="signalOptions"] summary').click()
    review.get_by_label("Find a gene", exact=True).fill("NKG7")
    review.get_by_role("button", name="Add gene").click()
    review.get_by_role("button", name="Explore study").click()
    expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=120_000)


def test_only_the_hosted_copy_contains_the_usage_statistics():
    builder = hosted_builder()
    standalone = builder.STANDALONE.read_bytes()
    hosted = builder.build_hosted_atlas()
    script = builder.STATISTICS.read_bytes()
    assert hosted.count(SERVICE.encode()) == 1 and hosted.count(WEBSITE.encode()) == 1
    # The hosted copy is the standalone with its canonical address and the script, and nothing else.
    restored = hosted.replace(builder.CANONICAL.encode(), b"").replace(
        b"<script>\n" + script + b"</script>\n", b""
    )
    assert restored == standalone
    for name, content in [("standalone", standalone), ("worksheet", build_workspace())] + [
        (str(path.relative_to(ROOT)), path.read_bytes())
        for path in sorted(PACKAGE.rglob("*"))
        if path.suffix in {".js", ".html", ".css", ".py", ".json"}
    ]:
        assert b"umami" not in content.lower(), name
        assert WEBSITE.encode() not in content, name


def test_every_download_and_completed_gsea_run_is_announced_in_the_source():
    """The tests of a GSEA run and of its table need a complete study file; this one always runs."""
    source = {
        path.name: path.read_text(encoding="utf-8") for path in (PACKAGE / "atlas").glob("*.js")
    }
    sites = {
        "app.js": "    link.click();\n    link.remove();\n    announce('export');\n",
        "gsea-view.js": "  a.click();\n  announce('export');\n",
        "feature-library.js": "  a.click();\n  announce('export');\n",
        "importer.js": "              link.click();\n              announce('export');\n",
    }
    for name, site in sites.items():
        assert source[name].count(site) == 1, name
    downloads = sum(text.count(".download =") for text in source.values())
    assert (
        downloads == sum(text.count("announce('export')") for text in source.values()) == len(sites)
    )
    assert (
        source["gsea-view.js"].count(
            "        await onComplete(snapshotRecord);\n        announce('gsea-run');\n"
        )
        == 1
    )
    worksheet = (PACKAGE / "assets" / "studio.js").read_text(encoding="utf-8")
    assert (
        worksheet.count(
            "    a.click();\n    a.remove();\n    if (embedded) atlasHost.announce?.('export');\n"
        )
        == 1
    )


def test_usage_statistics_send_fixed_values_and_return_the_token_of_the_visit(chromium_browser):
    from playwright.sync_api import expect

    with chromium_browser.new_context() as context:
        sent, elsewhere = host(context, statistics_page())
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.add_init_script(NO_MINUTES)
        page.goto(HOSTED + "?study=GSE169246#open")
        until(page, lambda: len(sent) == 1)
        visit = visit_of(page)
        assert sent[0]["body"] == {"type": "event", "payload": visit}
        expect(page.locator(".site-footer small")).to_have_text(NOTICE)
        announce(page, "h5ad-opened", "h5ad-opened", "GSE169246", "export", "active", "export")
        page.evaluate(
            "document.dispatchEvent(new CustomEvent('sctrial:activity')); document.title = 'Another study'"
        )
        announce(page, "gsea-run")
        until(page, lambda: len(sent) == 4)
        page.wait_for_timeout(300)
        # Each listed action once; an unlisted name, a repeated action and an event without a name are not sent.
        assert [item["body"] for item in sent[1:]] == [
            {"type": "event", "payload": {**visit, "name": name}}
            for name in ("h5ad-opened", "export", "gsea-run")
        ]
        tokens = [item["headers"].get("x-umami-cache") for item in sent]
        assert tokens == [None, "token-1", "token-2", "token-3"]
        for item in sent:
            headers = item["headers"]
            assert headers["x-umami-website-id"] == WEBSITE
            assert headers["x-umami-hostname"] == "www.omar-lab.com"
            assert headers["content-type"] == "application/json"
            assert "cookie" not in headers and "referer" not in headers
        assert "GSE169246" not in json.dumps(sent) and "Another study" not in json.dumps(sent)
        assert elsewhere == [] and not errors


def test_usage_statistics_name_the_referring_site_without_its_path(chromium_browser):
    with chromium_browser.new_context() as context:
        sent, _ = host(context, statistics_page())
        link = f'<meta name="referrer" content="unsafe-url"><a href="{HOSTED}">atlas</a>'
        for address in (
            "https://www.omar-lab.com/sctrial/quickstart.html?query=private#section",
            "https://intranet.example.org/trials/protocol-17?patient=4",
        ):
            context.route(
                lambda url, page=address.split("?")[0]: url.startswith(page),
                lambda route: route.fulfill(status=200, content_type="text/html", body=link),
            )
        page = context.new_page()
        page.goto("https://www.omar-lab.com/sctrial/quickstart.html?query=private#section")
        page.get_by_role("link", name="atlas").click()
        until(page, lambda: len(sent) == 1)
        page.goto("https://intranet.example.org/trials/protocol-17?patient=4")
        page.get_by_role("link", name="atlas").click()
        until(page, lambda: len(sent) == 2)
        assert [item["body"]["payload"]["referrer"] for item in sent] == [
            "/sctrial/quickstart.html",
            "https://intranet.example.org/",
        ]
        assert "protocol-17" not in json.dumps(sent) and "private" not in json.dumps(sent)


def test_usage_statistics_count_the_minutes_in_view_up_to_a_limit(chromium_browser):
    with chromium_browser.new_context() as context:
        sent, _ = host(context, statistics_page())
        page = context.new_page()
        page.clock.install()
        page.goto(HOSTED)
        until(page, lambda: len(sent) == 1)
        page.clock.run_for(3 * 60_000 + 20_000)
        until(page, lambda: len(sent) == 4)
        assert names(sent) == [None, "active", "active", "active"]
        # A page that is not in focus is not in use.
        page.evaluate("document.hasFocus = () => false")
        page.clock.run_for(10 * 60_000)
        page.wait_for_timeout(300)
        assert len(sent) == 4
        page.evaluate("delete document.hasFocus")
        page.clock.run_for(200 * 60_000)
        until(page, lambda: len(sent) == 181)
        page.clock.run_for(30 * 60_000)
        page.wait_for_timeout(300)
        assert names(sent) == [None] + ["active"] * 180


def test_usage_statistics_do_not_count_a_gap_between_two_checks(chromium_browser):
    with chromium_browser.new_context() as context:
        sent, _ = host(context, statistics_page())
        page = context.new_page()
        page.clock.install()
        page.goto(HOSTED)
        until(page, lambda: len(sent) == 1)
        # A computer that slept for ten minutes: one check fires after the gap.
        page.clock.fast_forward(10 * 60_000)
        page.clock.run_for(45_000)
        page.wait_for_timeout(300)
        assert names(sent) == [None]
        page.clock.run_for(10_000)
        until(page, lambda: len(sent) == 2)
        assert names(sent) == [None, "active"]


@pytest.mark.parametrize(
    "case",
    [
        "another host",
        "another page of the host",
        "without encryption",
        "without the footer",
        "do not track",
        "do not track, earlier form",
        "global privacy control",
        "excluded browser",
        "opened from disk",
    ],
)
def test_usage_statistics_send_nothing_elsewhere_or_when_declined(chromium_browser, tmp_path, case):
    address = {
        "another host": "https://example.org/sctrial/atlas/",
        "another page of the host": "https://www.omar-lab.com/atlas/",
        "without encryption": "http://www.omar-lab.com/sctrial/atlas/",
    }.get(case, HOSTED)
    setting = {
        "do not track": "Object.defineProperty(Navigator.prototype, 'doNotTrack', { get: () => '1' })",
        "do not track, earlier form": "window.doNotTrack = 'yes'",
        "global privacy control": "Object.defineProperty(Navigator.prototype, 'globalPrivacyControl', { get: () => true })",
        "excluded browser": "localStorage.setItem('umami.disabled', '1')",
    }.get(case)
    body = statistics_page(footer=case != "without the footer")
    with chromium_browser.new_context() as context:
        sent, elsewhere = host(context, body, address)
        page = context.new_page()
        if setting:
            page.add_init_script(setting)
        if case == "opened from disk":
            saved = tmp_path / "atlas.html"
            saved.write_text(body, encoding="utf-8")
            address = saved.as_uri()
        page.goto(address)
        announce(page, "h5ad-opened", "export")
        page.wait_for_timeout(700)
        assert sent == [] and elsewhere == []
        assert page.locator("small").count() == 0


def test_usage_statistics_continue_after_a_single_failed_request(chromium_browser):
    answer = lambda n: (500, {}) if n in (2, 4) else (200, {"cache": f"token-{n}"})  # noqa: E731
    with chromium_browser.new_context() as context:
        sent, _ = host(context, statistics_page(), answer=answer)
        page = context.new_page()
        page.add_init_script(NO_MINUTES)
        page.goto(HOSTED)
        announce(page, "h5ad-opened", "export", "gsea-run", "csv-opened")
        until(page, lambda: len(sent) == 5)
        assert names(sent) == [None, "h5ad-opened", "export", "gsea-run", "csv-opened"]


@pytest.mark.parametrize("reply", ["failed", "disabled"])
def test_usage_statistics_stop_when_the_service_fails_or_asks_to_stop(chromium_browser, reply):
    answer = (lambda n: (500, {})) if reply == "failed" else (lambda n: (200, {"disabled": True}))
    with chromium_browser.new_context() as context:
        sent, _ = host(context, statistics_page(), answer=answer)
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.add_init_script(NO_MINUTES)
        page.goto(HOSTED)
        announce(page, "h5ad-opened", "export", "gsea-run")
        page.wait_for_timeout(900)
        assert len(sent) == (2 if reply == "failed" else 1)
        assert not errors


def test_hosted_atlas_reports_use_without_study_content(chromium_browser, public_h5ad):
    from playwright.sync_api import expect

    path, _ = public_h5ad
    with chromium_browser.new_context(reduced_motion="reduce") as context:
        sent, elsewhere = host(context, hosted_builder().build_hosted_atlas())
        page = context.new_page()
        page.add_init_script(NO_MINUTES)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(HOSTED)
        expect(page.locator("#atlasTitle")).to_have_text("Tumor immune atlas", timeout=60_000)
        expect(page.locator('link[rel="canonical"]')).to_have_attribute("href", HOSTED)
        expect(page.locator(".site-footer")).to_contain_text(NOTICE)
        open_h5ad(page, path)
        page.get_by_role("button", name="Gene expression", exact=True).click()
        page.get_by_role("button", name="Pathways", exact=True).click()
        page.get_by_role("button", name="Participants", exact=True).click()
        expect(
            page.frame_locator(FRAME).get_by_role("button", name="Open participant CSV")
        ).to_be_visible()
        expected = [
            None,
            "h5ad-opened",
            "expression-opened",
            "pathways-opened",
            "participants-opened",
        ]
        until(page, lambda: len(sent) == len(expected))
        visit = visit_of(page)
        assert [item["body"] for item in sent] == [
            {"type": "event", "payload": {**visit, **({"name": name} if name else {})}}
            for name in expected
        ]
        assert page.title() == "sctrial · " + atlas.default_title(path)
        text = json.dumps(sent)
        for word in (path.stem, atlas.default_title(path), "NKG7", "B cell", "Atezolizumab"):
            assert word not in text, word
        assert elsewhere == [] and not errors


def test_atlas_announces_completed_actions_and_sends_nothing(
    chromium_browser, public_h5ad, tmp_path
):
    from playwright.sync_api import expect

    path, _ = public_h5ad
    csv = tmp_path / "Trial.csv"
    csv.write_text(
        "participant,arm,visit,population,cells,gene:ACTB,pathway:My pathway,module:Score\n"
        "P1,A,Baseline,T,12,0.4,1,0\nP1,A,Post,T,80,2.1,3,2\n"
        "P2,A,Baseline,T,101,10,1,1\nP2,A,Post,T,30,4,5,5\n"
        "P3,B,Baseline,T,12,2,1,1\nP3,B,Post,T,50,1,2,2\n"
        "P4,B,Baseline,T,14,3,1,1\nP4,B,Post,T,11,0.5,3,2\n",
        encoding="utf-8",
    )
    announced = lambda: page.evaluate("window.announced")  # noqa: E731
    with (
        atlas.serve() as (server, _),
        chromium_browser.new_context(reduced_motion="reduce") as context,
    ):
        origins = []
        context.on("request", lambda request: origins.append(urlsplit(request.url).netloc))
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.add_init_script(LISTEN)
        page.goto(server.origin)
        expect(page.locator("#atlasTitle")).to_have_text("Tumor immune atlas", timeout=60_000)
        # Showing the built-in example is not an action of the visitor.
        assert announced() == []
        open_h5ad(page, path)
        page.get_by_role("button", name="Gene expression", exact=True).click()
        page.get_by_role("button", name="Pathways", exact=True).click()
        page.get_by_role("button", name="Populations", exact=True).click()
        assert announced() == ["h5ad-opened", "expression-opened", "pathways-opened"]
        expect(page.locator("#sessionSaveStatus")).to_have_attribute(
            "data-session-state", "saved", timeout=120_000
        )

        page.reload()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=120_000)
        expect(page.locator("#instrument")).to_have_attribute("aria-busy", "false", timeout=120_000)
        # A study restored after a reload is reported as reopened, not as opened again.
        assert announced() == ["study-reopened"]

        page.get_by_role("button", name="Participants", exact=True).click()
        frame = page.frame_locator(FRAME)
        frame.get_by_role("button", name="Open participant CSV").click()
        frame.locator("input[type=file]").first.set_input_files(str(csv))
        until(page, lambda: announced()[1:] == ["participants-opened", "csv-opened"], 60)
        frame = page.frame_locator(FRAME)
        expect(frame.locator("#studyName")).to_be_visible(timeout=60_000)
        frame.get_by_role("menubar").get_by_role("menuitem", name="File", exact=True).click()
        frame.get_by_role("menu", name="File", exact=True).get_by_role(
            "menuitem", name="Export results…", exact=True
        ).click()
        with page.expect_download() as downloaded:
            frame.locator("#resFile").click()
        downloaded.value.delete()
        assert announced() == ["study-reopened", "participants-opened", "csv-opened", "export"]
        assert set(origins) <= {server.host_header, ""}
        assert not errors


def test_opening_stored_gsea_results_is_announced(chromium_browser, public_h5ad, tmp_path):

    source, _ = public_h5ad
    study = ad.read_h5ad(source)
    study.uns["enrichment"] = {
        "scope": {"cell_type": "CD8 T cell", "baseline": "Pre", "followup": "Post"},
        "res2d": pd.DataFrame(RECORDED, columns=COLUMNS),
    }
    path = tmp_path / "recorded_pathways.h5ad"
    study.write_h5ad(path)
    with (
        atlas.serve() as (server, _),
        chromium_browser.new_context(reduced_motion="reduce") as context,
    ):
        page = context.new_page()
        page.add_init_script(LISTEN)
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        review = page.get_by_role("dialog", name="Review your study")
        review.get_by_role("button", name=re.compile("stored GSEA results")).click()
        until(page, lambda: page.evaluate("window.announced") == ["stored-gsea-opened"], 60)


def test_a_gsea_run_and_its_exported_table_are_announced(chromium_browser):
    """Use every observation of the complete GSE116256 H5AD."""
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_AML_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_AML_H5AD to the complete GSE116256 study.")
    path = Path(filename)
    with (
        atlas.serve() as (server, _),
        chromium_browser.new_context(reduced_motion="reduce") as context,
    ):
        page = context.new_page()
        page.add_init_script(LISTEN)
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        setup = page.get_by_role("dialog", name="Review your study")
        setup.locator("[data-im=geneCatalog]").select_option("manual")
        setup.locator("[data-im=catalog]").select_option("reactome")
        setup.locator("[data-im=advanced]").evaluate("el => el.open = true")
        setup.locator("[data-im=arm]").select_option("disease_group")
        setup.locator("[data-im=signalOptions]").evaluate("el => el.open = true")
        setup.get_by_label("Find a gene", exact=True).fill("CD3D")
        setup.get_by_role("button", name="Add gene").click()
        setup.get_by_role("button", name="Explore study").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=300_000)
        page.get_by_role("button", name="Pathways", exact=True).click()
        page.locator("#openGsea").click()
        dialog = page.get_by_role("dialog", name="Gene set enrichment")
        dialog.locator("[data-gs=settings]").evaluate("el => el.open = true")
        dialog.locator("[data-gs=permutations]").fill("64")
        dialog.locator("[data-gs=run]").click()
        expect(dialog.locator("[data-gs=result]")).to_be_visible(timeout=900_000)
        assert page.evaluate("window.announced") == ["h5ad-opened", "pathways-opened", "gsea-run"]
        with page.expect_download() as downloaded:
            dialog.locator("[data-gs=export]").click()
        downloaded.value.delete()
        assert page.evaluate("window.announced")[-1] == "export"


def test_loading_panel_covers_the_stage_until_the_first_study_is_shown(chromium_browser):
    from playwright.sync_api import expect

    with (
        atlas.serve() as (server, _),
        chromium_browser.new_context(reduced_motion="reduce") as context,
    ):
        page = context.new_page()
        held = []
        page.route(re.compile(r"/data/map\.bin$"), lambda route: held.append(route))
        page.goto(server.origin)
        until(page, lambda: len(held) == 1)
        panel = page.locator("#stageLoading")
        expect(panel.locator("> div")).to_be_visible()
        expect(panel).to_have_text(re.compile(r"Loading the atlas\s+Preparing the cell map…"))
        # The unfinished controls are laid out but not shown.
        expect(page.locator("#atlasControls")).to_be_hidden()
        expect(page.locator(".study-footer")).to_be_hidden()
        assert page.locator("#atlasControls").bounding_box()["height"] > 200
        held[0].continue_()
        expect(page.locator("#atlasTitle")).to_have_text("Tumor immune atlas", timeout=60_000)
        expect(panel.locator("> div")).to_be_hidden()
        expect(page.locator("#atlasControls")).to_be_visible()
        expect(page.locator("#instrument")).to_have_attribute("aria-busy", "false")


def test_loading_panel_names_the_restore_of_a_saved_study(chromium_browser, public_h5ad):
    from playwright.sync_api import expect

    path, _ = public_h5ad
    record = (
        "window.shown = [];"
        "new MutationObserver(() => { const body = document.body, title = document.getElementById('stageLoadingTitle');"
        " if (body && title && body.classList.contains('restoring-study')) window.shown.push("
        "title.textContent + ' | ' + document.getElementById('stageLoadingDetail').textContent"
        " + ' | ' + getComputedStyle(document.getElementById('atlasControls')).visibility); })"
        ".observe(document, { subtree: true, childList: true, attributes: true, characterData: true });"
    )
    with (
        atlas.serve() as (server, _),
        chromium_browser.new_context(reduced_motion="reduce") as context,
    ):
        page = context.new_page()
        page.goto(server.origin)
        open_h5ad(page, path)
        expect(page.locator("#sessionSaveStatus")).to_have_attribute(
            "data-session-state", "saved", timeout=120_000
        )
        page.add_init_script(record)
        page.reload()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=120_000)
        expect(page.locator("#instrument")).to_have_attribute("aria-busy", "false", timeout=120_000)
        shown = page.evaluate("[...new Set(window.shown)]")
        assert "Restoring your saved study | Reading the saved file… | hidden" in shown
        assert "Restoring your saved study | Restoring your plot selections… | hidden" in shown
        expect(page.locator("#stageLoading > div")).to_be_hidden()
        expect(page.locator("#atlasControls")).to_be_visible()
