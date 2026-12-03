"""Check the layout of the panel inspector and of the page footer in the browser."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlsplit

import test_interactive_atlas as atlas

chromium_browser = atlas.browser
public_h5ad = atlas.public_h5ad


def test_panel_count_and_reference_fraction_are_separate_texts(chromium_browser, public_h5ad):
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
        settings = page.get_by_role("dialog", name="Review your study")
        # Without an arm mapping the released arm column is an ordinary study field.
        settings.locator('[data-im="advanced"]').evaluate("node => node.open = true")
        settings.locator('[data-im="arm"]').select_option("")
        settings.get_by_role("button", name="Explore study").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=120_000)
        page.locator("#choosePop").click()
        page.locator("#popList button").filter(
            has=page.get_by_text("CD8 T cell", exact=True)
        ).click()
        page.locator("#contrastSide").click()
        page.locator("#contrastSplit").select_option("obs")
        inspector = page.locator('[data-pe="inspector"]')
        rows = inspector.locator(".pe-chart-row")
        expect(rows).to_have_count(2, timeout=60_000)
        for width in (1280, 390):
            page.set_viewport_size({"width": width, "height": 900})
            for row in rows.all():
                count = row.locator(".ev-denominator")
                reference = row.locator('[data-pe="reference"]')
                expect(count).to_have_text(re.compile(r"^[\d,]+ of [\d,]+ captured cells$"))
                expect(reference).to_have_text(re.compile(r" · [\d.]+%$"))
                # Read aloud or copied, the two statements are separate lines.
                assert row.inner_text().endswith(
                    count.inner_text() + "\n" + reference.inner_text()
                ), row.inner_text()
                first, second = count.bounding_box(), reference.bounding_box()
                on_one_line = abs(first["y"] - second["y"]) < first["height"]
                if on_one_line:
                    assert second["x"] >= first["x"] + first["width"] + 8, (first, second)
                else:
                    assert second["y"] >= first["y"] + first["height"] - 1, (first, second)
        assert not errors


def test_page_footer_links_project_resources_and_states_the_copyright(chromium_browser):
    from playwright.sync_api import expect

    root = Path(__file__).parents[1]
    project = root.joinpath("pyproject.toml").read_text("utf-8")
    address = {
        name: re.search(rf'^{name} = "([^"]+)"$', project, flags=re.MULTILINE)[1]
        for name in ("Documentation", "Repository", "Issues")
    }
    citation = root.joinpath("CITATION.cff").read_text("utf-8")
    doi = re.search(r'^\s*doi: "?([^"\s]+)"?$', citation, flags=re.MULTILINE)[1]
    # The footer repeats addresses that the project states once elsewhere.
    links = {
        "Documentation": address["Documentation"],
        "GitHub": address["Repository"],
        "Preprint": "https://doi.org/" + doi,
        "Report an issue": address["Issues"],
    }
    with atlas.serve() as (server, _), chromium_browser.new_context() as ctx:
        origins = set()
        ctx.on("request", lambda request: origins.add(urlsplit(request.url).netloc))
        page = ctx.new_page()
        page.goto(server.origin)
        expect(page.locator("#atlasTitle")).to_have_text("Tumor immune atlas")
        footer = page.get_by_role("contentinfo")
        expect(footer).to_contain_text("© 2026 Omar Lab, Cedars-Sinai Medical Center")
        expect(footer.get_by_role("link")).to_have_count(len(links))
        for name, target in links.items():
            # A study that is open in this tab stays open when a resource is followed.
            link = footer.get_by_role("link", name=name + " (opens in a new tab)", exact=True)
            expect(link).to_have_attribute("href", target)
            expect(link).to_have_attribute("target", "_blank")
            expect(link).to_have_attribute("rel", "noopener")
            assert link.bounding_box()["height"] >= 24
        for width in (1280, 390):
            page.set_viewport_size({"width": width, "height": 900})
            footer.scroll_into_view_if_needed()
            assert page.evaluate(
                "document.documentElement.scrollWidth <= document.documentElement.clientWidth"
            )
        page.set_viewport_size({"width": 1280, "height": 900})
        expand = page.locator("#focus")
        expand.click()
        expect(footer).to_be_hidden()
        expand.click()
        expect(footer).to_be_visible()
        # Opening the page asks for nothing outside its own origin.
        assert origins == {urlsplit(server.origin).netloc}
