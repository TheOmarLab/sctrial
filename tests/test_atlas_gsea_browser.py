"""The released public composition atlas requires a source H5AD for molecular analysis."""

from urllib.parse import urlsplit

import test_interactive_atlas as atlas

chromium_browser = atlas.browser


def test_public_molecular_actions_request_a_source_h5ad(chromium_browser):
    from playwright.sync_api import expect

    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        paths = []
        page = ctx.new_page()
        ctx.on("request", lambda req: paths.append(urlsplit(req.url).path))
        page.goto(server.origin)
        expect(page.locator("#atlasTitle")).to_have_text("Tumor immune atlas")
        # Opening a source file is optional until a molecular action is requested.
        entry = page.locator("#openGsea")
        expect(entry).to_be_attached()
        dialog = page.get_by_role("dialog", name="Open an H5AD")

        def dismiss_file_picker():
            expect(dialog.get_by_label("Choose an H5AD file")).to_be_attached()
            dialog.press("Escape")
            expect(dialog).to_be_hidden()

        expect(entry).to_be_hidden()
        page.get_by_role("button", name="Gene expression", exact=True).click()
        dismiss_file_picker()
        expect(entry).to_be_hidden()
        pathways = page.get_by_role("button", name="Pathways", exact=True)
        pathways.click()
        dismiss_file_picker()
        expect(pathways).to_have_attribute("aria-pressed", "true")
        expect(entry).to_be_visible()
        entry.click()
        dismiss_file_picker()
        expect(entry).to_be_visible()
        page.get_by_role("button", name="Populations", exact=True).click()
        expect(entry).to_be_hidden()
        assert not any(
            p.endswith(("tnbc-paired-rankings.json.gz", "tnbc-hallmark-swaps.json.gz"))
            for p in paths
        )
