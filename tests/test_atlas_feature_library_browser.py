"""Check pathway selection across expression collections and original GSEApy tables."""

import json

import anndata as ad
import pandas as pd
import test_interactive_atlas as atlas
from test_stored_pathway_plots import COLUMNS, RECORDED

chromium_browser = atlas.browser
public_h5ad = atlas.public_h5ad


def choose_library_result(page, run_id, term_id, label):
    """Use the named library group and verify the exact result, including its run ID."""
    from playwright.sync_api import expect

    title = page.locator("#resultSet option").evaluate_all(
        "(options, id) => options.find(o => o.value === id).label", run_id
    )
    page.locator("#browseFeatures").click()
    library = page.get_by_role("dialog", name="Gene-set library")
    library.get_by_role("searchbox").fill(label)
    group = library.get_by_role("group", name=title, exact=True)
    expect(group.get_by_role("heading", name=title, exact=True)).to_have_count(1)
    button = group.get_by_role("button", name=label, exact=True)
    expect(button).to_have_accessible_description(title)
    expect(button).to_have_text(label)
    assert button.evaluate(
        "b => b.clientWidth >= b.parentElement.clientWidth - 2 && b.scrollWidth <= b.clientWidth + 1"
    )
    button.click()
    expect(library).to_be_hidden()
    expect(page.locator("#resultSet")).to_have_value(run_id)
    expect(page.locator("#resultTerm")).to_have_value(
        json.dumps(["gsea", run_id, term_id], separators=(",", ":"))
    )


def test_library_search_paging_and_same_term_in_native_results(
    chromium_browser, public_h5ad, tmp_path
):
    from playwright.sync_api import expect

    source, _ = public_h5ad
    study = ad.read_h5ad(source)
    study.uns["enrichment"] = {
        "scope": {"cell_type": "CD8 T cell", "baseline": "Pre", "followup": "Post"},
        "res2d": pd.DataFrame(RECORDED, columns=COLUMNS),
    }
    path = tmp_path / "gse169246_with_recorded_enrichment.h5ad"
    study.write_h5ad(path)
    with (
        atlas.serve() as (server, _),
        chromium_browser.new_context(viewport={"width": 390, "height": 844}) as ctx,
    ):
        page = ctx.new_page()
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        page.locator("[data-im=geneCatalog]").select_option("manual")
        page.locator("[data-im=catalog]").select_option("Hs:h.all")
        page.locator("[data-im=build]").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=60_000)
        # A count of one is stated in the singular, for genes and for pathway entries.
        page.locator("[data-layer=expression]").click()
        page.get_by_role("button", name="Find any gene").click()
        measured = page.get_by_role("dialog", name="Measured genes")
        gene_count = measured.locator(".library-info span").first
        measured.get_by_role("searchbox").fill("GZMB")
        expect(measured.locator(".library-result")).to_have_count(1)
        expect(gene_count).to_have_text("1 gene")
        measured.get_by_role("searchbox").fill("")
        expect(gene_count).to_have_text(f"{study.n_vars:,} genes")
        page.keyboard.press("Escape")
        expect(measured).to_be_hidden()
        page.locator("[data-layer=pathway]").click()

        page.locator("#browseFeatures").click()
        library = page.get_by_role("dialog", name="Gene-set library")
        buttons = library.locator(".library-result")
        expect(buttons).to_have_count(40)
        expect(library.locator(".library-pages")).to_contain_text("1–40")
        first_page = buttons.all_text_contents()
        library.get_by_role("button", name="Next").click()
        expect(library.locator(".library-pages")).to_contain_text("41–54")
        expect(buttons).to_have_count(14)
        library.get_by_role("button", name="Previous").click()
        assert buttons.all_text_contents() == first_page
        term = "HALLMARK_INTERFERON_ALPHA_RESPONSE"
        search = library.get_by_role("searchbox")
        search.fill(term + " Atezolizumab")
        expect(buttons).to_have_count(1)
        expect(library.locator(".library-info span").first).to_have_text("1 pathway entry")
        expect(library.get_by_role("heading", level=3)).to_contain_text("Atezolizumab")
        search.fill(term)
        expect(buttons).to_have_count(3)
        expect(library.locator(".library-info span").first).to_have_text("3 pathway entries")
        expect(library.locator(".library-group")).to_have_count(3)
        assert library.evaluate("el => el.scrollWidth <= el.clientWidth + 1")
        definition = buttons.filter(has=page.locator("small.library-members"))
        expect(definition).to_contain_text("genes")
        definition.click()
        expect(library).to_be_hidden(timeout=60_000)

        # Each native result originates in a real arm-specific GSEApy table.
        entries = page.locator("#quickFeature optgroup option").evaluate_all(
            """(opts, label) => opts.filter(o => o.label === label && o.value.startsWith('['))
                                 .map(o => JSON.parse(o.value))""",
            term,
        )
        assert len(entries) == 2
        assert len({run for _, run, _ in entries}) == 2
        for _, run, row in entries:
            choose_library_result(page, run, row, term)
