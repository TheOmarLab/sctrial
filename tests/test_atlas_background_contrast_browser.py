"""Exercise background GSEA and recovery of distinct contrasts on native participant data."""

import os
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import test_interactive_atlas as atlas
from test_atlas_h5ad_export_browser import menu_results, open_study, read_archive, save_study

chromium_browser = atlas.browser


def test_background_gsea_and_contrast_archive(chromium_browser, tmp_path):
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_AML_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_AML_H5AD to the complete GSE116256 study.")
    source = Path(filename)
    with atlas.serve() as (server, _), chromium_browser.new_context() as ctx:
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(source))
        setup = page.get_by_role("dialog", name="Review your study")
        setup.locator("[data-im=geneCatalog]").select_option("manual")
        setup.locator("[data-im=catalog]").select_option("reactome")
        setup.locator("[data-im=advanced]").evaluate("el => el.open = true")
        setup.locator("[data-im=arm]").select_option("disease_group")
        setup.locator("[data-im=signalOptions]").evaluate("el => el.open = true")
        setup.get_by_label("Find a gene", exact=True).fill("CD3D")
        setup.get_by_role("button", name="Add gene").click()
        setup.get_by_role("button", name="Explore study").click()
        expect(page.locator("#atlasTitle")).to_have_text(source.stem, timeout=120_000)
        page.get_by_role("button", name="Pathways", exact=True).click()
        dialog = page.get_by_role("dialog", name="Gene set enrichment")
        job = page.get_by_role("complementary", name="Background GSEA")
        sets = {}
        for field, kind in (("disease_group", "arm"), ("response", "obs")):
            page.locator("#openGsea").click()
            contrast = dialog.locator("[data-gs=contrastField]")
            option = contrast.locator("option").filter(has_text=field).first
            contrast.select_option(option.get_attribute("value"))
            dialog.locator("[data-gs=atVisit]").select_option(label="Pre")
            dialog.locator("[data-gs=referenceLevel]").select_option(label="Control")
            dialog.locator("[data-gs=comparisonLevel]").select_option(label="Treatment")
            dialog.locator("[data-gs=analysisScope]").select_option("overall")
            dialog.locator("[data-gs=collection]").select_option("Hs:h.all")
            dialog.locator("[data-gs=settings]").evaluate("el => el.open = true")
            dialog.locator("[data-gs=permutations]").fill("64")
            dialog.locator("[data-gs=run]").click()
            dialog.get_by_role("button", name="Run in background").click()
            expect(dialog).to_be_hidden()
            expect(job).to_be_visible()
            if kind == "arm":
                # The active analysis keeps its original scope while the inspector is in use.
                page.get_by_role("button", name="Gene expression", exact=True).click()
                expect(
                    page.get_by_role("combobox", name="Gene", exact=True).locator("option:checked")
                ).to_have_text("CD3D")
                job.get_by_role("button", name="Run details").click()
                expect(dialog.locator("[data-gs=run]")).to_have_text("Cancel run")
                page.keyboard.press("Escape")
                expect(job).to_be_visible()
            expect(job.get_by_role("button", name="View results")).to_be_visible(timeout=180_000)
            if kind == "arm":
                expect(
                    page.get_by_role("button", name="Gene expression", exact=True)
                ).to_have_attribute("aria-pressed", "true")
            job.get_by_role("button", name="View results").click()
            expect(dialog.locator("[data-gs=result]")).to_be_visible()
            dialog.get_by_role("button", name="Close GSEA").click()
            page.get_by_role("button", name="Pathways", exact=True).click()
            runs = menu_results(page)
            (new_run,) = set(runs) - set(sets.values())
            assert len(runs[new_run]) == 50
            sets[field] = new_run

        def check_groups():
            term_selector = page.locator("#firstPathway:visible, #resultTerm:visible").first
            selected = term_selector.locator("option").evaluate_all(
                "(opts, id) => opts.find(o => o.value.includes(id)).value", sets["response"]
            )
            term_selector.select_option(selected)
            group = page.locator("#resultBars").get_by_role(
                "combobox", name="Study contrast", exact=True
            )
            for field, run in sets.items():
                option = group.locator("option").filter(has_text=field).first
                group.select_option(option.get_attribute("value"))
                expect(page.locator("#resultSet")).to_have_value(run)
                expect(page.locator("#popMeta")).to_contain_text("21 participants")
                expect(page.locator("#popMeta")).not_to_contain_text("paired participants")
                expect(page.locator("#popMeta")).to_contain_text("Pre")

        check_groups()
        saved = save_study(page, tmp_path / "contrasts")
        records = read_archive(saved)
        for field, run_id in sets.items():
            spec = records[run_id]["contrast"]["contrastSpec"]
            assert spec["field"] == field
            assert spec["design"] == "independent"
            assert spec["atVisit"] == "Pre"
            assert (spec["reference"], spec["comparison"]) == ("Control", "Treatment")
            assert records[run_id]["contrast"]["participantCounts"] == {
                "reference": 5,
                "comparison": 16,
            }
        # The two metadata columns have the same observed assignments and retain distinct identities.
        a, b = (records[id] for id in sets.values())
        for col in ("NES", "FDR"):
            np.testing.assert_array_equal(a["results"][col], b["results"][col])
        data = ad.read_h5ad(source, backed="r")
        try:
            obs = data.obs
            cols = data.var_names.get_loc("CD3D")
            idx = np.flatnonzero(obs.visit.eq("Pre"))
            values = np.asarray(data.layers["log1p_norm"][idx, :][:, cols].toarray()).ravel()
            means = (
                obs.iloc[idx]
                .assign(measured=values)
                .groupby(["disease_group", "participant_id"], observed=True)
                .measured.mean()
                .groupby(level=0, observed=True)
                .mean()
            )
            assert a["ranking"].loc["CD3D", "score"] == pytest.approx(
                means["Treatment"] - means["Control"], abs=1e-6
            )
        finally:
            data.file.close()
        page.reload()
        expect(page.locator("#atlasTitle")).to_have_text(source.stem, timeout=120_000)
        check_groups()
        with chromium_browser.new_context() as fresh:
            page = fresh.new_page()
            page.goto(server.origin)
            open_study(page, saved)
            check_groups()
        assert not errors
