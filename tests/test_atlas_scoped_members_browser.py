"""Check focused pathway-member charts against the full source AnnData matrix."""

import os
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pytest
import test_interactive_atlas as atlas
from test_atlas_h5ad_export_browser import open_study

from sctrial.interactive._study import read_elem

chromium_browser = atlas.browser
public_h5ad = atlas.public_h5ad


def test_member_charts_follow_participants_and_other_observations(chromium_browser):
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_AML_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_AML_H5AD to the complete processed GSE116256 H5AD.")
    path = Path(filename)
    with h5py.File(path) as f:
        obs = read_elem(f["obs"])
        var = read_elem(f["var"])
        matrix = read_elem(f["layers/log1p_norm"])
    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(server.origin)
        open_study(page, path)
        page.locator("#choosePop").click()
        page.locator("#popList button").filter(has=page.get_by_text("CTL", exact=True)).click()
        page.locator("#firstPathway").select_option(index=1)
        chart = page.get_by_label("Pathway member chart", exact=True)
        expect(chart).to_be_visible(timeout=90_000)
        scene = page.locator("#pathwayStage")
        axis = page.get_by_label("Browse by")
        genes = scene.locator(".pw-menu option").all_text_contents()
        assert len(genes) > 10
        population = obs.cell_type == "CTL"
        paired = obs.loc[population].groupby("participant_id", observed=True).visit.nunique().eq(2)
        people = paired[paired].index.astype(str).tolist()
        # Inspect a measured gene with a genuine difference between the first two participants.
        measured = matrix[:, var.index.get_indexer(genes)]
        pre = population & (obs.visit == "Pre")
        person_means = [
            np.asarray(measured[np.asarray(pre & (obs.participant_id == p))].mean(axis=0)).ravel()
            for p in people[:2]
        ]
        differences = np.abs(person_means[0] - person_means[1])
        assert differences.max() > 0
        gene = genes[np.argmax(differences)]
        values = measured[:, np.argmax(differences)].toarray().ravel().astype(float)

        def means(mask):
            return {
                visit.lower(): values[np.asarray(mask & population & (obs.visit == visit))].mean()
                for visit in ("Pre", "Post")
            }

        def observed(selector, expected):
            for visit, reference in expected.items():
                node = selector.locator(f'[data-visit="{visit}"][data-pw-value]')
                expect(node).to_have_count(1)
                assert float(node.get_attribute("data-pw-value")) == pytest.approx(
                    reference, abs=1e-7
                )

        axis.select_option("participant")
        jump = page.get_by_label("Choose value", exact=True)
        for person in people[:2]:
            jump.select_option(label=person)
            expect(page.locator("#contrastContext")).to_contain_text("Participant · " + person)
            page.get_by_role("button", name="Comparison visit, Post").click()
            expect(axis).to_have_value("participant")
            expect(page.locator("#contrastContextTitle")).to_have_text("Inspected group")
            expect(scene.locator(".pw-matrix-scope")).to_contain_text(person, timeout=90_000)
            scene.get_by_role("searchbox", name="Find a pathway member").fill(gene)
            observed(
                scene.locator("tbody tr").filter(
                    has=page.get_by_role("button", name=gene, exact=True)
                ),
                means(obs.participant_id == person),
            )
        chart.select_option("dots")
        scene.get_by_role("button", name=gene, exact=True).click()
        axis.select_option("obs:malignant_status")
        page.locator("#contrastStops").get_by_role("button", name="normal", exact=True).click()
        expect(scene.locator(".pw-matrix-scope")).to_contain_text("normal", timeout=90_000)
        expect(chart).to_have_value("dots")
        scene.get_by_role("searchbox", name="Find a pathway member").fill(gene)
        scene.get_by_role("button", name=gene, exact=True).click()
        observed(scene.locator(".pw-selected-values"), means(obs.malignant_status == "normal"))
        chart.select_option("radial")
        scene.locator(".pw-menu").select_option(gene)
        for visit, reference in means(obs.malignant_status == "normal").items():
            text = scene.locator(f".pw-{visit}-value").get_attribute("title")
            assert float(text.split()[1]) == pytest.approx(reference, abs=1e-7)
        page.locator("#contrastStops").get_by_role("button", name="malignant", exact=True).click()
        expect(scene.locator(".pw-empty")).to_contain_text("No cells of CTL", timeout=90_000)
        expect(scene.locator(".pw-center")).to_be_hidden()
        expect(chart).to_have_value("radial")
        page.get_by_role("button", name="Clear grouping").click()
        expect(scene.locator(".pw-center")).to_be_visible()
        expect(chart).to_have_value("radial")
        assert not errors


def test_member_heatmap_for_unmapped_observed_arm(chromium_browser, public_h5ad):
    """The full released TNBC marker panel contains observed arm labels even without an arm mapping."""
    from playwright.sync_api import expect

    source, _ = public_h5ad
    adata = ad.read_h5ad(source)
    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        page = ctx.new_page()
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(source))
        page.locator("[data-im=geneCatalog]").select_option("manual")
        page.locator("[data-im=catalog]").select_option("reactome")
        page.locator("[data-im=advanced] summary").click()
        page.locator("[data-im=arm]").select_option("")
        page.locator("[data-im=normalization]").select_option("log1p")
        page.locator("[data-im=build]").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(source), timeout=90_000)
        page.locator("[data-layer=pathway]").click()
        page.locator("#firstPathway").select_option(label="Interferon alpha/beta signaling")
        scene = page.locator("#pathwayStage")
        expect(scene.get_by_role("table")).to_be_visible()
        page.get_by_label("Browse by").select_option("obs:arm")
        for group in adata.obs.arm.dropna().unique():
            page.locator("#contrastStops").get_by_role("button", name=group, exact=True).click()
            expect(scene.locator(".pw-matrix-scope")).to_contain_text(group)
            rows = scene.locator("tbody tr")
            assert rows.count() > 0
            for row in rows.all():
                gene = row.get_attribute("data-gene")
                col = adata.var_names.get_loc(gene)
                pop = page.locator("#popName").inner_text()
                for code, visit in (("pre", "Pre-treatment"), ("post", "Follow-up")):
                    mask = (
                        (adata.obs.arm == group)
                        & (adata.obs.visit == visit)
                        & (adata.obs.cell_type == pop)
                    )
                    ref = adata.X[np.asarray(mask), col].mean()
                    cell = row.locator(f'td[data-visit="{code}"]')
                    assert float(cell.get_attribute("data-pw-value")) == pytest.approx(
                        ref, abs=1e-7
                    )
