"""Compare the complete TNBC study's pooled molecular measurements to the inspector."""

import os
import re
from importlib.resources import files
from pathlib import Path

import h5py
import numpy as np
import pytest
import test_interactive_atlas as atlas
from scipy.sparse import csr_matrix

chromium_browser = atlas.browser


def observed_values(path):
    reactome = files("sctrial.interactive").joinpath("atlas/data/reactome-2022.gmt")
    line = next(x for x in reactome.read_text().splitlines() if "R-HSA-2132295\t" in x)
    symbols = list(dict.fromkeys(line.split("\t")[2:]))
    with h5py.File(path) as f:
        columns = f["var/_index"].asstr()[:].tolist()
        shared = [s for s in symbols if columns.count(s) == 1]
        indices = sorted(columns.index(s) for s in shared)
        gene_column = indices.index(columns.index("HLA-DRA"))
        matrix = f["layers/log1p_norm"]
        assert matrix.attrs["encoding-type"] == "csr_matrix"
        n_cells, n_genes = matrix.attrs["shape"]
        assert n_cells == 141_553 and n_genes == len(columns)
        # Read every row of the original CSR layer, retaining the requested measured columns.
        gene = np.empty(n_cells)
        scores = np.empty(n_cells)
        for start in range(0, n_cells, 2048):
            end = min(start + 2048, n_cells)
            pointers = matrix["indptr"][start : end + 1]
            entries = slice(pointers[0], pointers[-1])
            block = csr_matrix(
                (matrix["data"][entries], matrix["indices"][entries], pointers - pointers[0]),
                shape=(end - start, n_genes),
            )
            x = block[:, indices].toarray().astype(float)
            gene[start:end] = x[:, gene_column]
            scores[start:end] = x.mean(axis=1)

        def column(name):
            d = f["obs/" + name]
            return d["categories"].asstr()[:][d["codes"][:]]

        return (
            gene,
            scores,
            column("arm"),
            column("visit"),
            column("cell_type"),
            column("participant_id"),
            column("response"),
        )


def test_inspect_all_cell_types_in_original_tnbc(chromium_browser):
    from playwright.sync_api import expect

    raw = os.environ.get("SCTRIAL_TEST_TNBC_H5AD")
    if not raw:
        pytest.skip("Set SCTRIAL_TEST_TNBC_H5AD to the complete GSE169246 H5AD.")
    path = Path(raw)
    gene, scores, arms, visits, types, people, response = observed_values(path)
    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        dialog = page.get_by_role("dialog", name="Review your study")
        dialog.locator("[data-im=geneCatalog]").select_option("manual")
        dialog.locator("[data-im=catalog]").select_option("reactome")
        dialog.locator("[data-im=signalOptions]").evaluate("e => e.open = true")
        dialog.get_by_label("Find a gene", exact=True).fill("HLA-DRA")
        dialog.get_by_role("button", name="Add gene").click()
        dialog.locator("[data-im=build]").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=120_000)
        page.locator("[data-layer=expression]").click()
        page.locator("#evidence").get_by_label("Gene", exact=True).select_option(label="HLA-DRA")

        def choose(label):
            page.locator("#choosePop").click()
            page.locator("#popList button").filter(has=page.get_by_text(label, exact=True)).click()
            expect(page.locator("#popName")).to_have_text(label)

        def check_gene(mask):
            for id_, visit in (("pre", "Pre"), ("post", "Post")):
                values = gene[mask & (visits == visit)]
                end = page.locator("#evidence .ev-end.ev-" + id_)
                expect(end).to_contain_text(f"{np.count_nonzero(values):,} / {len(values):,} cells")
                page.locator("#contrastStops button[data-visit=" + id_ + "]").click()
                expect(page.locator("#evidence .ev-metric strong")).to_contain_text(
                    f"{values.mean():.2f}"
                )

        all_cells = np.ones(len(gene), dtype=bool)
        choose("All cell types")
        expect(page.locator("#fieldLegend")).to_contain_text("HLA-DRA · All cell types")
        check_gene(all_cells)
        page.locator("#arm").select_option(label="Chemo")
        chemo = arms == "Chemo"
        check_gene(chemo)
        choose("CD8 T cell")
        check_gene(chemo & (types == "CD8 T cell"))
        # A map population exclusion must be removable from the inspector.
        page.get_by_role("button", name="Map views").click()
        maps = page.get_by_role("dialog", name="Map views")
        pops = maps.locator('[data-mv="populations"]')
        pops.get_by_role("checkbox", name="B cell", exact=True).uncheck()
        maps.locator('[data-mv="apply"]').click()
        choose("All cell types")
        check_gene(chemo)
        for label in ("Pre", "Post"):
            expect(page.locator("#map")).to_have_attribute(
                "data-visible-" + label.lower(), str((chemo & (visits == label)).sum())
            )

        # A participant restricts observed cells, independently of the cell-type scope.
        page.get_by_label("Browse by").select_option("participant")
        who = next(
            p
            for p in sorted(set(people[chemo]))
            if set(visits[chemo & (people == p)]) == {"Pre", "Post"}
        )
        option = page.locator("#contrastStops").get_by_role("button", name=who, exact=True)
        if option.is_visible():
            option.click()
        else:
            page.get_by_label("Choose value", exact=True).select_option(label=who)
        for id_, visit in (("pre", "Pre"), ("post", "Post")):
            selected = chemo & (people == who) & (visits == visit)
            m = page.locator(f'.pe-chart-row[data-pe-visit="{id_}"] [data-pe="mean"]')
            expect(m).to_have_attribute("data-value", re.compile(r"\d"), timeout=120_000)
            assert float(m.get_attribute("data-value")) == pytest.approx(
                gene[selected].mean(), rel=1e-8
            )
        page.get_by_role("button", name="Clear grouping").click()

        page.locator("[data-layer=pathway]").click()
        page.locator("#browseFeatures").click()
        library = page.get_by_role("dialog", name="Gene-set library")
        library.get_by_role(
            "button", name=re.compile("MHC class II antigen presentation", re.I)
        ).click()
        expect(library).to_be_hidden(timeout=120_000)
        expect(page.locator("#popName")).to_have_text("All cell types")
        for id_, visit in (("pre", "Pre"), ("post", "Post")):
            end = page.locator("#evidence .ev-end.ev-" + id_)
            values = scores[chemo & (visits == visit)]
            expect(end).to_contain_text(f"{len(values):,} cells")
            assert float(end.locator("strong").inner_text()) == pytest.approx(
                values.mean(), abs=5.1e-4
            )
        # Compare every participant and response group against its own full set of cells.
        page.locator("button[data-projection=members]").click()
        chart = page.get_by_label("Pathway member chart", exact=True)
        split = page.get_by_label("Split pathway members by", exact=True)
        field = page.get_by_label("Pathway member study field", exact=True)
        by_gene = page.get_by_label("Find a pathway member", exact=True)
        chart.select_option("heatmap")
        split.select_option("participantVisit")
        by_gene.fill("HLA-DRA")

        def inspect_groups(groups):
            seen = set()
            matrix = page.get_by_role("table", name="Member expression heatmap")
            while True:
                expect(matrix).to_be_visible(timeout=120_000)
                values = matrix.locator('tr[data-gene="HLA-DRA"] td')
                expect(values.first).to_be_visible()
                for i, cell in enumerate(values.all()):
                    heading = matrix.locator("thead th").nth(i + 1)
                    name = heading.locator("span").inner_text()
                    visit = heading.locator("small").inner_text()
                    expected_group = (
                        f"Participant {name}" if groups is people else f"response = {name}"
                    )
                    expect(heading).to_have_accessible_name(f"{expected_group} · {visit}")
                    expect(matrix).to_have_accessible_description(re.compile("Chemo"))
                    seen.add((name, visit))
                    selected = gene[chemo & (groups == name) & (visits == visit)]
                    if len(selected):
                        assert float(cell.get_attribute("data-pw-value")) == pytest.approx(
                            selected.mean(), rel=1e-8
                        )
                    else:
                        expect(cell).to_have_text("Unavailable")
                        expect(cell).to_have_attribute("data-pw-value", "")
                nxt = page.get_by_role("button", name="Next study groups")
                if not nxt.is_visible() or nxt.is_disabled():
                    break
                nxt.click()
            assert seen == {
                (group, visit) for group in set(groups[chemo]) for visit in ("Pre", "Post")
            }

        inspect_groups(people)
        split.select_option("obsVisit")
        field.select_option("response")
        inspect_groups(response)
        page.set_viewport_size({"width": 390, "height": 844})
        controls = page.locator(".pw-plot-controls").bounding_box()
        heatmap = page.locator(".pw-matrix").bounding_box()
        assert controls["y"] + controls["height"] <= heatmap["y"]
        assert heatmap["x"] >= 0 and heatmap["x"] + heatmap["width"] <= 390
        page.set_viewport_size({"width": 1280, "height": 800})
        chart.select_option("dots")
        split.select_option("participant")
        dots = page.get_by_role("table", name="Visit dot plot of mean member expression")
        expect(dots).to_be_visible(timeout=120_000)
        expect(chart).to_have_value("dots")
        expect(dots.locator("thead th")).to_have_count(3)
        chart.select_option("radial")
        split.select_option("obsVisit")
        expect(page.locator(".pw-mini-wheel")).to_have_count(4, timeout=120_000)
        assert set(page.locator(".pw-mini-wheel figcaption").all_text_contents()) == {
            f"response = {group} · {visit}"
            for group in set(response[chemo])
            for visit in ("Pre", "Post")
        }
        split.select_option("single")
        expect(chart).to_have_value("radial")
        expect(page.locator(".pw-scene")).to_have_attribute("data-pw-chart", "radial")

        page.locator("#openGsea").click()
        expect(page.locator("[data-gs=analysisScope]")).to_have_value("overall")
        page.get_by_role("button", name="Close GSEA").click()
        page.locator("[data-layer=composition]").click()
        expect(page.locator("#evidence")).to_contain_text("Captured cells")
        expect(page.locator("#evidence .ev-end.ev-pre")).to_contain_text(
            f"{(chemo & (visits == 'Pre')).sum():,}"
        )
        assert not errors
