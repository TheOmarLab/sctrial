"""Verify exported studies through the browser file picker and independent AnnData reads."""

import csv
import filecmp
import json
import os
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import test_interactive_atlas as atlas
from test_atlas_feature_library_browser import choose_library_result
from test_stored_pathway_plots import COLUMNS, RECORDED

chromium_browser = atlas.browser
public_h5ad = atlas.public_h5ad
ARCHIVE = "sctrial_atlas_gsea"


def open_study(page, path, launcher=False, *, start_new_copy=False):
    from playwright.sync_api import expect

    if not launcher:
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        if start_new_copy:
            saved = page.get_by_role("region", name="Saved studies")
            expect(saved.get_by_role("heading", name="Saved studies for this file")).to_be_visible()
            saved.get_by_role("button", name="Start a new study with this file").click()
    page.locator("[data-im=geneCatalog]").select_option("manual")
    page.locator("[data-im=catalog]").select_option("reactome")
    page.locator("[data-im=build]").click()
    expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=120_000)
    page.locator("[data-layer=pathway]").click()


def save_study(page, directory):
    directory.mkdir()
    with page.expect_download(timeout=300_000) as event:
        page.get_by_role("button", name="Download updated H5AD", exact=True).click()
    download = event.value
    path = directory / download.suggested_filename
    download.save_as(path)
    download.delete()
    return path


def menu_results(page):
    """Read the global feature index, including all result tables and their terms."""
    return {
        run: dict(terms)
        for run, terms in page.locator("#quickFeature optgroup").evaluate_all("""groups => {
          const runs = new Map();
          for (const group of groups) {
            for (const option of group.children) {
              if (!option.value.startsWith('[')) continue;
              const [kind, run, term] = JSON.parse(option.value);
              if (kind !== 'gsea') continue;
              if (!runs.has(run)) runs.set(run, new Map());
              runs.get(run).set(term, option.textContent);
            }
          }
          return [...runs].map(([id, terms]) => [id, [...terms]]);
        }""")
    }


def select_result(page, value):
    """Choose the result table and then its pathway through the archive controls."""
    from playwright.sync_api import expect

    _, run, _ = json.loads(value)
    tables = page.locator("#resultSet")
    if run not in tables.locator("option").evaluate_all("opts => opts.map(o => o.value)"):
        page.locator("#resultContrast").select_option("")
    tables.select_option(run)
    terms = page.locator("#resultTerm")
    expect(terms).to_be_visible()
    terms.select_option(value)
    expect(terms).to_have_value(value)


@pytest.mark.parametrize("launcher", [False, True], ids=["file-picker", "python-launcher"])
def test_download_preexisting_results_only(chromium_browser, public_h5ad, tmp_path, launcher):
    """Third-party GSEA tables retain their source representation and full measured atlas."""
    from playwright.sync_api import expect

    original, _ = public_h5ad
    path = tmp_path / "recorded.h5ad"
    data = ad.read_h5ad(original)
    data.uns["gsea"] = {"res2d": pd.DataFrame(RECORDED, columns=COLUMNS)}
    data.write_h5ad(path)
    with (
        atlas.serve(path if launcher else None) as (server, _),
        chromium_browser.new_context(reduced_motion="reduce") as ctx,
    ):
        page = ctx.new_page()
        page.goto(server.origin)
        open_study(page, path, launcher)
        before = menu_results(page)
        assert sum(map(len, before.values())) == len(RECORDED)
        saved = save_study(page, tmp_path / "download")
        assert saved.name == "recorded_with_gsea.h5ad"
        assert filecmp.cmp(path, saved, shallow=False)
        open_study(page, saved, start_new_copy=True)
        assert menu_results(page) == before
        first_run, terms = next(iter(before.items()))
        selected = json.dumps(["gsea", first_run, next(iter(terms))], separators=(",", ":"))
        select_result(page, selected)
        plot = page.locator("#resultBars")
        plot.get_by_role("button", name="Running ES").click()
        expect(plot.locator(".ep-empty")).to_contain_text("no ranked genes")
        expect(plot.locator("svg")).to_have_count(0)
        pd.testing.assert_frame_equal(
            ad.read_h5ad(saved).uns["gsea"]["res2d"], data.uns["gsea"]["res2d"]
        )


def run_gsea(page, collection=None):
    from playwright.sync_api import expect

    gsea = page.get_by_role("dialog", name="Gene set enrichment")
    if collection:
        page.locator("#openGsea").click()
        gsea.locator("[data-gs=collection]").select_option(collection)
        gsea.locator("[data-gs=settings]").evaluate("el => el.open = true")
        gsea.locator("[data-gs=permutations]").fill("64")
    else:
        page.locator("#redoEnrichment").click()
        expect(gsea.locator("[data-gs=permutations]")).to_have_value("64")
    gsea.locator("[data-gs=run]").click()
    expect(gsea.locator("[data-gs=result]")).to_be_visible(timeout=150_000)
    with page.expect_download() as event:
        gsea.locator("[data-gs=export]").click()
    download = event.value
    with download.path().open() as stream:
        table = {r["pathway_id"]: r for r in csv.DictReader(stream, delimiter="\t")}
    download.delete()
    assert table
    gsea.get_by_role("button", name="Close GSEA").click()
    return table


def read_archive(path):
    # Open the resulting AnnData with its original obs, var, obsm, graphs, layers and uns.
    data = ad.read_h5ad(path, backed="r")
    try:
        assert data.n_obs == 38_407
        return data.uns[ARCHIVE]["runs"]
    finally:
        data.file.close()


def check_study_objects(original, saved):
    """Compare the entire original HDF5 graph and every dataset value in bounded blocks."""
    with h5py.File(original) as source, h5py.File(saved) as target:

        def compare(name, obj):
            other = target[name]
            assert type(obj) is type(other), name
            assert set(obj.attrs) == set(other.attrs), name
            for attr in obj.attrs:
                np.testing.assert_array_equal(obj.attrs[attr], other.attrs[attr], err_msg=name)
            if isinstance(obj, h5py.Group):
                expected = set(obj)
                if name == "uns":
                    expected.add(ARCHIVE)
                assert expected == set(other), name
                return
            assert (obj.shape, obj.dtype) == (other.shape, other.dtype), name
            if obj.ndim == 0:
                np.testing.assert_array_equal(obj[()], other[()], err_msg=name)
                return
            rowbytes = int(np.prod(obj.shape[1:])) * max(1, obj.dtype.itemsize)
            step = max(1, (8 << 20) // max(1, rowbytes))
            for start in range(0, len(obj), step):
                block = slice(start, start + step)
                np.testing.assert_array_equal(obj[block], other[block], err_msg=name)

        compare("/", source["/"])
        source.visititems(compare)


def check_run(record, collection_id, source_sets, table):
    first = next(iter(table.values()))
    assert record["collectionId"] == collection_id
    assert record["collectionLabel"] == first["collection"]
    assert record["populationLabel"] == first["population"] == "CTL"
    assert list(record["visits"]) == [first["reference_visit"], first["comparison_visit"]]
    assert record["contrast"]["participants"] == int(first["paired_participants"])
    assert record["parameters"]["nullModel"] == first["null_model"] == "paired"
    assert record["parameters"]["requestedPermutations"] == int(first["requested_permutations"])
    assert record["parameters"]["permutations"] == int(first["executed_permutations"])
    assert record["parameters"]["weight"] == float(first["weight"])
    assert record["parameters"]["minSize"] == int(first["min_matched"])
    assert record["parameters"]["maxSize"] == int(first["max_matched"])
    library = record["collection"]
    results = record["results"]
    assert len(library) == source_sets
    assert all(json.loads(value) for value in library["members"])
    assert set(results.index) == set(table)
    for term, row in results.iterrows():
        expected = table[term]
        assert row["label"] == expected["pathway"]
        assert library.loc[term, "label"] == row["label"]
        for column in ("ES", "NES", "FDR", "nominal_p"):
            if expected[column] == "":
                assert pd.isna(row[column])
            else:
                assert row[column] == float(expected[column])
        leading = expected["leading_edge"]
        assert json.loads(row["leading_edge"]) == (leading.split(";") if leading else [])


def test_all_runs_survive_download_reopen_and_redo(chromium_browser, tmp_path):
    """Use all cells, features and original metadata in the full GSE116256 AML study."""
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_AML_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_AML_H5AD to the complete processed GSE116256 H5AD.")
    source = Path(filename)
    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(server.origin)
        open_study(page, source)
        page.locator("#choosePop").click()
        page.locator("#popList button").filter(has=page.get_by_text("CTL", exact=True)).click()
        hallmark = run_gsea(page, "Hs:h.all")
        assert len(hallmark) == 50
        page.locator("#editStudyFields").click()
        settings = page.get_by_role("dialog", name="Study settings")
        settings.locator("[data-im=baseline]").select_option(label="Post")
        settings.locator("[data-im=followup]").select_option(label="Pre")
        settings.locator("[data-im=build]").click()
        expect(settings).to_be_hidden(timeout=120_000)
        page.locator("[data-layer=pathway]").click()
        page.locator("#choosePop").click()
        page.locator("#popList button").filter(has=page.get_by_text("CTL", exact=True)).click()
        reactome = run_gsea(page, "active")
        assert 0 < len(reactome) <= 3
        expected = {"Hs:h.all": (50, hallmark), "active": (3, reactome)}
        computed = menu_results(page)
        measured = next(iter(hallmark))
        computed_id = next(run for run, terms in computed.items() if measured in terms)
        choose_library_result(page, computed_id, measured, hallmark[measured]["pathway"])
        saved = save_study(page, tmp_path / "first")
        assert saved.name == source.stem + "_with_gsea.h5ad"
        check_study_objects(source, saved)
        runs = read_archive(saved)
        assert len(runs) == 2
        assert {r["collectionId"] for r in runs.values()} == set(expected)
        for run in runs.values():
            key = run["collectionId"]
            check_run(run, key, *expected[key])
        original_id = next(i for i, r in runs.items() if r["collectionId"] == "Hs:h.all")
        assert list(runs[original_id]["visits"]) == ["Pre", "Post"]
        other_id = next(i for i in runs if i != original_id)
        assert list(runs[other_id]["visits"]) == ["Post", "Pre"]

        # Start a fresh page to exclude any possible in-memory carryover.
        page.reload()
        open_study(page, saved)
        expected_menu = {
            run_id: {term: row["label"] for term, row in run["results"].iterrows()}
            for run_id, run in runs.items()
        }
        assert menu_results(page) == expected_menu
        term = next(iter(reactome))
        key = json.dumps(["gsea", other_id, term], separators=(",", ":"))
        select_result(page, key)
        expect(page.locator("#resultHeaderVisits")).to_have_text("Post → Pre")
        plot = page.locator("#resultBars")
        plot.get_by_role("button", name="Running ES").click()
        curve = plot.locator('[data-ep-plot="curve"]')
        # Recompute the weighted running sum independently for every ranked gene in the archive.
        record = runs[other_id]
        ranking = record["ranking"]
        members = set(json.loads(record["collection"].loc[term, "members"]))
        hits = np.asarray(ranking.index.isin(members))
        weights = np.abs(ranking["score"].to_numpy()) ** record["parameters"]["weight"]
        expected_es = (
            np.cumsum(hits * weights) / weights[hits].sum() - np.cumsum(~hits) / (~hits).sum()
        )
        observed_peak = float(reactome[term]["ES"])
        assert expected_es[int(reactome[term]["peak_rank"]) - 1] == pytest.approx(observed_peak)
        trace = curve.locator("path[data-ep-points]")
        expect(curve.locator("[data-ep-rank-area]")).to_have_count(2)
        expect(curve.locator(".ep-caption")).to_contain_text(record["contrast"]["unit"])
        expect(trace).to_have_attribute("data-ep-points", str(len(ranking)))
        expect(curve.locator("path[data-ep-hits]")).to_have_attribute(
            "data-ep-hits", str(hits.sum())
        )
        points = np.fromstring(trace.get_attribute("d")[1:].replace(",", " "), sep=" ").reshape(
            -1, 2
        )
        lo, hi = min(0.0, expected_es.min()), max(0.0, expected_es.max())
        # SVG coordinate precision is four fractional digits.
        ymin, ymax = points[:, 1].min(), points[:, 1].max()
        drawn = hi - (points[1:, 1] - ymin) * (hi - lo) / (ymax - ymin)
        np.testing.assert_allclose(drawn, expected_es, atol=5e-7)
        cursor = curve.get_by_role("slider", name="Inspect gene rank")
        cursor.focus()
        cursor.press("End")
        expect(cursor).to_have_value(str(len(ranking)))
        readout = curve.locator("output")
        expect(readout).to_contain_text(f"Rank {len(ranking):,}")
        expect(readout).to_contain_text(ranking.index[-1])
        status = (
            "Outside gene set"
            if not hits[-1]
            else (
                "Leading-edge member"
                if ranking.index[-1] in json.loads(record["results"].loc[term, "leading_edge"])
                else "Gene-set member"
            )
        )
        expect(readout).to_contain_text(status)
        page.set_viewport_size({"width": 390, "height": 844})
        expect(cursor).to_be_visible()
        assert page.locator("#resultProjection").evaluate("e => e.scrollHeight === e.clientHeight")
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        page.set_viewport_size({"width": 1500, "height": 890})
        assert page.locator("#resultProjection").evaluate("e => e.scrollHeight === e.clientHeight")
        recreated = run_gsea(page)
        # The file basename changes upon export. The reported statistics and contrast must agree.
        for table in (reactome, recreated):
            for row in table.values():
                row.pop("study")
        assert recreated == reactome
        second = save_study(page, tmp_path / "second")
        assert second.name == saved.name
        final_runs = read_archive(second)
        assert len(final_runs) == 3
        assert set(runs) < set(final_runs)
        (new_id,) = final_runs.keys() - runs.keys()
        check_run(final_runs[new_id], "active", 3, reactome)
        for run_id, run in runs.items():
            key = run["collectionId"]
            check_run(final_runs[run_id], key, *expected[key])
        page.reload()
        open_study(page, second)
        assert menu_results(page) == {**expected_menu, new_id: expected_menu[other_id]}
        for run_id in (other_id, new_id):
            choose_library_result(page, run_id, term, reactome[term]["pathway"])
        assert not errors


def test_batch_keeps_completed_scopes_on_failure_and_cancel(chromium_browser, tmp_path):
    """Use the original malignant-status annotation and every measured AML cell."""
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_AML_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_AML_H5AD to the complete processed GSE116256 H5AD.")
    path = Path(filename)
    with atlas.serve() as (server, _), chromium_browser.new_context(reduced_motion="reduce") as ctx:
        page = ctx.new_page()
        page.goto(server.origin)
        page.get_by_role("button", name="Open H5AD").click()
        page.get_by_label("Choose an H5AD file").set_input_files(str(path))
        page.locator("[data-im=geneCatalog]").select_option("manual")
        page.locator("[data-im=catalog]").select_option("reactome")
        page.locator("[data-im=advanced] summary").click()
        page.locator("[data-im=arm]").select_option("malignant_status")
        page.locator("[data-im=build]").click()
        expect(page.locator("#atlasTitle")).to_have_text(atlas.default_title(path), timeout=120_000)
        page.locator("#arm").select_option(label="malignant")
        page.locator("[data-layer=pathway]").click()
        page.locator("#openGsea").click()
        dialog = page.get_by_role("dialog", name="Gene set enrichment")
        dialog.locator("[data-gs=analysisScope]").select_option("both")
        dialog.locator("[data-gs=populationPicker] summary").click()
        dialog.locator("[data-gs=clearSelected]").click()
        expect(dialog.locator("[data-gs=run]")).to_be_disabled()
        options = dialog.locator("[data-gs=populationList]")
        for label in ("HSC-like", "CTL"):
            dialog.get_by_role("searchbox", name="Search cell types").fill(label)
            options.get_by_role("checkbox", name=label, exact=True).check()
        dialog.locator("[data-gs=settings]").evaluate("e => e.open = true")
        dialog.locator("[data-gs=permutations]").fill("64")
        dialog.locator("[data-gs=run]").click()
        report = dialog.locator("[data-gs=batch]")
        expect(report.locator('[data-status="complete"]')).to_have_count(2, timeout=150_000)
        expect(report.locator('[data-status="failed"]')).to_contain_text("CTL")
        expect(report.locator('[data-status="failed"]')).to_contain_text("Found 0.")
        expect(dialog.locator("[data-gs=progress]")).to_contain_text("2 of 3 analyses completed")
        report.get_by_role("button", name="Inspect Overall · all cells").click()
        expect(dialog.locator("[data-gs=cohort]")).to_contain_text("Overall · all cells")
        report.get_by_role("button", name="Inspect Cell type · HSC-like").click()
        expect(dialog.locator("[data-gs=cohort]")).to_contain_text("Cell type · HSC-like")

        # Cancel through the UI as soon as the next scope starts after a completed Overall run.
        dialog.get_by_role("searchbox", name="Search cell types").fill("")
        dialog.locator("[data-gs=selectAll]").click()
        dialog.evaluate("""el => {
          const log = el.querySelector('[data-gs=batchList]');
          const observer = new MutationObserver(() => {
            if (log.querySelector('[data-status=complete]') && log.querySelector('[data-status=running]')) {
              observer.disconnect();
              el.querySelector('[data-gs=run]').click();
            }
          });
          observer.observe(log, {childList:true});
        }""")
        dialog.locator("[data-gs=run]").click()
        expect(dialog.locator("[data-gs=progress]")).to_contain_text(
            "Run canceled.", timeout=150_000
        )
        expect(report.locator('[data-status="complete"]')).to_have_count(1)
        expect(report.locator('[data-status="canceled"]')).to_have_count(1)
        assert report.locator('[data-status="skipped"]').count() > 0
        dialog.get_by_role("button", name="Close GSEA").click()
        saved = save_study(page, tmp_path / "survivors")
        runs = read_archive(saved)
        assert len(runs) == 3
        assert sorted(r["analysisScope"] for r in runs.values()) == [
            "cellType",
            "overall",
            "overall",
        ]
        assert all(r["armLabel"] == "malignant" for r in runs.values())
        assert [
            r["populationLabel"] for r in runs.values() if r["analysisScope"] == "cellType"
        ] == ["HSC-like"]
        page.reload()
        open_study(page, saved)
        assert set(menu_results(page)) == set(runs)
