"""Validate overall and cell-type-specific GSEA against every cell of the original AML study."""

import json
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import test_interactive_atlas as atlas
from test_atlas_enrichment_explorer_browser import check_scope_navigation
from test_atlas_h5ad_export_browser import menu_results, open_study, read_archive, save_study

chromium_browser = atlas.browser


def check_paired_ranking(run, study, matrix, selected):
    """Recalculate paired changes in float64 from the measured participant-visit profiles."""
    mapping = run["mapping"]
    assert mapping["layer"] == "layers/log1p_norm"
    pre, post = run["visits"]
    people = study.obs[mapping["participant"]].to_numpy()
    visits = study.obs[mapping["visit"]].to_numpy()
    complete = set(people[selected & (visits == pre)]) & set(people[selected & (visits == post)])
    assert run["contrast"]["participants"] == len(complete)
    paired_delta = np.zeros(study.n_vars)
    detected = np.zeros(study.n_vars, dtype=bool)
    counts = {pre: 0, post: 0}
    for participant in complete:
        for label, sign in ((pre, -1), (post, 1)):
            rows = selected & (people == participant) & (visits == label)
            counts[label] += int(rows.sum())
            total = np.asarray(matrix[rows].sum(axis=0, dtype=np.float64)).ravel()
            detected |= total > 0
            paired_delta += sign * (total / rows.sum())
    np.testing.assert_equal(
        run["contrast"]["visitCells"], {"pre": counts[pre], "post": counts[post]}
    )
    scores = run["ranking"]["score"]
    assert set(scores.index) == set(study.var_names[detected])
    expected = paired_delta[study.var_names.get_indexer(scores.index)] / len(complete)
    # The atlas stores the observed rank statistic to ten significant digits.
    np.testing.assert_allclose(scores.to_numpy(), expected, rtol=6e-10, atol=1e-13)


def test_overall_and_all_cell_types_save_their_own_paired_rankings(chromium_browser, tmp_path):
    from playwright.sync_api import expect

    filename = os.environ.get("SCTRIAL_TEST_AML_H5AD")
    if not filename:
        pytest.skip("Set SCTRIAL_TEST_AML_H5AD to the complete GSE116256 AML H5AD.")
    path = Path(filename)
    data = ad.read_h5ad(path, backed="r")
    try:
        types = data.obs["cell_type"].astype("string").fillna("Missing population label").to_numpy()
        labels = set(types)
        assert data.n_obs == 38_407
        pair_counts = data.obs.groupby([types, "participant_id"], observed=True)["visit"].nunique()
        eligible = set(
            pair_counts[pair_counts == 2].groupby(level=0).size().loc[lambda n: n >= 2].index
        )
        assert labels - eligible == {"Missing population label"}
        with atlas.serve() as (server, _), chromium_browser.new_context() as ctx:
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(server.origin)
            open_study(page, path)
            page.locator("#openGsea").click()
            gsea = page.get_by_role("dialog", name="Gene set enrichment")
            gsea.locator("[data-gs=analysisScope]").select_option("both")
            picker = gsea.locator("[data-gs=populationPicker]")
            picker.evaluate("e => e.open = true")
            gsea.locator("[data-gs=clearSelected]").click()
            expect(picker.locator("input[type=checkbox]:checked")).to_have_count(0)
            gsea.locator("[data-gs=selectAll]").click()
            expect(picker.locator("input[type=checkbox]:checked")).to_have_count(len(labels))
            picker.evaluate("e => e.open = false")
            gsea.locator("[data-gs=collection]").select_option("Hs:h.all")
            gsea.locator("[data-gs=settings]").evaluate("e => e.open = true")
            gsea.locator("[data-gs=permutations]").fill("64")
            gsea.locator("[data-gs=run]").click()
            expect(gsea.locator("[data-gs=result]")).to_be_visible(timeout=600_000)
            expect(gsea.locator("[data-gs=run]")).not_to_have_text("Cancel run", timeout=600_000)
            gsea.locator("[data-gs=close]").click()
            assert len(menu_results(page)) == 1 + len(eligible)
            saved = save_study(page, tmp_path / "all_scopes")
            runs = read_archive(saved)
            assert len(runs) == 1 + len(eligible)
            overall = [run for run in runs.values() if run["analysisScope"] == "overall"]
            assert len(overall) == 1
            individual = {
                run["populationLabel"]: run
                for run in runs.values()
                if run["analysisScope"] == "cellType"
            }
            assert set(individual) == eligible
            matrix = data.layers["log1p_norm"].astype(np.float64)
            check_paired_ranking(overall[0], data, matrix, np.ones(data.n_obs, dtype=bool))
            for label, run in individual.items():
                check_paired_ranking(run, data, matrix, types == label)
                assert {"NES", "FDR"} <= set(run["results"].columns)
            page.reload()
            open_study(page, saved)
            terms = menu_results(page)
            assert {key: len(rows) for key, rows in terms.items()} == {
                key: len(run["results"]) for key, run in runs.items()
            }
            overall_id = next(key for key, run in runs.items() if run["analysisScope"] == "overall")
            selected = next(iter(terms[overall_id]))
            page.locator("#firstPathway").select_option(
                json.dumps(["gsea", overall_id, selected], separators=(",", ":"))
            )
            expect(page.locator("#resultSet")).to_have_value(overall_id)
            check_scope_navigation(page, runs)
            assert not errors
    finally:
        data.file.close()
