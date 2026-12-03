"""Validate participant-level arm permutations against the complete native TNBC study."""

import itertools
import math
import os
from pathlib import Path

import h5py
import numpy as np
import pytest
import test_interactive_atlas as atlas
from scipy import sparse

from sctrial.interactive._study import read_elem

chromium_browser = atlas.browser
ATLAS = Path(__file__).resolve().parents[1] / "src/sctrial/interactive/atlas"


def participant_profiles(path):
    with h5py.File(path) as h5:
        obs = read_elem(h5["obs"])
        matrix = h5["layers/log1p_norm"]
        genes = h5["var/_index"].asstr()[:]
        ids = obs.loc[obs.visit.eq("Pre"), ["participant_id", "arm"]].drop_duplicates()
        assert not ids.participant_id.duplicated().any()
        ids = ids.sort_values(["arm", "participant_id"], key=lambda series: series.astype(str))
        index = dict(zip(ids.participant_id, range(len(ids))))
        codes = obs.participant_id.astype(object).map(index).to_numpy(dtype=int)
        before = obs.visit.eq("Pre").to_numpy()
        ptr = matrix["indptr"][:]
        sums = np.zeros((len(ids), len(genes)))
        counts = np.bincount(codes[before], minlength=len(ids))
        for start in range(0, len(obs), 1024):
            end = min(start + 1024, len(obs))
            selection = slice(start, end)
            take = slice(ptr[start], ptr[end])
            chunk = sparse.csr_matrix(
                (matrix["data"][take], matrix["indices"][take], ptr[start : end + 1] - ptr[start]),
                shape=(end - start, len(genes)),
                dtype=np.float64,
            )
            for person in np.unique(codes[selection][before[selection]]):
                rows = (codes[selection] == person) & before[selection]
                sums[person] += np.asarray(chunk[rows].sum(axis=0, dtype=np.float64)).ravel()
        measured = (sums != 0).any(axis=0)
        return genes[measured], sums[:, measured] / counts[:, None], ids, counts


def enrichment_null(genes, profiles, n_ref, sets):
    index = {gene: i for i, gene in enumerate(genes)}
    members = [np.array([index[g] for g in group if g in index]) for group in sets.values()]
    alphabetical = np.argsort(genes)
    values = []
    observed = None
    positions = np.arange(len(genes))
    for reference in itertools.combinations(range(len(profiles)), n_ref):
        mask = np.zeros(len(profiles), dtype=bool)
        mask[list(reference)] = True
        effect = profiles[~mask].mean(axis=0) - profiles[mask].mean(axis=0)
        scores = np.array([float(f"{value:.10g}") for value in effect])
        if observed is None:
            observed = scores
        order = alphabetical[np.argsort(-scores[alphabetical], kind="stable")]
        rank = np.empty(len(genes), dtype=int)
        rank[order] = positions
        magnitudes = np.abs(scores[order])
        row = []
        for group in members:
            hits = np.sort(rank[group])
            weights = magnitudes[hits]
            miss = (hits - np.arange(len(hits))) / (len(genes) - len(hits))
            cdf = np.cumsum(weights) / weights.sum()
            high = np.max(cdf - miss)
            low = np.min(np.r_[0, cdf[:-1]] - miss)
            row.append(high if high > -low else low)
        values.append(row)
    return observed, np.array(values)


def test_exact_arm_permutations_use_whole_participants(chromium_browser):
    native = os.environ.get("SCTRIAL_TEST_TNBC_H5AD")
    if not native:
        pytest.skip("Set SCTRIAL_TEST_TNBC_H5AD to the full processed TNBC H5AD.")
    with atlas.serve() as (server, _), chromium_browser.new_context() as context:
        page = context.new_page()
        page.goto(server.origin)
        page.evaluate("""() => {
          const input = document.createElement('input');
          input.type = 'file';
          input.id = 'contrastTestFile';
          document.body.append(input);
        }""")
        page.locator("#contrastTestFile").set_input_files(native)
        result = page.evaluate("""async () => {
          const base = document.querySelector('script[src$="app.js"]').src;
          const {createGseaClient} = await import(new URL('./importer.js', base));
          const {loadCollection} = await import(new URL('./pathway-catalog.js', base));
          const sets = await loadCollection('Hs:h.all');
          const config = { visit:'visit', population:'cell_type', arm:'arm', participant:'participant_id',
            baseline:'Pre', followup:'Post', layer:'layers/log1p_norm', normalization:'log1p',
            embedding:'X_umap', includeArtifacts:true };
          const client = createGseaClient(document.querySelector('#contrastTestFile').files[0], config);
          const spec = {kind:'arm',field:'arm',reference:'Chemo',comparison:'anti-PDL1+Chemo',
            design:'independent',atVisit:'Pre'};
          const args = {analysisScope:'overall',arm:'all',contrastSpec:spec,nullModel:'independent',
            sets,permutations:1000,weight:1};
          try {
            const run = await client.run(args, () => {});
            let overlapError;
            try {
              await client.run({...args, contrastSpec:{...spec,kind:'obs',field:'leiden',
                reference:'0',comparison:'1'}}, () => {});
            } catch(error) { overlapError = error.message; }
            return {contrast:run.contrast,params:run.parameters,rows:run.rows,overlapError,
              ranking:Object.fromEntries(run.ranking.genes.map((g,i)=>[g,run.ranking.scores[i]]))};
          } finally {client.close();}
        }""")
    genes, profiles, ids, counts = participant_profiles(native)
    ref = ids.arm.eq("Chemo").to_numpy()
    assert ref.tolist() == [True] * 6 + [False] * 6
    assert result["contrast"]["participantCounts"] == {"reference": 6, "comparison": 6}
    assert result["contrast"]["visitCells"] == {
        "pre": int(counts[ref].sum()),
        "post": int(counts[~ref].sum()),
    }
    assert result["contrast"]["cells"] == counts.sum() == 80313
    assert result["params"]["permutations"] == math.comb(len(ids), ref.sum()) == 924
    assert result["params"]["exact"]
    assert "same participant" in result["overlapError"]
    sets = {}
    for row in (ATLAS / "data/h.all.v2026.2.Hs.symbols.gmt").read_text().splitlines():
        name, _, *members = row.split("\t")
        sets[name] = set(members)
    scores, null = enrichment_null(genes, profiles, ref.sum(), sets)
    assert set(result["ranking"]) == set(genes)
    np.testing.assert_allclose([result["ranking"][g] for g in genes], scores, rtol=2e-8, atol=1e-10)
    all_rows = {row["label"]: row for row in result["rows"]}
    assert set(all_rows) == set(sets)
    normalized = np.empty_like(null)
    for i in range(null.shape[1]):
        for negative in (False, True):
            take = (null[:, i] < 0) == negative
            normalized[take, i] = null[take, i] / np.abs(null[take, i]).mean()
    for i, name in enumerate(sets):
        row = all_rows[name]
        es, nes = null[0, i], normalized[0, i]
        np.testing.assert_allclose([row["es"], row["nes"]], [es, nes], atol=1e-7, rtol=1e-6)
        same = null[:, i][(null[:, i] < 0) == (es < 0)]
        np.testing.assert_allclose(row["pValue"], (np.abs(same) >= abs(es)).mean())
        pool = normalized[(normalized < 0) == (nes < 0)]
        obs = normalized[0][(normalized[0] < 0) == (nes < 0)]
        fdr = (np.abs(pool) >= abs(nes)).mean() / (np.abs(obs) >= abs(nes)).mean()
        np.testing.assert_allclose(row["fdr"], min(1, fdr))
