"""Check browser participant summaries and fitted worksheet models against the native TNBC H5AD."""

import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import test_interactive_atlas as atlas
from scipy import sparse

from sctrial.interactive._fit import fit_scores
from sctrial.interactive._study import cell_distributions, read_elem

chromium_browser = atlas.browser
ATLAS = Path(__file__).resolve().parents[1] / "src/sctrial/interactive/atlas"


def native_cells(path, features):
    with h5py.File(path) as h5:
        obs = read_elem(h5["obs"])
        matrix = h5["layers/log1p_norm"]
        vars_ = h5["var/_index"].asstr()[:]
        hallmarks = (ATLAS / "data/h.all.v2026.2.Hs.symbols.gmt").read_text().splitlines()
        group = next(row for row in hallmarks if row.startswith("HALLMARK_APOPTOSIS\t"))
        members = set(group.split("\t")[2:])
        gene_col = np.flatnonzero(vars_ == "GZMB")
        pathway_cols = np.flatnonzero(np.isin(vars_, list(members)))
        ptr = matrix["indptr"][:]
        gene = np.zeros(len(obs))
        pathway = np.zeros(len(obs))
        for start in range(0, len(obs), 1024):
            end = min(start + 1024, len(obs))
            take = slice(ptr[start], ptr[end])
            chunk = sparse.csr_matrix(
                (matrix["data"][take], matrix["indices"][take], ptr[start : end + 1] - ptr[start]),
                shape=(end - start, len(vars_)),
                dtype=np.float64,
            )
            gene[start:end] = chunk[:, gene_col].toarray().ravel()
            pathway[start:end] = np.asarray(chunk[:, pathway_cols].sum(axis=1)).ravel() / len(
                pathway_cols
            )
    frame = pd.DataFrame(
        {
            "participant": obs.participant_id,
            "arm": obs.arm,
            "visit": obs.visit,
            "population": obs.cell_type,
        }
    )
    data = {
        "GZMB": gene,
        "HALLMARK_APOPTOSIS": pathway,
        "total_counts": obs.total_counts.astype(float),
    }
    for f in features:
        frame[f["id"]] = data[f["inputName"]]
    return frame


def test_worksheet_models_and_histograms_on_complete_tnbc(chromium_browser):
    path = os.environ.get("SCTRIAL_TEST_TNBC_H5AD")
    if not path:
        pytest.skip("Set SCTRIAL_TEST_TNBC_H5AD to run against the full native TNBC H5AD.")
    with atlas.serve() as (server, _), chromium_browser.new_context() as context:
        page = context.new_page()
        page.goto(server.origin)
        page.evaluate("""() => {
          const input = document.createElement('input');
          input.type = 'file'; input.id = 'participantSource'; document.body.append(input);
        }""")
        page.locator("#participantSource").set_input_files(path)
        out = page.evaluate("""async () => {
          const base = document.querySelector('script[src$="app.js"]').src;
          const api = await import(new URL('./participant-study.js',base));
          const {loadCollection} = await import(new URL('./pathway-catalog.js',base));
          const set = (await loadCollection('Hs:h.all')).find(s => s.label === 'HALLMARK_APOPTOSIS');
          const worker = new Worker(new URL('./import-worker.js',base),{type:'module'});
          let seq = 0;
          function request(type,args) {
            return new Promise((resolve,reject) => {
              const id = ++seq;
              worker.onmessage = ({data}) => {
                if(data.id !== id || data.progress) return;
                if(data.error) reject(Error(data.error)); else resolve(data.result);
              };
              worker.onerror = e => reject(Error(e.message));
              worker.postMessage({id,type,...args});
            });
          }
          try {
            await request('open',{file:document.querySelector('#participantSource').files[0]});
            const config = {visit:'visit',population:'cell_type',participant:'participant_id',arm:'arm',
              baseline:'Pre',followup:'Post',embedding:'X_umap',layer:'layers/log1p_norm',normalization:'log1p'};
            const {study} = await request('build',{config});
            const library = {request,allGenes:['GZMB'],pathways:[set]};
            const {scoreColumns} = await api.participantCatalog({study},library);
            const payload = await api.buildParticipantStudy({study},library,{
              scoreColumns:['total_counts'],features:[{id:'GZMB',label:'GZMB',kind:'gene'},{...set,kind:'pathway'}]});
            const fractions = await api.buildParticipantStudy({study},library,{features:[],scoreColumns:[]});
            const fits = [];
            for (const design of ['paired','cross','did']) {
              const spec = {design,arm:'anti-PDL1+Chemo',reference:'Chemo',baseline:'Pre',visit:'Post',
                population:'All cells'};
              fits.push([spec, await api.fitParticipantStudy(payload,spec)]);
              const restricted = {...spec,population:'B cell', participants:payload.participants
                .map(p=>p.id).filter(id=>id!=='P005')};
              fits.push([restricted,await api.fitParticipantStudy(payload,restricted)]);
            }
            return {payload,fits,scoreColumns,fractionRows:fractions.observations};
          } finally {worker.terminate();}
        }""")
    assert "total_counts" in out["scoreColumns"]
    study = out["payload"]
    frame = native_cells(path, study["features"])
    assert len(frame) == 141553
    ids = [f["id"] for f in study["features"]]
    keys = ["participant", "arm", "visit", "population"]
    pooled = frame.copy()
    pooled["population"] = "All cells"
    all_cells = pd.concat([frame, pooled], ignore_index=True)
    groups = all_cells.groupby(keys, observed=True, sort=False)
    summary = groups[ids].mean().reset_index()
    summary["cells"] = groups.size().to_numpy()
    counts = summary.set_index(keys)["cells"].to_dict()
    by = summary.set_index(keys)[ids]
    assert len(study["observations"]) == len(summary)
    for row in study["observations"]:
        key = (row["id"], row["arm"], row["visit"], row["population"])
        assert row["cells"] == counts[key]
        np.testing.assert_allclose(
            [row["scores"][k] for k in ids], by.loc[key], rtol=2e-11, atol=1e-10
        )
    expected = cell_distributions(frame, ids)

    def distributions(payload):
        return {
            (g["arm"], g["visit"], g["population"]): (g["bins"], g["zeros"])
            for g in payload["groups"]
        }

    assert distributions(study["cellDistributions"]) == distributions(expected)
    np.testing.assert_allclose(
        list(study["cellDistributions"]["features"].values()), list(expected["features"].values())
    )
    for row in out["fractionRows"]:
        key = (row["id"], row["arm"], row["visit"], row["population"])
        assert row["cells"] == counts.get(key, 0)
        expected_pct = 100 * row["cells"] / counts[(*key[:3], "All cells")]
        assert row["scores"]["cell-fraction"] == pytest.approx(expected_pct)
    for spec, actual in out["fits"]:
        original = fit_scores(study, summary, spec)
        assert [r["id"] for r in actual["rows"]] == [r["id"] for r in original["rows"]]
        for row, reference in zip(actual["rows"], original["rows"], strict=True):
            for name in [
                "estimate",
                "se",
                "lo",
                "hi",
                "p",
                "q",
                "n",
                "nFirst",
                "nOther",
                "covariance",
            ]:
                if reference[name] is None or name == "covariance":
                    assert row[name] == reference[name]
                else:
                    assert row[name] == pytest.approx(reference[name], rel=1e-8, abs=2e-12)
