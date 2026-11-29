"""Validate signed GSEA and its empirical null against independent dense running sums."""

import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ATLAS = Path(__file__).resolve().parents[1] / "src/sctrial/interactive/atlas"


@pytest.mark.parametrize("weight", [0, 1, 1.5, 2])
def test_weighted_prerank_signed_normalization_and_pooled_fdr(weight):
    node = shutil.which("node")
    if not node:
        pytest.skip("Requires Node to run the browser's ES module")
    # A reproducible non-expression ranking, derived from annotations in the entire
    # published human Hallmark release. No participants or measurements are fabricated.
    gmt = (ATLAS / "data/h.all.v2026.2.Hs.symbols.gmt").read_text()
    sets = []
    counts = Counter()
    for row in gmt.splitlines():
        label, _, *members = row.split("\t")
        sets.append({"label": label, "members": members})
        counts.update(set(members))
    center = sum(counts.values()) / len(counts)
    ordered = sorted(counts, key=lambda g: (-counts[g], g))
    ranking = [{"gene": g, "score": counts[g] - center} for g in ordered]
    weights = np.abs([row["score"] for row in ranking]) ** weight
    index = {g: i for i, g in enumerate(ordered)}

    def dense_walk(hits):
        increments = np.full(len(ordered), -1 / (len(ordered) - len(hits)))
        increments[hits] = weights[hits] / weights[hits].sum()
        running = increments.cumsum()
        top, bottom = running.argmax(), running.argmin()
        peak = top if running[top] > -running[bottom] else bottom
        leading = hits[hits <= peak] if running[peak] > 0 else hits[hits > peak]
        return running, peak, [ordered[i] for i in leading]

    positions = [np.array(sorted(index[g] for g in set(s["members"]))) for s in sets]
    observed = [dense_walk(hits) for hits in positions]
    # These are the analytical competitive-null draws: uniform gene sets of
    # identical overlap in the full observed list. Use an independent RNG and walk.
    rng = np.random.default_rng(937)
    nulls = {}
    for k in sorted({len(hits) for hits in positions}):
        draws = []
        for _ in range(127):
            running, peak, _ = dense_walk(np.sort(rng.choice(len(ordered), k, replace=False)))
            draws.append(float(running[peak]))
        nulls[str(k)] = draws
    command = """
      import {readFileSync} from 'node:fs';
      const source = readFileSync(process.argv[1]);
      const api = await import('data:text/javascript;base64,' + source.toString('base64'));
      const {ranking, sets, nulls, weight} = JSON.parse(readFileSync(0, 'utf8'));
      const options = {permutations:127, seed:0, weight};
      const result = await api.runPrerankedGSEA(ranking, sets, options);
      const repeat = await api.runPrerankedGSEA(ranking, [...sets].reverse(), options);
      if (JSON.stringify(result.rows) !== JSON.stringify(repeat.rows)) throw Error('Set-order dependence');
      const rows = result.rows;
      const fixed = new Map(Object.entries(nulls).map(([k, values]) => [Number(k), values]));
      api.finishGsea(rows, fixed);
      const example = rows.find(r => r.es < 0) || rows[0];
      // A null with no same-sign draws cannot normalize the observed ES.
      fixed.set('oneSign', fixed.get(example.nullKey).filter(v => (v<0)!==(example.es<0)));
      const invalid = {...example, nullKey:'oneSign'};
      const extra = api.finishGsea([...rows.map(r=>({...r})), invalid], fixed);
      const details = sets.map(s => {
        const x=api.gseaCurve(ranking,s, {weight});
        return {label:s.label,runningAtPeak:x.running[x.peakRank-1], end:x.running.at(-1)};
      });
      console.log(JSON.stringify({rows,extra,details,audit:result.audit}));
    """
    result = subprocess.run(
        [node, "--input-type=module", "-e", command, str(ATLAS / "preranked-gsea.js")],
        input=json.dumps({"ranking": ranking, "sets": sets, "nulls": nulls, "weight": weight}),
        text=True,
        capture_output=True,
        check=True,
    )
    out = json.loads(result.stdout)
    assert out["audit"]["tested"] == len(sets)
    assert out["extra"][-1]["nes"] is None and out["extra"][-1]["fdr"] is None
    assert out["extra"][:-1] == out["rows"]
    by_name = {s["label"]: s for s in out["rows"]}
    ref_nes, pooled = [], []
    for s, hits, (running, peak, leading), curve in zip(sets, positions, observed, out["details"]):
        got = by_name[s["label"]]
        np.testing.assert_allclose(got["es"], running[peak], atol=1e-11)
        assert got["peakRank"] == peak + 1
        assert got["leadingEdge"] == leading
        np.testing.assert_allclose(
            [curve["runningAtPeak"], curve["end"]], [running[peak], 0], atol=1e-11
        )
        vals = np.array(nulls[str(len(hits))])
        for is_negative in (False, True):
            portion = vals[(vals < 0) == is_negative]
            if len(portion):
                pooled.extend(portion / np.abs(portion).mean())
        same_sign = vals[(vals < 0) == (running[peak] < 0)]
        nes = running[peak] / np.abs(same_sign).mean()
        ref_nes.append(nes)
        np.testing.assert_allclose(got["nes"], nes, atol=1e-11)
        np.testing.assert_allclose(got["pValue"], (np.abs(same_sign) >= abs(running[peak])).mean())
    ref_nes, pooled = np.array(ref_nes), np.array(pooled)
    assert (ref_nes < 0).any() and (ref_nes > 0).any()
    for s, nes in zip(sets, ref_nes):
        observed_sign = np.abs(ref_nes[(ref_nes < 0) == (nes < 0)])
        null_sign = np.abs(pooled[(pooled < 0) == (nes < 0)])
        expected = min(1, (null_sign >= abs(nes)).mean() / (observed_sign >= abs(nes)).mean())
        np.testing.assert_allclose(by_name[s["label"]]["fdr"], expected)


def test_exact_within_participant_swaps_on_recorded_tnbc_means():
    node = shutil.which("node")
    if not node:
        pytest.skip("Requires Node to run the browser's ES module")
    study = json.loads((ATLAS / "data/study.json").read_text())
    group = next(
        g
        for g in study["groups"]
        if (g["population"], g["arm"], g["visit"]) == ("mast", "combo", "pre")
    )
    pairs = [p for p in group["participantPairs"] if p["pre"]["cells"] and p["post"]["cells"]]
    assert len(pairs) == 3
    # Use every expressed gene with published participant/visit means in this population.
    genes = [
        f["id"]
        for f in study["features"]
        if f["kind"] == "gene"
        and any(p[v]["signals"][f["id"]] > 0 for p in pairs for v in ("pre", "post"))
    ]
    deltas = np.array(
        [[p["post"]["signals"][g] - p["pre"]["signals"][g] for g in genes] for p in pairs]
    )
    observed = np.array([float(f"{x:.10g}") for x in deltas.mean(axis=0)])
    order = np.lexsort((genes, -observed))
    ranking = [{"gene": genes[i], "score": observed[i]} for i in order]
    sets = []
    expected = {}
    for line in (ATLAS / "data/h.all.v2026.2.Hs.symbols.gmt").read_text().splitlines():
        label, _, *members = line.split("\t")
        sets.append({"id": label, "label": label, "members": members})
        matched = np.isin(genes, members)
        if not (0 < matched.sum() < len(genes)):
            continue
        scores = []
        for assignment in range(2 ** len(pairs)):
            signs = [(-1 if assignment & 1 << i else 1) for i in range(len(pairs))]
            mean = np.array(
                [float(f"{x:.10g}") for x in (deltas * np.array(signs)[:, None]).mean(axis=0)]
            )
            idx = np.lexsort((genes, -mean))
            hit = matched[idx]
            increments = np.full(len(genes), -1 / (~hit).sum())
            increments[hit] = np.abs(mean[idx][hit]) / np.abs(mean[idx][hit]).sum()
            running = increments.cumsum()
            scores.append(running.max() if running.max() > -running.min() else running.min())
        expected[label] = np.array(scores)
    command = """
      import {readFileSync} from 'node:fs';
      const toModule = code => 'data:text/javascript;base64,' + Buffer.from(code).toString('base64');
      const common = toModule(readFileSync(process.argv[1]));
      const paired = readFileSync(process.argv[2], 'utf8').replace('./preranked-gsea.js',common);
      const {runVisitSwapGsea} = await import(toModule(paired));
      const {genes,deltas,sets} = JSON.parse(readFileSync(0,'utf8'));
      console.log(JSON.stringify(runVisitSwapGsea({genes,participants:3,deltas:deltas.flat()},sets,
        {minSize:1,maxSize:genes.length,permutations:8})));
    """
    files = [str(ATLAS / f) for f in ["preranked-gsea.js", "paired-gsea.js"]]
    run = subprocess.run(
        [node, "--input-type=module", "-e", command, *files],
        input=json.dumps({"genes": ranking, "deltas": deltas[:, order].tolist(), "sets": sets}),
        text=True,
        capture_output=True,
        check=True,
    )
    output = json.loads(run.stdout)
    assert output["parameters"]["exact"] and output["parameters"]["permutations"] == 8
    assert {row["label"] for row in output["rows"]} == set(expected)
    normalized = []
    for row in output["rows"]:
        null = expected[row["label"]]
        nes = null.copy()
        for negative in (True, False):
            take = (null < 0) == negative
            if take.any():
                nes[take] /= np.abs(null[take]).mean()
        normalized.append(nes)
        same_sign = null[(null < 0) == (null[0] < 0)]
        np.testing.assert_allclose([row["es"], row["nes"]], [null[0], nes[0]], atol=1e-12)
        assert row["nominalHits"] == (np.abs(same_sign) >= abs(null[0])).sum()
        assert row["nominalDenominator"] == len(same_sign)
    population = np.array(normalized)
    for row, obs in zip(output["rows"], population[:, 0]):
        ref = np.abs(population[(population < 0) == (obs < 0)])
        obs_group = np.abs(population[:, 0][(population[:, 0] < 0) == (obs < 0)])
        ratio = (ref >= abs(obs)).mean() / (obs_group >= abs(obs)).mean()
        np.testing.assert_allclose(row["fdr"], min(1, ratio))
