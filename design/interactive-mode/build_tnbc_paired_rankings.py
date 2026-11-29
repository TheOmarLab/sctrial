"""Build aggregate GSE169246 gene ranks for the public paired enrichment example.

Use the uncapped GSE169246 v5 H5AD and its paired GEO series matrix. The optional
work directory receives participant-level contrasts for local permutation runs.
Only aggregate gene-level scores are included in the public gzip file.
"""

import argparse
import gzip
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np
from build_tnbc_atlas import ARMS, ATLAS_DATA, POPULATIONS, category, checked_index, validate_visits
from scipy.sparse import csr_matrix

METHOD = "Mean within-participant change in population-specific mean expression, follow-up minus baseline."
UNIT = "log1p(CP10K)"


def visit_counts(values):
    return dict(pre=int(values[0]), post=int(values[1]))


def aggregate(handle, series_matrix):
    if (
        handle["uns/dataset"][()] != b"GSE169246"
        or handle["uns/processing_params/version"][()] != b"v5"
    ):
        raise ValueError("Expected GSE169246 processed cache v5")
    if not isinstance(
        handle["uns/processing_params/max_cells_per_participant_visit"][()], h5py.Empty
    ):
        raise ValueError("The public atlas requires the uncapped cell cohort")
    if set(category(handle, "tissue_type")) != {"t"} or set(
        category(handle, "annotation_source")
    ) != {"publication"}:
        raise ValueError("Expected tumor biopsies and publication annotations")
    if validate_visits(handle, series_matrix) != 24:
        raise ValueError("Expected all 24 GEO-verified biopsies")
    pop = checked_index(category(handle, "cell_type"), [label for _, label in POPULATIONS])
    visit = checked_index(category(handle, "visit"), ["Pre", "Post"])
    arm = checked_index(category(handle, "arm"), ["Chemo", "anti-PDL1+Chemo"]) + 1
    people, person = np.unique(category(handle, "participant_id"), return_inverse=True)
    if len(people) != 12 or len(person) != 141553:
        raise ValueError("Expected the full public 12-participant paired cohort")
    # The public study has fixed treatment assignment for every participant.
    arms = []
    for pid in range(len(people)):
        labels = np.unique(arm[person == pid])
        if len(labels) != 1:
            raise ValueError("Treatment assignment changed within a participant")
        arms.append(labels[0])
    if list(np.bincount(arms, minlength=3)) != [0, 6, 6]:
        raise ValueError("Expected six participants per arm")
    names = handle["var/_index"].asstr()[:]
    if len(set(names)) != len(names) or not all(name.strip() for name in names):
        raise ValueError("The public atlas requires unique nonempty gene symbols")
    layer = handle["layers/log1p_norm"]
    if layer.attrs["encoding-type"] != "csr_matrix" or tuple(layer.attrs["shape"]) != (
        len(person),
        len(names),
    ):
        raise ValueError("Expected aligned CSR log1p(CP10K) expression")
    shape = (len(POPULATIONS), len(people), 2)
    group = np.ravel_multi_index((pop, person, visit), shape)
    counts = np.bincount(group, minlength=int(np.prod(shape))).reshape(shape)
    sums = np.zeros((counts.size, len(names)), dtype=np.float64)
    ptr = layer["indptr"][:]
    for start in range(0, len(person), 1024):
        end = min(start + 1024, len(person))
        a, b = ptr[start], ptr[end]
        values = layer["data"][a:b].astype(np.float64)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("The selected normalized expression must be finite and nonnegative")
        chunk = csr_matrix(
            (values, layer["indices"][a:b], ptr[start : end + 1] - a),
            shape=(end - start, len(names)),
        )
        strata, indices = np.unique(group[start:end], return_inverse=True)
        assignment = csr_matrix(
            (np.ones(len(indices)), (indices, np.arange(len(indices)))),
            shape=(len(strata), len(indices)),
        )
        sums[strata] += (assignment @ chunk).toarray()
    sums = sums.reshape((*shape, len(names)))
    np.divide(sums, counts[..., None], out=sums, where=counts[..., None] > 0)
    return names, np.asarray(arms), counts, sums


def write_contexts(names, arms, counts, means, work_dir):
    contexts = {}
    for pop, (pid, _) in enumerate(POPULATIONS):
        for arm, (aid, _) in enumerate(ARMS):
            mask = np.ones(len(arms), dtype=bool) if arm == 0 else arms == arm
            available = counts[pop, mask]
            included = mask & (counts[pop] > 0).all(axis=1)
            n_pairs = int(included.sum())
            paired_counts = counts[pop, included].sum(axis=0)
            context = dict(
                method=METHOD,
                unit=UNIT,
                population=pid,
                arm=aid,
                participants=n_pairs,
                cells=int(paired_counts.sum()),
                visitCells=visit_counts(paired_counts),
                availableCells=visit_counts(available.sum(axis=0)),
                availableParticipants=visit_counts((available > 0).sum(axis=0)),
                sourceGenes=len(names),
                missingParticipantCells=0,
                includeArtifacts=True,
            )
            contexts[f"{pid}|{aid}"] = context
            if n_pairs < 2:
                context.update(
                    unavailable="Fewer than two complete participant pairs.", indices=[], scores=[]
                )
                continue
            pair_means = means[pop, included]
            eligible = np.flatnonzero(np.any(pair_means > 0, axis=(0, 1)))
            delta = pair_means[:, 1, eligible] - pair_means[:, 0, eligible]
            # sctrial.gsea._finalize_ranking rounds to ten significant digits
            # and orders unresolved ties lexically by gene identifier.
            scores = np.asarray([float(f"{x:.10g}") for x in delta.mean(axis=0)])
            order = np.lexsort((names[eligible], -scores))
            columns = eligible[order]
            ordered_scores = scores[order]
            context.update(
                ties=int(np.sum(ordered_scores[1:] == ordered_scores[:-1])),
                excluded=dict(
                    missingOrAmbiguous=0, unexpressed=len(names) - len(columns), artifacts=0
                ),
                indices=columns.tolist(),
                scores=ordered_scores.tolist(),
            )
            if work_dir:
                meta = {k: v for k, v in context.items() if k not in {"indices", "scores"}}
                meta["genes"] = [
                    dict(gene=names[i], index=int(i), score=float(s))
                    for i, s in zip(columns, ordered_scores)
                ]
                meta["deltas"] = delta[:, order].ravel().tolist()
                (work_dir / f"{pid}--{aid}.json").write_text(
                    json.dumps(meta, separators=(",", ":"), allow_nan=False)
                )
    return contexts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--h5ad", required=True, type=Path)
    ap.add_argument("--series-matrix", required=True, type=Path)
    ap.add_argument("--output", type=Path, default=ATLAS_DATA / "tnbc-paired-rankings.json.gz")
    ap.add_argument(
        "--paired-work-dir",
        type=Path,
        help="Optional external directory for participant-by-gene contrasts",
    )
    args = ap.parse_args()
    if args.paired_work_dir:
        if args.paired_work_dir.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
            ap.error("Choose a paired-work-dir outside the repository")
        args.paired_work_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.h5ad) as handle:
        names, arms, counts, means = aggregate(handle, args.series_matrix)
    contexts = write_contexts(names, arms, counts, means, args.paired_work_dir)
    payload = dict(version=1, accession="GSE169246", genes=names.tolist(), contexts=contexts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        # An empty gzip filename and fixed mtime make the artifact reproducible.
        dest = Path(temp) / "rankings"
        with dest.open("wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as gz:
            gz.write(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8"))
        dest.replace(args.output)


if __name__ == "__main__":
    main()
