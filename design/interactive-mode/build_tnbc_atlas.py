"""Build the full GSE169246 longitudinal tissue atlas from sctrial's v5 cache.

Requires numpy, scipy and h5py. Pass the file made by load_tnbc_zhang without
a participant-visit cell cap and an official GEO series matrix (GSE169246).
The public map contains observed positions and composition. Every retained cell is used.
"""

import argparse
import csv
import gzip
import hashlib
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np

ATLAS_DATA = Path(__file__).resolve().parents[2] / "src/sctrial/interactive/atlas/data"
GEO = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE169246"
MATRIX = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE169nnn/GSE169246/matrix/GSE169246_series_matrix.txt.gz"
POPULATIONS = (
    ("cd8_t", "CD8 T cell"),
    ("cd4_t", "CD4 T cell"),
    ("b_cell", "B cell"),
    ("t_unresolved", "T cell (unresolved)"),
    ("myeloid", "Monocyte/Macrophage"),
    ("plasma", "Plasma cell"),
    ("treg", "Treg"),
    ("nk", "NK cell"),
    ("unassigned", "Unassigned"),
    ("ilc", "ILC"),
    ("dendritic", "Dendritic cell"),
    ("mast", "Mast cell"),
)
ARMS = (("all", "Both arms"), ("chemo", "Paclitaxel"), ("combo", "Atezolizumab + paclitaxel"))
VISITS = (("pre", "Pre-treatment"), ("post", "Follow-up"))


def labels(pairs):
    return [dict(id=i, label=label) for i, label in pairs]


def category(handle, name):
    column = handle["obs"][name]
    codes = column["codes"][:]
    if np.any(codes < 0):
        raise ValueError(f"Missing {name}")
    return column["categories"].asstr()[:][codes]


def checked_index(values, order):
    if set(values) != set(order):
        raise ValueError(f"Unexpected categories: {set(values) ^ set(order)}")
    return np.array([order.index(name) for name in values], dtype=np.uint8)


def validate_visits(handle, series_matrix):
    with gzip.open(series_matrix, "rt") as f:
        rows = [r for r in csv.reader(f, delimiter="\t") if r and r[0].startswith("!Sample_")]
    names = next(r[1:] for r in rows if r[0] == "!Sample_title")
    public = {}
    for key in ("treatment", "group", "tissue"):
        row = next(
            r for r in rows if r[0] == "!Sample_characteristics_ch1" and r[1].startswith(key + ": ")
        )
        public[key] = dict(zip(names, [v.removeprefix(key + ": ") for v in row[1:]], strict=True))
    samples, arms, visits, sites = (
        category(handle, n) for n in ("sample_id", "arm", "visit", "biopsy_site")
    )
    mapped = set(zip(samples, arms, visits, sites, strict=True))
    for sample, arm, visit, site in mapped:
        if not (
            public["treatment"][sample].lower() == arm.lower()
            and public["group"][sample].lower().startswith(visit.lower())
            and public["tissue"][sample] == site
        ):
            raise ValueError(f"GEO sample metadata disagrees with the cached object for {sample}")
    return len(mapped)


def build(args, temp):
    with h5py.File(args.h5ad) as h:
        if h["uns/dataset"][()] != b"GSE169246" or h["uns/processing_params/version"][()] != b"v5":
            raise ValueError("Expected GSE169246 processed cache v5")
        if not isinstance(
            h["uns/processing_params/max_cells_per_participant_visit"][()], h5py.Empty
        ):
            raise ValueError("Expected an uncapped cell count")
        if set(category(h, "tissue_type")) != {"t"} or set(category(h, "annotation_source")) != {
            "publication"
        }:
            raise ValueError("Unexpected tissue or annotation source")
        verified_samples = validate_visits(h, args.series_matrix)
        pops = checked_index(category(h, "cell_type"), [p for _, p in POPULATIONS])
        arms = checked_index(category(h, "arm"), ["Chemo", "anti-PDL1+Chemo"]) + 1
        visits = checked_index(category(h, "visit"), ["Pre", "Post"])
        _, people = np.unique(category(h, "participant_id"), return_inverse=True)
        xy = h["obsm/X_umap"][:].astype(np.float64)
        if not np.all(np.isfinite(xy)) or xy.shape != (len(people), 2):
            raise ValueError("Incomplete cell coordinates")
    minima = xy.min(axis=0)
    maxima = xy.max(axis=0)
    coordinates = np.rint((xy - minima) / (maxima - minima) * 65535).astype("<u2")
    stride = 7
    records = np.zeros((len(xy), stride), dtype=np.uint8)
    records[:, :4] = coordinates.view(np.uint8).reshape(-1, 4)
    records[:, 4:7] = np.column_stack([pops, arms, visits])
    # Sort by public display attributes rather than preserving sample/barcode order.
    order = np.lexsort((coordinates[:, 1], coordinates[:, 0], pops, visits, arms))
    records[order].tofile(temp / "map.bin")

    groups = []
    pairs_by_arm = {}
    for arm, (arm_id, _) in enumerate(ARMS):
        arm_mask = (arms == arm) if arm else np.ones(len(arms), dtype=bool)
        in_arm = np.unique(people[arm_mask])
        pairs_by_arm[arm_id] = len(in_arm)
        captures = {
            (int(person), visit): np.flatnonzero((people == person) & (visits == visit))
            for person in in_arm
            for visit in range(2)
        }
        if any(not len(cells) for cells in captures.values()):
            raise ValueError("Complete paired visits required")
        denominators = [int((arm_mask & (visits == v)).sum()) for v in range(2)]
        for pop, (pop_id, _) in enumerate(POPULATIONS):
            paired = []
            for person in in_arm:
                pair = {}
                for visit, (visit_id, _) in enumerate(VISITS):
                    capture = captures[int(person), visit]
                    within = capture[pops[capture] == pop]
                    pair[visit_id] = dict(
                        cells=len(within),
                        totalCells=len(capture),
                        fraction=len(within) / len(capture),
                    )
                paired.append(pair)
            for visit, (visit_id, _) in enumerate(VISITS):
                ix = np.flatnonzero(arm_mask & (visits == visit) & (pops == pop))
                n = len(ix)
                individual = [r[visit_id] for r in paired if r[visit_id]["cells"]]
                groups.append(
                    dict(
                        arm=arm_id,
                        visit=visit_id,
                        population=pop_id,
                        cells=n,
                        totalCells=denominators[visit],
                        participants=len(individual),
                        totalParticipants=len(in_arm),
                        fraction=n / denominators[visit],
                        participantPairs=paired,
                        signals={},
                    )
                )
        for visit, denominator in zip(VISITS, denominators, strict=True):
            assert (
                sum(g["cells"] for g in groups if g["arm"] == arm_id and g["visit"] == visit[0])
                == denominator
            )

    assert (
        len(xy) == 141553
        and verified_samples == 24
        and pairs_by_arm == {"all": 12, "chemo": 6, "combo": 6}
    )
    study = dict(
        title="Triple-negative breast cancer",
        accession="GSE169246",
        citation="Zhang et al., Cancer Cell, 2021",
        doi="https://doi.org/10.1016/j.ccell.2021.09.010",
        url=GEO,
        cells=len(xy),
        participants=len(np.unique(people)),
        samples=verified_samples,
        tissue="CD45+ cells from paired tumor biopsies",
        scope="All cells retained in the 12-participant paired tumor-biopsy cohort processed with sctrial. The original study also profiled blood and additional participants.",
        annotation="sctrial grouped the authors’ published Table S2 RNA clusters by lineage. Unassigned and unresolved cells contribute to each capture denominator.",
        embedding="Joint UMAP of normalized RNA expression across the displayed cohort, computed by sctrial using 2,000 highly variable genes, 30 PCs and 15 neighbors.",
        geoSampleMetadata=MATRIX,
        processing="https://github.com/TheOmarLab/sctrial/blob/c4a9da8/src/sctrial/datasets.py",
        inputCacheVersion="v5",
    )
    map_info = dict(
        rows=len(xy),
        stride=stride,
        featureIds=[],
        xDomain=[minima[0], maxima[0]],
        yDomain=[minima[1], maxima[1]],
        sha256=hashlib.sha256((temp / "map.bin").read_bytes()).hexdigest(),
    )
    with (temp / "study.json").open("w", encoding="utf-8") as out:
        json.dump(
            dict(
                study=study,
                arms=labels(ARMS),
                visits=labels(VISITS),
                populations=labels(POPULATIONS),
                features=[],
                groups=groups,
                map=map_info,
            ),
            out,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
    print(
        f"{len(xy):,} cells, {len(groups)} groups, {verified_samples} verified biopsies"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h5ad", type=Path)
    cli.add_argument("series_matrix", type=Path, help=f"Official GEO metadata from {MATRIX}")
    cli.add_argument("--output", type=Path, default=ATLAS_DATA)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as directory:
        stage = Path(directory)
        build(args, stage)
        for name in ("map.bin", "study.json"):
            (stage / name).replace(args.output / name)
