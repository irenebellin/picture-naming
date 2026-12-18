"""
All morphospace statistics reported in the Results, from the runs saved by 02_project_clusters.py.
Every measure is computed per run and summarised as the median across runs.

  - pairwise distances between clusters, and each projection's run-to-run displacement from its median
  - neighbourhood overlap (Jaccard index) for the 10, 20 and 30 nearest reference maps
  - proportion of runs in which C1 overlaps less with every other cluster than C2-C4 among themselves (k = 20)
  - distance of each cluster from the empty-map position
  - rank (of 506) and distance of the naming map and related reference maps

Environment: environments/requirements_bcs_original.txt or environments/requirements_plotting.txt
Output: results/morphospace/morphospace_statistics.txt (also printed)
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402

runs = np.load(config.MORPH_OUT / "cluster_projection_runs.npy")              # runs x 4 x 3
ref = pd.read_csv(config.MORPH_OUT / "reference_coordinates.csv")
emb, names = ref[["X", "Y", "Z"]].to_numpy(), ref.Functions.tolist()
empty = pd.read_csv(config.MORPH_OUT / "empty_map_position.csv")[["X", "Y", "Z"]].to_numpy()[0]
CL, PAIRS = config.CLUSTERS, list(itertools.combinations(range(4), 2))
out = []

def say(s=""):
    print(s); out.append(s)

def rng(v):
    return f"{np.min(v):.2f}-{np.max(v):.2f}"

med = np.median(runs, axis=0)
pair_d = np.array([[np.linalg.norm(r[a] - r[b]) for a, b in PAIRS] for r in runs])
disp = np.linalg.norm(runs - med, axis=2)
say(f"runs: {len(runs)}")
say(f"pairwise distance between clusters (median across runs): {rng(np.median(pair_d, 0))}")
say(f"distance between median positions: {rng([np.linalg.norm(med[a] - med[b]) for a, b in PAIRS])}")
say(f"displacement of single runs from the median: median {rng(np.median(disp, 0))}, "
    f"95th percentile {rng(np.percentile(disp, 95, axis=0))}")
say(f"distance from the empty-map position: {', '.join(f'{c} {np.linalg.norm(m - empty):.2f}' for c, m in zip(CL, med))}")

def jaccard(r, k):
    nn = np.argsort(cdist(r, emb), axis=1)[:, :k]
    return [len(set(nn[a]) & set(nn[b])) / len(set(nn[a]) | set(nn[b])) for a, b in PAIRS]

say()
for k in (10, 20, 30):
    jj = np.array([jaccard(r, k) for r in runs])
    say(f"Jaccard k = {k}: median per pair {rng(np.median(jj, 0))} "
        f"(5th-95th pct over runs and pairs {np.percentile(jj, 5):.2f}-{np.percentile(jj, 95):.2f})")
    if k == 20:
        c1, others = jj[:, :3], jj[:, 3:]                  # pairs C1-C2, C1-C3, C1-C4 | C2-C3, C2-C4, C3-C4
        say(f"  runs in which C1 overlaps less with every other cluster than C2-C4 among themselves: "
            f"{100 * np.mean(c1.max(1) < others.min(1)):.0f}%")

say()
de = np.linalg.norm(emb - empty, axis=1)
for t in ("naming", "names", "picture", "pictures", "object", "objects", "word", "words", "language",
          "lexical", "phonological", "semantic", "speech_production"):
    if t not in names:
        continue
    j = names.index(t)
    ranks, dists = [], []
    for r in runs:
        d = cdist(r, emb); ranks.append((d < d[:, [j]]).sum(1) + 1); dists.append(d[:, j])
    say(f"{t:18s} median rank {rng(np.median(ranks, 0))} of {len(names)}; median distance "
        f"{rng(np.median(dists, 0))}; rank from the empty map {(de < de[j]).sum() + 1}")

(config.MORPH_OUT / "morphospace_statistics.txt").write_text("\n".join(out) + "\n")
