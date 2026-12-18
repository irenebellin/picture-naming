"""
Supplementary Figure S1: rank of naming- and language-related reference maps relative to each projected cluster.

For each run (02_project_clusters.py), the Euclidean distances from a cluster's projected position to all 506 reference
maps are ranked; a reference map's rank is expressed as a percentile (lower = closer). Points show the median across
runs and lines the 2.5th-97.5th percentile range; the black bar marks the rank of the same map from the position of an
empty (all-zero) map, i.e. the value expected from an uninformative input. Maps are grouped by domain.

Environment: environments/requirements_plotting.txt
Inputs (results/morphospace/): cluster_projection_runs.npy, reference_coordinates.csv, empty_map_position.csv
Output: results/figures/figureS1_reference_map_ranks.{png,pdf,svg}; results/morphospace/reference_map_ranks.csv
"""
import os
import sys
import tempfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402

MAPS = ["naming", "names", "picture", "object_recognition", "word", "words", "lexical", "lexical_decision",
        "phonological", "semantic", "language", "speech_production"]
COL = {"C1": "#1F3A93", "C2": "#F28E1C", "C3": "#1B6B2F", "C4": "#4B2A7B"}       # as in Fig. 6


def setup_font():
    mac = "/System/Library/Fonts/Helvetica.ttc"
    if os.path.exists(mac):
        try:
            from fontTools.ttLib import TTCollection
            tmp = tempfile.mkdtemp()
            for i, face in enumerate(TTCollection(mac).fonts[:2]):
                face.save(f"{tmp}/H{i}.ttf"); fm.fontManager.addfont(f"{tmp}/H{i}.ttf")
        except Exception as e:
            print("could not extract Helvetica:", e)
    mpl.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Nimbus Sans", "Arial", "DejaVu Sans"],
                         "font.size": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none"})


runs = np.load(config.MORPH_OUT / "cluster_projection_runs.npy")                # runs x 4 x 3
ref = pd.read_csv(config.MORPH_OUT / "reference_coordinates.csv")
emb, names = ref[["X", "Y", "Z"]].to_numpy(), ref.Functions.tolist()
empty = pd.read_csv(config.MORPH_OUT / "empty_map_position.csv")[["X", "Y", "Z"]].to_numpy()
n_ref = len(names)

pct = {}                                                                        # map -> runs x 4 percentiles
for t in MAPS:
    j = names.index(t)
    r = np.array([(cdist(run, emb) < cdist(run, emb)[:, [j]]).sum(1) + 1 for run in runs])
    pct[t] = 100 * r / n_ref
de = cdist(empty, emb)[0]
empty_pct = {t: 100 * ((de < de[names.index(t)]).sum() + 1) / n_ref for t in MAPS}

rows = []
for t in MAPS:
    for i, c in enumerate(config.CLUSTERS):
        v = pct[t][:, i]
        rows.append({"map": t, "cluster": c, "median_pct": np.median(v), "p2.5": np.percentile(v, 2.5),
                     "p97.5": np.percentile(v, 97.5), "empty_map_pct": empty_pct[t]})
pd.DataFrame(rows).to_csv(config.MORPH_OUT / "reference_map_ranks.csv", index=False, float_format="%.1f")

setup_font()
mpl.rcParams.update({"font.size": 8})
GROUPS = [("Naming and pictures", ["naming", "names", "picture", "object_recognition"]),
          ("Words and lexical access", ["word", "words", "lexical", "lexical_decision"]),
          ("Language, phonology and speech", ["phonological", "semantic", "language", "speech_production"])]
STEP, GAP = 1.0, 0.9                                   # spacing per map and extra space before each group heading
ypos, y, heads = {}, 0.0, []
for title, maps in GROUPS:
    heads.append((y, title)); y += GAP
    for t in maps:
        ypos[t] = y; y += STEP
fig, ax = plt.subplots(figsize=(150 / 25.4, 130 / 25.4))
offs = np.linspace(-0.3, 0.3, 4)
for i, t in enumerate(MAPS):
    yy = ypos[t]
    if i % 2 == 0:
        ax.axhspan(yy - 0.5, yy + 0.5, color="#F2F2F2", lw=0, zorder=0)
    for k, c in enumerate(config.CLUSTERS):
        v = pct[t][:, k]
        ax.plot([np.percentile(v, 2.5), np.percentile(v, 97.5)], [yy + offs[k]] * 2, color=COL[c], lw=1.0,
                alpha=0.8, zorder=2, solid_capstyle="round")
        ax.scatter(np.median(v), yy + offs[k], s=26, color=COL[c], edgecolors="white", linewidths=0.6, zorder=3)
    ax.plot([empty_pct[t]] * 2, [yy - 0.45, yy + 0.45], color="black", lw=1.2, zorder=4)
for hy, title in heads:
    ax.text(-1, hy + 0.35, title, ha="left", va="center", fontsize=8.5, fontweight="bold", color="0.25")
ax.set_yticks([ypos[t] for t in MAPS]); ax.set_yticklabels([t.replace("_", " ") for t in MAPS])
ax.set_ylim(y - 0.4, -0.2); ax.set_xlim(0, 100)
ax.set_xticks(range(0, 101, 20))
ax.set_xlabel("Rank of the reference map from each cluster (percentile of 506 maps)", labelpad=20)
for x0, x1, tx, txt, ha in ((12, 1, 13, "closer", "left"), (88, 99, 87, "farther", "right")):   # drawn arrows
    ax.annotate("", xy=(x1, -0.075), xytext=(x0, -0.075), xycoords=("data", "axes fraction"),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="0.35", mutation_scale=8))
    ax.text(tx, -0.075, txt, transform=ax.get_xaxis_transform(), ha=ha, va="center", fontsize=7, color="0.35")
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color="0.85", lw=0.5); ax.set_axisbelow(True)
handles = [Line2D([], [], marker="o", color=COL[c], lw=1.0, ms=5, markeredgecolor="white", label=c)
           for c in config.CLUSTERS]
handles.append(Line2D([], [], color="black", lw=1.2, label="empty (all-zero) map"))
ax.legend(handles=handles, loc="lower center", frameon=False, ncol=5, bbox_to_anchor=(0.45, 1.01),
          handletextpad=0.4, columnspacing=1.3)
for ext in ("png", "pdf", "svg"):
    fig.savefig(config.FIG_OUT / f"figureS1_reference_map_ranks.{ext}", dpi=600, bbox_inches="tight")
print("saved", config.FIG_OUT / "figureS1_reference_map_ranks.*")
print(pd.DataFrame(rows).pivot(index="map", columns="cluster", values="median_pct").round(0).loc[MAPS])
print("empty map:", {t: round(v) for t, v in empty_pct.items()})
