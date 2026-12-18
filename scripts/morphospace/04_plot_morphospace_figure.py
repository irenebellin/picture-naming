"""
Figure 6: projection of the four ALE naming clusters into the brain-cognition morphospace.

a) Full morphospace viewed along latent dimensions 2 and 3 of the 3-D embedding (the view in which the branches of
   Pacella et al., 2024, Fig. 1B are separated). Reference maps in light grey, branches labelled with the cognitive
   domains used by Pacella et al.; the clusters as diamonds (C1 dark blue, C2 orange, C3 dark green, C4 dark purple)
   at their median position over 100 runs; a black star marks the Neurosynth 'naming' map. A magnified inset shows
   the cluster region, with a cross where an empty (all-zero) map projects.
b) 2 x 2 zoomed views, each centred on one cluster: its 15 nearest reference maps (Euclidean distance in the 3-D
   embedding) highlighted and labelled; all four views at the same scale.

Fonts: Helvetica and, for panel titles, Canela Text (macOS system fonts); other systems fall back to the defaults.

Environment: environments/requirements_plotting.txt
Inputs (results/morphospace/, from 02_project_clusters.py): reference_coordinates.csv, cluster_positions.csv,
  empty_map_position.csv
Outputs: results/figures/figure6_morphospace.{png,pdf,svg,tif}; results/morphospace/nearest15_per_cluster.csv,
  neighbourhood_overlap_k15.csv, cluster_distances_medians.csv
"""
import itertools
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec
from matplotlib.patches import ConnectionPatch
from scipy.spatial.distance import cdist
from adjustText import adjust_text

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402

BCS_FILE = config.MORPH_OUT / "reference_coordinates.csv"     # unrounded; BCS_3D.csv has 3 sig. figures
CLUSTER_FILE = config.MORPH_OUT / "cluster_positions.csv"
EMPTY_FILE = config.MORPH_OUT / "empty_map_position.csv"
OUT_DIR = config.MORPH_OUT

K = 15                                   # nearest reference maps per cluster
DIM_X, DIM_Y = "Y", "Z"                  # BCS columns shown: latent dimension 2 (x) and 3 (y)
AXIS_NAMES = ("Latent 2", "Latent 3")
CLUSTERS = ["C1", "C2", "C3", "C4"]
COL = {"C1": "#1F3A93",                  # dark blue
       "C2": "#F28E1C",                  # orange
       "C3": "#1B6B2F",                  # dark green
       "C4": "#4B2A7B"}                  # dark purple
REF = "#D9D9D9"                          # light grey for reference maps
REF_EDGE = "#BDBDBD"
BRANCH_GREY = "#4D4D4D"

# Branch names as in Pacella et al. (2024) Fig. 1; marker maps sit at each branch tip in the BCS
BRANCHES = {
    "Language": ["language", "sentences", "semantic", "syntactic", "comprehension"],
    "Memory": ["episodic_memory", "autobiographical", "retrieval", "memories", "episodic"],
    "Decision-Making": ["reward", "monetary", "anticipation", "motivation", "rewards"],
    "Mentalising": ["mentalizing", "tom", "theory_mind", "beliefs", "social"],
    "Emotion": ["fear", "fearful", "affective", "emotional", "fearful_faces"],
    "Somatosensory": ["somatosensory", "primary_somatosensory", "pain", "painful", "secondary_somatosensory"],
    "Motor": ["motor", "movement", "finger", "hand", "sensorimotor"],
    "Action": ["action_observation", "action", "actions", "grasping", "imitation"],
    "Attention": ["attention", "spatial_attention", "saccades", "eye_fields", "attentional"],
    "Working Memory": ["working_memory", "demands"],
    "Visual Perception": ["objects", "object_recognition", "primary_visual", "early_visual", "visual"],
    "Auditory": ["auditory", "listening", "sounds", "speech_perception", "acoustic"],
}

# cluster label offsets (points) in the panel A inset; C2-C4 nearly coincide, so all get leader lines
LABEL_OFFSET = {"C1": (-16, 16), "C2": (24, -16), "C3": (6, 22), "C4": (-20, -18)}
# inset: magnified view of the cluster region, drawn in an empty part of panel A
INSET_BOX = [0.78, 0.00, 0.22, 0.30]    # axes fraction: x, y, width, height (empty lower-right area)
INSET_HALF_X = 0.24                     # half-width of the magnified window (latent 2); height follows panel A scale
DRAW_ORDER = ["C1", "C4", "C3", "C2"]   # C2 drawn last so it sits on top where C2-C4 overlap


def use_helvetica():
    """Register Helvetica (regular + bold) from the macOS collection; matplotlib reads only face 0 of a .ttc."""
    ttc = Path("/System/Library/Fonts/Helvetica.ttc")
    if not ttc.exists():
        print("Helvetica not found; falling back to the default sans-serif font")
        return "sans-serif"
    from fontTools.ttLib import TTCollection
    tmp = Path(tempfile.mkdtemp())
    for i, face in enumerate(TTCollection(str(ttc)).fonts[:2]):   # 0 = Regular, 1 = Bold
        path = tmp / f"Helvetica_{i}.ttf"
        face.save(str(path))
        font_manager.fontManager.addfont(str(path))
    return "Helvetica"


def panel_font():
    """Canela Text Regular, the font of the panel titles in the other figures (Keynote). macOS ships it as a
    downloadable system font; falls back to the default serif if it is not on this machine."""
    from matplotlib.font_manager import FontProperties
    for ttc in sorted(Path("/System/Library/AssetsV2").glob("com_apple_MobileAsset_Font*/*/AssetData/CanelaText.ttc")):
        from fontTools.ttLib import TTCollection
        path = Path(tempfile.mkdtemp()) / "CanelaText-Regular.ttf"
        TTCollection(str(ttc)).fonts[0].save(str(path))          # face 0 = Canela Text Regular
        return FontProperties(fname=str(path))
    print("Canela Text not found; panel titles use the default serif font")
    return FontProperties(family="serif")


PANEL_TITLES = {"a": "Brain–cognition morphospace", "b": "Nearest reference maps"}

mpl.rcParams.update({"font.family": use_helvetica(), "font.size": 8, "axes.linewidth": 0.6,
                     "svg.fonttype": "none", "pdf.fonttype": 42})


def load():
    bcs = pd.read_csv(BCS_FILE, encoding="utf-8-sig")
    bcs = bcs.rename(columns={bcs.columns[0]: "Functions"})
    bcs["Functions"] = bcs["Functions"].str.strip()
    cl = pd.read_csv(CLUSTER_FILE)
    cl["Cluster"] = cl["Cluster"].astype(str).str.strip()
    cl = cl.set_index("Cluster").loc[CLUSTERS].reset_index()
    return bcs, cl


def neighbours(bcs, cl):
    d = cdist(cl[["X", "Y", "Z"]].to_numpy(), bcs[["X", "Y", "Z"]].to_numpy())
    rows, nn = [], {}
    for i, c in enumerate(CLUSTERS):
        idx = np.argsort(d[i])[:K]
        nn[c] = idx
        for r, j in enumerate(idx, 1):
            rows.append({"Cluster": c, "Rank": r, "Function": bcs.Functions[j], "Distance_3D": d[i, j]})
    return nn, pd.DataFrame(rows)


def overlap_tables(nn, cl, bcs):
    ov = []
    for a, b in itertools.combinations(CLUSTERS, 2):
        sa, sb = set(nn[a]), set(nn[b])
        shared = sorted(bcs.Functions[list(sa & sb)])
        ov.append({"Pair": f"{a}-{b}", "Shared": len(sa & sb),
                   "Jaccard": len(sa & sb) / len(sa | sb), "Shared_functions": "; ".join(shared)})
    xyz = cl.set_index("Cluster")[["X", "Y", "Z"]]
    dist = pd.DataFrame(cdist(xyz, xyz), index=CLUSTERS, columns=CLUSTERS)
    return pd.DataFrame(ov), dist


def axis_reference(ax):
    """L-shaped arrows in the lower-left corner naming the two latent dimensions; each arrow is exactly as
    long as its label, which runs alongside it."""
    renderer = ax.figure.canvas.get_renderer()
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    box = ax.get_window_extent(renderer)
    px_x, px_y = (x1 - x0) / box.width, (y1 - y0) / box.height        # data units per pixel
    ox, oy = x0 + 0.035 * (x1 - x0), y0 + 0.06 * (y1 - y0)
    th = ax.text(0, 0, AXIS_NAMES[0], ha="center", va="top", fontsize=7)
    tv = ax.text(0, 0, AXIS_NAMES[1], ha="right", va="center", rotation=90, fontsize=7)
    lx = th.get_window_extent(renderer).width * px_x
    ly = tv.get_window_extent(renderer).height * px_y
    th.set_position((ox + lx / 2, oy - 0.015 * (y1 - y0)))
    tv.set_position((ox - 0.008 * (x1 - x0), oy + ly / 2))
    kw = dict(arrowstyle="-|>", lw=0.9, color="0.2", mutation_scale=8, shrinkA=0, shrinkB=0)
    ax.annotate("", (ox + lx, oy), (ox, oy), arrowprops=kw)
    ax.annotate("", (ox, oy + ly), (ox, oy), arrowprops=kw)


def branch_labels(ax, bcs):
    """Label each branch just beyond its tip, pushed outward from the centre of the morphospace."""
    centre = bcs[[DIM_X, DIM_Y]].median().to_numpy()
    span = np.ptp(bcs[[DIM_X, DIM_Y]].to_numpy(), axis=0)
    texts = []
    for name, terms in BRANCHES.items():
        tip = bcs.loc[bcs.Functions.isin(terms), [DIM_X, DIM_Y]].mean().to_numpy()
        v = (tip - centre) / span
        v /= np.linalg.norm(v)
        pos = tip + v * span * 0.045
        ha = "left" if v[0] > 0.35 else "right" if v[0] < -0.35 else "center"
        va = "bottom" if v[1] > 0.35 else "top" if v[1] < -0.35 else "center"
        texts.append(ax.text(*pos, name, ha=ha, va=va, fontsize=8, color=BRANCH_GREY, zorder=8))
    return texts


def diamond(ax, row, size=95, label=True, z=6):
    c = row.Cluster
    ax.scatter(row[DIM_X], row[DIM_Y], marker="D", s=size, c=COL[c], edgecolors="white",
               linewidths=0.9, zorder=z)
    if label:
        return ax.annotate(c, (row[DIM_X], row[DIM_Y]), xytext=LABEL_OFFSET[c], textcoords="offset points",
                           fontsize=8.5, fontweight="bold", color=COL[c], zorder=9, ha="center", va="center",
                           bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"),
                           arrowprops=dict(arrowstyle="-", lw=0.6, color=COL[c], shrinkA=4, shrinkB=3))


def _cross(a, b, c, d):
    """True if segments ab and cd intersect."""
    def orient(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return orient(a, b, c) != orient(a, b, d) and orient(c, d, a) != orient(c, d, b)


def place_labels(ax, renderer, pts, names, obstacles, colour, fontsize=6.2, n_keep_clear=0):
    """Collision-free labels: for each point, try positions on rings around it (nearest first) and accept the
    first whose text box clears every dot, the diamond, earlier labels and their leader lines.
    pts: (n, 2) data coords; obstacles: list of (x, y, radius_pt) in data coords / points."""
    to_px = ax.transData.transform
    pt = ax.figure.dpi / 72.0                                  # pixels per point
    obs = np.array([(*to_px((x, y)), r * pt) for x, y, r in obstacles])
    bbox_ax = ax.get_window_extent(renderer)
    pad = 0.6 * pt                                         # clear gap kept around every label
    placed, segments, failed = [], [], 0
    texts = [ax.text(0, 0, n, fontsize=fontsize, color=colour, ha="center", va="center", zorder=7)
             for n in names]
    sizes = [(t.get_window_extent(renderer).width, t.get_window_extent(renderer).height) for t in texts]
    P = to_px(pts)
    # most crowded points first, so they get the closest free spots
    crowd = [(np.hypot(*(obs[:, :2] - q).T) < 25 * pt).sum() for q in P]
    angles = np.radians([0, 180, 30, 150, 330, 210, 60, 120, 300, 240, 90, 270,
                         15, 165, 345, 195, 45, 135, 315, 225, 75, 105, 285, 255])
    angles = np.concatenate([angles, np.radians(np.arange(0, 360, 7.5))])
    dists = np.array([3, 5, 7, 9, 11, 13, 16, 19, 22, 26, 30, 35, 40, 46, 52, 60, 70, 80, 92, 105]) * pt
    # leader lines must also avoid the highlighted dots and the diamond (the last n_keep_clear obstacles)
    keep_clear = obs[len(obs) - n_keep_clear:] if n_keep_clear else obs[:0]

    def box_hits(cx, cy, w, h):
        x0, x1, y0, y1 = cx - w / 2 - pad, cx + w / 2 + pad, cy - h / 2 - pad, cy + h / 2 + pad
        if x0 < bbox_ax.x0 or x1 > bbox_ax.x1 or y0 < bbox_ax.y0 or y1 > bbox_ax.y1:
            return True
        dx = np.maximum(np.maximum(x0 - obs[:, 0], 0), obs[:, 0] - x1)
        dy = np.maximum(np.maximum(y0 - obs[:, 1], 0), obs[:, 1] - y1)
        if (np.hypot(dx, dy) < obs[:, 2]).any():
            return True
        for bx0, bx1, by0, by1 in placed:
            if x0 < bx1 and x1 > bx0 and y0 < by1 and y1 > by0:
                return True
        for (sx0, sy0), (sx1, sy1) in segments:              # leader lines already drawn
            t = np.linspace(0, 1, 25)
            sx, sy = sx0 + t * (sx1 - sx0), sy0 + t * (sy1 - sy0)
            if ((sx > x0) & (sx < x1) & (sy > y0) & (sy < y1)).any():
                return True
        return False

    def segment_hits(a, b, own, level=0):
        """leader line must not cross placed labels, other leader lines, other highlighted dots or the diamond"""
        if np.hypot(*(b - a)) <= 6 * pt:                       # no leader line drawn
            return False
        t = np.linspace(0.12, 0.88, 30)
        sx, sy = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
        if any(((sx > bx0) & (sx < bx1) & (sy > by0) & (sy < by1)).any() for bx0, bx1, by0, by1 in placed):
            return True
        if level == 0 and any(_cross(a, b, s0, s1) for s0, s1 in segments):
            return True
        for j, (ox, oy, r) in enumerate(keep_clear):
            if j == own or (level >= 2 and j < len(keep_clear) - 1):   # level 2: only the diamond stays clear
                continue
            if (np.hypot(sx - ox, sy - oy) < r + 1.0 * pt).any():
                return True
        return False

    for k in np.argsort(crowd)[::-1]:
        q, (w, h) = P[k], sizes[k]
        best = None
        # level 0: strict; 1: leader lines may cross each other; 2: and may pass over other highlighted dots.
        # Labels themselves never overlap dots, labels or the diamond at any level.
        for level in (0, 1, 2):
            for d in dists:
                for a in angles:
                    u = np.array([np.cos(a), np.sin(a)])
                    c = q + u * d + u * np.array([w / 2, h / 2])
                    if not box_hits(*c, w, h) and not segment_hits(q, c, k, level):
                        best = (c, d); break
                if best is not None:
                    break
            if best is not None:
                break
        if best is None:                                       # should not happen; report it
            failed += 1
            print("  could not place:", names[k])
            best = (q + np.array([w / 2 + 3 * pt, 0]), 0)
        c, d = best
        placed.append((c[0] - w / 2 - pad, c[0] + w / 2 + pad, c[1] - h / 2 - pad, c[1] + h / 2 + pad))
        texts[k].set_position(ax.transData.inverted().transform(c))
        if d > 6 * pt:                                         # leader line for labels placed further away
            segments.append((q, c))
            ax.annotate("", xy=pts[k], xytext=ax.transData.inverted().transform(c),
                        arrowprops=dict(arrowstyle="-", lw=0.35, color=colour, alpha=0.8,
                                        shrinkA=0, shrinkB=2.5, patchA=texts[k]), zorder=3)
    return failed


def main():
    bcs, cl = load()
    nn, nn_df = neighbours(bcs, cl)
    ov_df, dist_df = overlap_tables(nn, cl, bcs)

    fig = plt.figure(figsize=(180 / 25.4, 245 / 25.4))
    gs = GridSpec(2, 1, height_ratios=[1.0, 1.3], hspace=0.11, figure=fig)

    # ── Panel A ────────────────────────────────────────────────────────────────
    axA = fig.add_subplot(gs[0])
    axA.scatter(bcs[DIM_X], bcs[DIM_Y], s=9, c=REF, edgecolors=REF_EDGE, linewidths=0.3, zorder=2)
    for z, c in enumerate(DRAW_ORDER):
        diamond(axA, cl.set_index("Cluster").loc[c].rename(c).to_frame().T.reset_index(names="Cluster").iloc[0],
                size=34, label=False, z=6 + z)
    px, py = 0.10 * np.ptp(bcs[DIM_X]), 0.08 * np.ptp(bcs[DIM_Y])
    axA.set_xlim(bcs[DIM_X].min() - px, bcs[DIM_X].max() + px)
    axA.set_ylim(bcs[DIM_Y].min() - 2.2 * py, bcs[DIM_Y].max() + py)
    axA.set_xticks([]); axA.set_yticks([])
    for s in axA.spines.values():
        s.set_visible(False)
    axis_reference(axA)
    texts = branch_labels(axA, bcs)
    # nudge branch labels off the points, the diamonds and each other, staying near their tips
    adjust_text(texts, ax=axA, x=list(bcs[DIM_X]) + list(cl[DIM_X]), y=list(bcs[DIM_Y]) + list(cl[DIM_Y]),
                expand=(1.1, 1.3), max_move=(8, 8), iter_lim=1000)
    # Neurosynth 'naming' map (a priori reference for the phenotype) and the empty-map position
    nm = bcs.loc[bcs["Functions"] == "naming"].iloc[0]
    axA.scatter(nm[DIM_X], nm[DIM_Y], marker="*", s=130, c="black", edgecolors="white", linewidths=0.5, zorder=12)
    empty = pd.read_csv(EMPTY_FILE).iloc[0]
    # magnified inset around C1-C4
    cx = (cl[DIM_X].min() + cl[DIM_X].max()) / 2              # centre on the midpoint of the four clusters
    cy = (cl[DIM_Y].min() + cl[DIM_Y].max()) / 2
    axI = axA.inset_axes(INSET_BOX)
    axI.scatter(bcs[DIM_X], bcs[DIM_Y], s=14, c=REF, edgecolors=REF_EDGE, linewidths=0.3, zorder=2)
    for z, c in enumerate(DRAW_ORDER):
        diamond(axI, cl.set_index("Cluster").loc[c].rename(c).to_frame().T.reset_index(names="Cluster").iloc[0],
                size=70, label=True, z=6 + z)
    # same scaling as the main panel (a true magnification, so orientations and angles are preserved):
    # vertical half-range follows from the horizontal one, the main panel's units-per-inch and the inset shape
    pos = axA.get_position()
    w_in, h_in = pos.width * fig.get_figwidth(), pos.height * fig.get_figheight()
    xu, yu = np.ptp(axA.get_xlim()) / w_in, np.ptp(axA.get_ylim()) / h_in      # data units per inch
    hx = INSET_HALF_X
    hy = hx * (yu / xu) * (INSET_BOX[3] * h_in) / (INSET_BOX[2] * w_in)
    axI.set_xlim(cx - hx, cx + hx); axI.set_ylim(cy - hy, cy + hy)
    axI.scatter(empty[DIM_X], empty[DIM_Y], marker="x", s=55, c="black", linewidths=1.3, zorder=20)
    axI.set_xticks([]); axI.set_yticks([])
    for sp in axI.spines.values():
        sp.set_color("0.55"); sp.set_linewidth(0.6)
    axI.set_facecolor("white")
    ind = axA.indicate_inset_zoom(axI, edgecolor="0.55", linewidth=0.6, alpha=1)
    connectors = ind.connectors if hasattr(ind, "connectors") else ind[1]
    for line in connectors:                       # default connectors cross branch labels: draw one instead
        line.set_visible(False)
    axA.add_artist(ConnectionPatch(xyA=(cx + hx, cy - hy), coordsA=axA.transData,
                                   xyB=(0, 1), coordsB=axI.transAxes, color="0.55", lw=0.6, zorder=1))
    pf = panel_font()
    axA.text(-0.02, 1.04, f"a) {PANEL_TITLES['a']}", transform=axA.transAxes, fontproperties=pf, fontsize=12,
             va="bottom", ha="left")                       # above the panel, clear of the branch labels
    legend = [plt.Line2D([], [], marker="D", ls="", color=COL[c], markeredgecolor="white", markersize=7,
                         label=c) for c in CLUSTERS]
    legend.append(plt.Line2D([], [], marker="o", ls="", color=REF, markeredgecolor=REF_EDGE,
                             markersize=4.5, label="BCS reference maps"))
    legend.append(plt.Line2D([], [], marker="*", ls="", color="black", markeredgecolor="white", markersize=9,
                             label="Naming map"))
    legend.append(plt.Line2D([], [], marker="x", ls="", color="black", markeredgewidth=1.3, markersize=6,
                             label="Empty (all-zero) map"))
    axA.legend(handles=legend, loc="upper right", frameon=False, fontsize=7.5, handletextpad=0.3,
               borderaxespad=0.2)

    # ── Panel B: common zoom window ────────────────────────────────────────────
    half = 0.0
    for i, c in enumerate(CLUSTERS):
        p = bcs.iloc[nn[c]]
        half = max(half, np.abs(p[DIM_X] - cl.loc[i, DIM_X]).max(), np.abs(p[DIM_Y] - cl.loc[i, DIM_Y]).max())
    half *= 1.3

    gsB = gs[1].subgridspec(2, 2, wspace=0.08, hspace=0.08)
    label_jobs = []
    for i, c in enumerate(CLUSTERS):
        ax = fig.add_subplot(gsB[i // 2, i % 2])
        cx, cy = cl.loc[i, DIM_X], cl.loc[i, DIM_Y]
        others = np.setdiff1d(np.arange(len(bcs)), nn[c])
        ax.scatter(bcs[DIM_X].iloc[others], bcs[DIM_Y].iloc[others], s=16, c=REF, edgecolors=REF_EDGE,
                        linewidths=0.3, zorder=2)
        p = bcs.iloc[nn[c]]
        ax.scatter(p[DIM_X], p[DIM_Y], s=24, c=COL[c], edgecolors="white", linewidths=0.5, zorder=4)
        diamond(ax, cl.iloc[i], size=110, label=False)
        ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy - half, cy + half)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.text(0.02, 0.98, c, transform=ax.transAxes, fontsize=10, fontweight="bold", color=COL[c],
                va="top", zorder=10)
        # obstacles: every dot in view, the highlighted dots and the diamond (radii in points)
        near = (np.abs(bcs[DIM_X] - cx) < 1.1 * half) & (np.abs(bcs[DIM_Y] - cy) < 1.1 * half)
        obstacles = [(x, y, 2.3) for x, y in zip(bcs[DIM_X][near], bcs[DIM_Y][near])]
        obstacles += [(x, y, 2.9) for x, y in zip(p[DIM_X], p[DIM_Y])]   # same order as the labels
        obstacles += [(cx, cy, 7.8)]
        label_jobs.append((ax, p[[DIM_X, DIM_Y]].to_numpy(), [f.replace("_", " ") for f in p.Functions],
                           obstacles, COL[c]))
        if i == 0:
            ax.text(-0.04, 1.04, f"b) {PANEL_TITLES['b']}", transform=ax.transAxes, fontproperties=pf,
                    fontsize=12, va="bottom", ha="left")

    # place panel B labels once the layout is final (needs real text sizes)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    failed = sum(place_labels(ax, renderer, *job, n_keep_clear=K + 1) for ax, *job in label_jobs)
    print("panel B labels that could not be placed without overlap:", failed)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = config.FIG_OUT / "figure6_morphospace"
    for ext in ("png", "pdf", "svg", "tif"):
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tif" else {}
        fig.savefig(f"{stem}.{ext}", dpi=600 if ext == "tif" else 300, bbox_inches="tight", **kw)
    nn_df.to_csv(OUT_DIR / "nearest15_per_cluster.csv", index=False)
    ov_df.to_csv(OUT_DIR / "neighbourhood_overlap_k15.csv", index=False)
    dist_df.to_csv(OUT_DIR / "cluster_distances_medians.csv")
    print(f"Saved {stem}.*")


if __name__ == "__main__":
    main()
