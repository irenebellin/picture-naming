"""
Figure 5 (terms as defined in Neurosynth) and Supplementary Figure S2 (morphological variants merged): bubble plots
of the decoded terms of the four ALE clusters, with their union in grey.

For each cluster, the 20 terms with the highest zReverse that survive Benjamini-Hochberg correction (q < 0.05, across
the 505 Neurosynth terms) are shown; bubble area is proportional to zReverse. Terms are ordered by the number of
clusters in which they appear, then by zReverse for the union. Term categories: language/semantic = terms referring
to linguistic units, structure, or meaning (including phonological and semantic memory); speech/auditory = terms
referring to sound, its perception, or speech (including music).

Environment: environments/requirements_plotting.txt
Inputs (results/decoding/, from 01 and 02): Cluster_*_decoded_BrainMap.csv, zReverse_nomerge.csv,
  zReverse_merged_max.csv and their *_map.csv
Outputs: results/figures/figure5_decoding.{png,pdf,svg}, results/figures/figureS2_decoding_merged_variants.{png,pdf,svg}
Usage: python 03_plot_decoding_figure.py [nomerge|merged]     (default: both)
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402

D = config.DECODE_OUT
TOP_N, FDR_Q = 20, 0.05
VERSIONS = {"nomerge": ("zReverse_nomerge", "figure5_decoding"),
            "merged": ("zReverse_merged_max", "figureS2_decoding_merged_variants")}

# cluster colours as in Fig. 6 (C1 blue, C2 orange, C3 green, C4 purple); edges are darker versions
FILL = ["#2454AC", "#FC8824", "#008C18", "#584890"]
LINE = ["#%02X%02X%02X" % tuple(int(int(c[i:i + 2], 16) * 0.7) for i in (1, 3, 5)) for c in FILL]
LANG_TERMS = {"language", "languages", "linguistic", "comprehension", "language comprehension", "sentence", "sentences",
              "word", "words", "word recognition", "lexical", "semantic", "semantics", "semantic memory", "syntactic",
              "verb", "verbs", "verbal", "reading", "phonological"}
SPEECH_TERMS = {"auditory", "primary auditory", "acoustic", "sound", "sounds", "hearing", "listening", "listened",
                "pitch", "tone", "music", "musical", "speech", "speech perception", "speech production", "spoken", "vocal"}
LANG_COL, SPEECH_COL = "#B0125B", "#8A6A00"


def bh(p):
    p = np.asarray(p, float); ok = ~np.isnan(p); q = np.full_like(p, np.nan); n = ok.sum()
    o = np.argsort(np.where(ok, p, np.inf))[:n]
    r = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    q[o] = np.minimum(r, 1)
    return q


def setup_font(base=6.5):
    """Helvetica if available (macOS: extract regular/bold/oblique faces from the .ttc), else a close sans-serif."""
    mac = "/System/Library/Fonts/Helvetica.ttc"
    if os.path.exists(mac):
        try:
            from fontTools.ttLib import TTCollection
            tmp = tempfile.mkdtemp()
            for i, face in enumerate(TTCollection(mac).fonts[:4]):
                face.save(f"{tmp}/Helvetica_{i}.ttf"); fm.fontManager.addfont(f"{tmp}/Helvetica_{i}.ttf")
        except Exception as e:
            print("could not extract Helvetica faces:", e)
    mpl.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "Nimbus Sans", "TeX Gyre Heros", "Arial", "DejaVu Sans"],
                         "font.size": base, "axes.linewidth": 0.5, "pdf.fonttype": 42, "svg.fonttype": "none"})


def significant(clusters, mp):
    """shown terms whose highest-scoring variant survives BH correction (per cluster, across the 505 raw terms)"""
    sig = {}
    for c in clusters:
        d = pd.read_csv(D / f"{c.replace(' ', '_')}_decoded_BrainMap.csv").replace([np.inf, -np.inf], np.nan)
        d["q"] = bh(d["pReverse"])
        d["shown"] = d["Term"].map(mp)
        best = d.sort_values("zReverse", ascending=False).drop_duplicates("shown")
        sig[c] = set(best.loc[best["q"] < FDR_Q, "shown"])
    return sig


def plot(table, stem, width_mm=180, rot=65):
    val = pd.read_csv(D / f"{table}.csv", index_col=0)
    mp = pd.read_csv(D / f"{table}_map.csv").set_index("raw")["shown"]
    clusters = [c for c in val.columns if c != "All clusters"]
    sig = significant(clusters, mp)
    top = {c: set(val[c].nlargest(TOP_N).index) & sig[c] for c in clusters}
    for c in clusters:
        print(f"{stem} | {c}: {len(top[c])} of the top {TOP_N} survive FDR")
    n_in = pd.Series({t: sum(t in top[c] for c in clusters) for t in val.index})
    terms = sorted([t for t in val.index if n_in[t] > 0], key=lambda t: (-n_in[t], -val.loc[t, "All clusters"]))
    rows = ["All clusters"] + clusters
    nT, nR = len(terms), len(rows)
    vmax = val.loc[terms, rows].max().max()
    area = lambda v: 3 + 80 * max(v, 0) / vmax                              # noqa: E731
    leg_vals = list(np.round(np.linspace(vmax / 4, vmax, 4), 1))

    setup_font()
    W = width_mm / 25.4
    row_h, left_in, right_in, bot_in, top_in = 0.26, 0.85, 0.15, 0.05, 0.55
    H = top_in + row_h * nR + bot_in
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([left_in / W, bot_in / H, (W - left_in - right_in) / W, row_h * nR / H])
    for j in range(0, nT, 2):
        ax.axvspan(j - .5, j + .5, color="#ececec", lw=0, zorder=0)
    for i, r in enumerate(rows):
        for j, t in enumerate(terms):
            if r == "All clusters":
                ax.scatter(j, i, s=area(val.loc[t, r]), fc="#D0D0D0", ec="#7f7f7f", lw=0.4, zorder=3)
            elif t in top[r]:
                k = clusters.index(r)
                ax.scatter(j, i, s=area(val.loc[t, r]), fc=FILL[k], ec=LINE[k], lw=0.5, alpha=0.92, zorder=3)
    ax.set_xticks(range(nT)); ax.set_xticklabels(terms, rotation=rot, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(nR)); ax.set_yticklabels(rows)
    ax.set_xlim(-0.6, nT - 0.4); ax.set_ylim(nR - 0.5, -0.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, pad=2)
    for lab in ax.get_xticklabels():
        t = lab.get_text()
        if t in LANG_TERMS:
            lab.set_color(LANG_COL); lab.set_fontweight("bold")
        elif t in SPEECH_TERMS:
            lab.set_color(SPEECH_COL); lab.set_fontweight("bold"); lab.set_fontstyle("italic")
    ax.text(0.485, 1.03, "language / semantic terms", transform=ax.transAxes, color=LANG_COL,
            fontweight="bold", fontsize=6.5, ha="right", va="bottom")
    ax.text(0.515, 1.03, "speech / auditory terms", transform=ax.transAxes, color=SPEECH_COL,
            fontweight="bold", fontstyle="italic", fontsize=6.5, ha="left", va="bottom")
    handles = [Line2D([], [], marker="o", ls="", mfc="#D0D0D0", mec="#7f7f7f", mew=0.4, ms=np.sqrt(area(v)))
               for v in leg_vals]
    ax.legend(handles, [f"{v:g}" for v in leg_vals], loc="lower center", bbox_to_anchor=(0.5, 1.14),
              ncol=len(leg_vals), frameon=False, handletextpad=0.4, columnspacing=1.8,
              title="Reverse-inference z (zReverse)")
    for ext in ("png", "svg", "pdf"):
        fig.savefig(config.FIG_OUT / f"{stem}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"saved {config.FIG_OUT / stem}.* | {nT} terms")


if __name__ == "__main__":
    for v in (sys.argv[1:] or VERSIONS):
        plot(*VERSIONS[v])
