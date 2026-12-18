"""
Decoding tables for Figure 5 (main text: no merging) and Supplementary Figure S2 (all morphological variants
merged), from the per-cluster outputs of 01_decode_clusters.py, with Benjamini-Hochberg correction.

Main text      zReverse_nomerge.csv    the 505 Neurosynth terms exactly as defined (variants are separate features)
Supplementary  zReverse_merged_max.csv singular/plural and -ed/-ing variants of the same word, and the abbreviations
                                       tom / theory mind (theory of mind) and wm / memory wm (working memory), merged
                                       into one term; its zReverse is the highest of its variants. names/naming and
                                       verb/verbal are kept apart (different meanings).

FDR: 01_decode_clusters.py stores uncorrected p values; Benjamini-Hochberg correction is applied here to pReverse,
per cluster, across the 505 raw terms (q < 0.05). A merged term counts as significant if its highest-scoring
variant is (the same variant that supplies its zReverse). Each table has a companion *_map.csv (raw term -> shown
term) used by replot_decoding_figure.py for this.

Also prints, for each version, the numbers quoted in the manuscript.

Environment: environments/requirements_plotting.txt
Outputs (results/decoding/): zReverse_nomerge.csv, zReverse_merged_max.csv, their *_map.csv,
  merged_variant_groups.csv (Table S6), top_terms_nomerge.csv and top_terms_merged_max.csv (shown terms per cluster)
"""
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402

D = config.DECODE_OUT
COLS = ["Cluster 1", "Cluster 2", "Cluster 3", "Cluster 4", "All clusters"]
CL = COLS[:4]
TOP_N, Q = 20, 0.05

def load(name):
    d = pd.read_csv(D / f"{name.replace(' ', '_')}_decoded_BrainMap.csv").set_index("Term")
    return d.replace([np.inf, -np.inf], np.nan)

raw = {c: load(c) for c in COLS}
z_raw = pd.DataFrame({c: raw[c]["zReverse"] for c in COLS})
terms = sorted(z_raw.index)

def bh(p):
    p = np.asarray(p, float); ok = ~np.isnan(p); q = np.full_like(p, np.nan); n = ok.sum()
    o = np.argsort(np.where(ok, p, np.inf))[:n]
    r = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    q[o] = np.minimum(r, 1); return q

q_raw = pd.DataFrame({c: bh(raw[c].loc[terms, "pReverse"]) for c in CL}, index=terms)

# ── variant groups ──────────────────────────────────────────────────────────────────────────────────
def lemma(t):
    ws = t.split(); w = ws[-1]
    for pat, rep in ((r"ies$", "y"), (r"ied$", "y"), (r"(ss)es$", r"\1"), (r"([^s])s$", r"\1"),
                     (r"ing$", ""), (r"ed$", ""), (r"e$", "")):
        w2 = re.sub(pat, rep, w)
        if w2 != w:
            w = w2; break
    return " ".join(ws[:-1] + [re.sub(r"e$", "", w)])

groups = {}
for t in terms:
    groups.setdefault(lemma(t), []).append(t)
groups = [g for g in groups.values() if len(g) > 1 and set(g) != {"names", "naming"}]
SYN = [["theory of mind", "tom", "theory mind"], ["working memory", "wm", "memory wm"]]

def label(g):
    """display name: the base form (singular noun / shortest), 'listening' for listened/listening"""
    if "listening" in g: return "listening"
    return sorted(g, key=lambda t: (len(t), t))[0]

MAP = {t: t for t in terms}
for g in groups:
    for t in g: MAP[t] = label(g)
for g in SYN:
    present = [t for t in g if t in MAP]
    target = g[0]                                   # display name, even if Neurosynth has no exact term for it
    for t in present:
        for k, v in list(MAP.items()):
            if v == MAP[t]: MAP[k] = target
        MAP[t] = target

# merged table: zReverse = max over variants; the variant supplying it decides significance
z_m = z_raw.copy(); z_m.index = [MAP[t] for t in z_m.index]; z_m = z_m.groupby(level=0).max()

# ── save tables and maps ────────────────────────────────────────────────────────────────────────────
z_raw.sort_index().to_csv(D / "zReverse_nomerge.csv")
pd.Series({t: t for t in terms}, name="shown").rename_axis("raw").to_csv(D / "zReverse_nomerge_map.csv")
z_m.sort_index().to_csv(D / "zReverse_merged_max.csv")
pd.Series(MAP, name="shown").rename_axis("raw").to_csv(D / "zReverse_merged_max_map.csv")
pd.DataFrame([{"merged term": label_, "variants": "; ".join(sorted(t for t, v in MAP.items() if v == label_))}
              for label_ in sorted(set(MAP.values())) if sum(v == label_ for v in MAP.values()) > 1]) \
  .to_csv(D / "merged_variant_groups.csv", index=False)

# ── numbers for the text ────────────────────────────────────────────────────────────────────────────
def survivors(z, mp, c):
    """terms of the shown table that are significant: the variant with the highest z must have q < Q"""
    sig = set()
    for shown in z.index:
        variants = [t for t, v in mp.items() if v == shown]
        best = max(variants, key=lambda t: (z_raw.loc[t, c] if not np.isnan(z_raw.loc[t, c]) else -np.inf))
        if q_raw.loc[best, c] < Q: sig.add(shown)
    return sig

for name, z, mp in (("NO MERGING (main text)", z_raw, {t: t for t in terms}),
                    ("ALL VARIANTS MERGED, max z (supplement)", z_m, MAP)):
    top = {}
    for c in CL:
        sig = survivors(z, mp, c)
        t20 = z[c].nlargest(TOP_N)
        top[c] = t20[t20.index.isin(sig)]
    pd.concat([top[c].rename("zReverse").rename_axis("term").reset_index().assign(cluster=c) for c in CL]) \
      [["cluster", "term", "zReverse"]].to_csv(D / f"top_terms_{'nomerge' if z is z_raw else 'merged_max'}.csv",
                                               index=False, float_format="%.3f")
    sets = {c: set(top[c].index) for c in CL}
    union = set().union(*sets.values())
    n = {t: sum(t in sets[c] for c in CL) for t in union}
    rho = z[CL].rank().corr()
    print(f"\n==== {name}: vocabulary {len(z)} terms")
    print(f"survivors in top 20: " + ", ".join(f"{c[-1]}: {len(top[c])}" for c in CL))
    print(f"unique terms shown: {len(union)} | shared by all four: {sorted(t for t in n if n[t] == 4) or 'none'}")
    print(f"shared by three ({sum(v == 3 for v in n.values())}): {sorted(t for t in n if n[t] == 3)}")
    print(f"shared by two ({sum(v == 2 for v in n.values())}): {sorted(t for t in n if n[t] == 2)}")
    print("Spearman (all terms): C4 vs C1-C3 %.2f to %.2f; among C1-C3 %.2f to %.2f" % (
        min(rho.loc['Cluster 4', CL[:3]]), max(rho.loc['Cluster 4', CL[:3]]),
        min(rho.loc[a, b] for a, b in itertools.combinations(CL[:3], 2)),
        max(rho.loc[a, b] for a, b in itertools.combinations(CL[:3], 2))))
    for c in CL:
        only = [t for t in top[c].index if n[t] == 1]
        print(f"\n{c}: " + ", ".join(f"{t} {v:.1f}" for t, v in top[c].items()))
        print(f"   only in {c}: {only}")
    r = z[CL].rank(ascending=False, method="min")
    if "naming" in z.index:
        print("\nrank of 'naming': " + ", ".join(f"{c[-1]} {int(r.loc['naming', c])}" for c in CL))
print("\nwritten to", D)
