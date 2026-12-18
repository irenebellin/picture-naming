"""
Paths used by every script. Inputs live in data/ and outputs go to results/ (both outside version control).
Set NAMING_DATA or NAMING_RESULTS to use other folders. See data/README.md for how to obtain the inputs.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("NAMING_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("NAMING_RESULTS", ROOT / "results"))

# ALE meta-analysis of picture naming (Piai & Eikelboom, 2023; OSF)
ALE_CLUSTERS = DATA / "ale" / "foci_C05_1k_clust.nii"      # cluster-labelled image, values 1-4 = C1-C4
ALE_Z = DATA / "ale" / "foci_Z.nii"                         # ALE Z map

# Brain-cognition morphospace (Pacella et al., 2024; github.com/vale-pak/BCS)
BCS = DATA / "bcs"
BCS_MODEL = BCS / "00_BCS_3D.sav"                           # fitted UMAP model (branch BCS_computation)
BCS_TERMS = BCS / "BCS_3D.csv"                              # ordered 506-map reference table
BCS_ROIS = BCS / "ROIs2mm.zip"                              # 442 parcel masks
BCS_MAPS = BCS / "maps2017" / "Originals_2017_dataset"      # 506 reference maps (unzipped 2017_dataset.zip)

# Neurosynth v7 as a NiMARE Dataset (made by scripts/decoding/00_make_neurosynth_dataset.py)
NEUROSYNTH = DATA / "neurosynth" / "neurosynth_v7_dataset.pkl.gz"

# outputs
MORPH_OUT = RESULTS / "morphospace"
DECODE_OUT = RESULTS / "decoding"
FIG_OUT = RESULTS / "figures"
for d in (MORPH_OUT, DECODE_OUT, FIG_OUT):
    d.mkdir(parents=True, exist_ok=True)

CLUSTERS = ["C1", "C2", "C3", "C4"]
CLUSTER_NAMES = {"C1": "anterior temporal", "C2": "posterior temporal-inferior parietal",
                 "C3": "postcentral-perisylvian", "C4": "middle frontal"}
