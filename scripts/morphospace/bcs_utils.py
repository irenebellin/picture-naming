"""
Shared helpers for the morphospace scripts. Run in the original BCS environment
(environments/requirements_bcs_original.txt: Python 3.8, umap-learn 0.5.1, numba 0.53.1).
"""
import pickle
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402

ORDER_FILE = config.MORPH_OUT / "ROI_order_440.txt"      # written by 01_recover_feature_order.py
THRESHOLD = 3.4                                          # z threshold required for new maps (vale-pak/BCS README)
N_RUNS = 100                                             # repeated (stochastic) projections per map


def load_model():
    """The published UMAP model, loaded as in vale-pak/BCS (plain pickle)."""
    with open(config.BCS_MODEL, "rb") as f:
        return pickle.load(f)


def reference_terms():
    """The 506 reference-map names, in the row order of the model's embedding."""
    ref = pd.read_csv(config.BCS_TERMS, encoding="utf-8-sig")
    return ref.iloc[:, 0].str.strip().tolist()


def roi_names():
    with zipfile.ZipFile(config.BCS_ROIS) as z:
        return sorted(Path(n).name[:-7] for n in z.namelist()
                      if n.endswith(".nii.gz") and "__MACOSX" not in n)


def roi_weights(names):
    """Rows = parcels in the given order; each row averages a flattened 2-mm MNI image within the parcel
    (the mean includes zeros, as fslstats -k ROI -m in the original Parcellation script)."""
    with tempfile.TemporaryDirectory() as tmp:
        zipfile.ZipFile(config.BCS_ROIS).extractall(tmp)
        roi_dir = next(Path(tmp).rglob("ROIs2mm"))
        masks = np.array([nib.load(roi_dir / f"{n}.nii.gz").get_fdata().ravel() > 0 for n in names], float)
    counts = masks.sum(1, keepdims=True)
    return np.divide(masks, counts, out=np.zeros_like(masks), where=counts > 0), counts.ravel()


def feature_order():
    if not ORDER_FILE.exists():
        sys.exit(f"{ORDER_FILE} not found: run 01_recover_feature_order.py first")
    return ORDER_FILE.read_text().split()


def cluster_profiles(weights, threshold=THRESHOLD):
    """440-parcel profile of each ALE cluster: ALE Z inside the cluster, values below threshold set to 0."""
    lab = nib.load(config.ALE_CLUSTERS).get_fdata().ravel()
    z = np.nan_to_num(nib.load(config.ALE_Z).get_fdata()).ravel()
    keep = [(lab == k) & (z >= threshold) for k in (1, 2, 3, 4)]
    return np.array([weights @ np.where(m, z, 0.0) for m in keep], dtype=np.float32), [int(m.sum()) for m in keep]


def project(model, X, n_runs=N_RUNS):
    """Project rows of X n_runs times (UMAP transform is stochastic); returns runs x rows x 3."""
    return np.array([model.transform(X) for _ in range(n_runs)])
