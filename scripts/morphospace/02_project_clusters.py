"""
Project the four ALE naming clusters into the published morphospace, following vale-pak/BCS:
z map -> threshold at z 3.4 -> mean within the 440 parcels (recovered order) -> model.transform().

UMAP projection is stochastic, so each cluster (and an empty, all-zero map) is projected 100 times; positions are
medians across runs.

Environment: environments/requirements_bcs_original.txt
Outputs (results/morphospace/):
  cluster_positions.csv           median position of C1-C4 (latent dimensions X, Y, Z)
  cluster_projection_runs.npy     all runs (runs x 4 clusters x 3)
  empty_map_position.csv          median position of an all-zero map
  reference_coordinates.csv       unrounded coordinates of the 506 reference maps (BCS_3D.csv has 3 sig. figs)
"""
import platform
import sys

import numpy as np
import pandas as pd
import umap

import bcs_utils as bu
import config

print(f"Python {sys.version.split()[0]} ({platform.machine()}), umap-learn {umap.__version__}, "
      f"numba {__import__('numba').__version__}")
model = bu.load_model()
W, _ = bu.roi_weights(bu.feature_order())
X, voxels = bu.cluster_profiles(W)
print(f"z >= {bu.THRESHOLD}: voxels kept {voxels} | non-zero parcels {(X > 0).sum(1).tolist()} "
      f"(reference maps: median {int(np.median((model._raw_data > 0).sum(1)))})")

runs = bu.project(model, X)
np.save(config.MORPH_OUT / "cluster_projection_runs.npy", runs)
pos = pd.DataFrame(np.median(runs, axis=0), columns=["X", "Y", "Z"]); pos.insert(0, "Cluster", config.CLUSTERS)
pos.to_csv(config.MORPH_OUT / "cluster_positions.csv", index=False, float_format="%.4f")

empty = np.median(bu.project(model, np.zeros((1, X.shape[1]), np.float32))[:, 0], axis=0)
pd.DataFrame([empty], columns=["X", "Y", "Z"]).to_csv(config.MORPH_OUT / "empty_map_position.csv",
                                                      index=False, float_format="%.4f")

ref = pd.DataFrame(model.embedding_, columns=["X", "Y", "Z"]); ref.insert(0, "Functions", bu.reference_terms())
ref.to_csv(config.MORPH_OUT / "reference_coordinates.csv", index=False, float_format="%.6f")

print(pos.round(3).to_string(index=False))
print("written to", config.MORPH_OUT)
