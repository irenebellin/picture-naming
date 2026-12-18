"""
Recover the feature (parcel) order of the published morphospace model and validate it.

The fitted model stores its training data (506 maps x 440 features) but not the parcel names, and the order is
not documented in the archived materials. We rebuild the 506 reference maps from the original images (mean within
each of the 442 ROIs2mm parcels; the two thalamus masks are empty, leaving 440) and match every model feature to the
parcel whose values across all 506 maps it reproduces.

Validation (reported in the Methods):
  - reconstruction precision for each parcel;
  - reference maps re-projected in the recovered order vs alphabetical order (100 runs for four named maps,
    3 runs for 60 randomly selected maps).

Environment: environments/requirements_bcs_original.txt.  Output: results/morphospace/ROI_order_440.txt
"""
import nibabel as nib
import numpy as np

import bcs_utils as bu
import config

model = bu.load_model()
R = model._raw_data.astype(np.float64)                     # training data stored in the model (506 x 440)
terms = bu.reference_terms()
names = bu.roi_names()
W, counts = bu.roi_weights(names)
empty = [n for n, c in zip(names, counts) if c == 0]
keep = [i for i, c in enumerate(counts) if c > 0]
names = [names[i] for i in keep]; W = W[keep]
print(f"{len(names) + len(empty)} parcel masks; empty (not in the model): {empty}; {len(names)} used")

maps = np.array([np.nan_to_num(nib.load(config.BCS_MAPS / f"{t}_2017.nii.gz").get_fdata()).ravel() for t in terms])
X = maps @ W.T                                             # 506 x 440, parcel means in alphabetical order

# match each model feature (column of R) to the rebuilt parcel with the same 506 values
D = np.abs(R.T[:, None, :] - X.T[None, :, :]).max(2)       # 440 model features x 440 parcels
match = D.argmin(1)
assert len(set(match)) == len(names), "feature order is not one-to-one"
order = [names[j] for j in match]
resid = D[np.arange(len(match)), match]
bu.ORDER_FILE.write_text("\n".join(order) + "\n")
exact = resid < 1e-5
print(f"recovered order written to {bu.ORDER_FILE}")
print(f"reconstruction: {exact.sum()} parcels to within {resid[exact].max():.1e}; "
      f"others: {[(order[i], round(float(resid[i]), 3)) for i in np.where(~exact)[0]]}")

# re-projection of reference maps: recovered vs alphabetical order
emb = model.embedding_
alpha = [order.index(n) for n in sorted(order)]
for t in ("naming", "language", "pain", "auditory"):
    j = terms.index(t)
    d = np.linalg.norm(bu.project(model, R[[j]].astype(np.float32))[:, 0] - emb[j], axis=1)
    print(f"self-projection {t:9s}: median {np.median(d):.2f} (5th-95th pct {np.percentile(d, 5):.2f}-"
          f"{np.percentile(d, 95):.2f}; {len(d)} runs)")
idx = np.random.default_rng(0).choice(len(terms), 60, replace=False)
for label, Xr in (("recovered order", R[idx]), ("alphabetical", R[idx][:, alpha])):
    d = np.concatenate([np.linalg.norm(model.transform(Xr.astype(np.float32)) - emb[idx], axis=1) for _ in range(3)])
    print(f"60 random maps, {label:15s}: median displacement {np.median(d):.2f} (max {d.max():.2f})")
