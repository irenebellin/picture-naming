"""
Functional decoding of the four ALE naming clusters (and their union) with NiMARE's BrainMap decoder on Neurosynth,
restricted to the vocabulary of Pacella et al. (2024): the 506 terms of BCS_3D.csv minus "novel" (its map is empty),
i.e. 505 terms, matched by exact name to the Neurosynth term features.

For each cluster mask (resampled to the Neurosynth 2-mm space), the studies reporting at least one peak inside it are
selected and decoded against the rest. NiMARE is run WITHOUT its internal multiple-comparison correction
(correction=None): the stored pReverse are uncorrected, and Benjamini-Hochberg correction across the 505 terms is
applied in 02_make_variant_tables.py, where terms are also ranked by zReverse.
(Note for NiMARE 0.5.5: brainmap_decode only corrects for correction="bh"/"by"; its default string "fdr_bh" is
silently treated as no correction. The results in the paper were produced that way, i.e. uncorrected, as here.)

Environment: environments/requirements_nimare.txt
Inputs: data/neurosynth/neurosynth_v7_dataset.pkl.gz (00_make_neurosynth_dataset.py), data/ale/, data/bcs/BCS_3D.csv
Outputs: results/decoding/Cluster_{1..4}_decoded_BrainMap.csv, All_clusters_decoded_BrainMap.csv, study_counts.csv
"""
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import nimare
from nilearn import image
from nimare.dataset import Dataset
from nimare.decode import discrete

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402

PREFIX = "terms_abstract_tfidf__"
EXCLUDE = {"novel"}                                     # map contains only zeros


def resample(img, target):
    """Nearest-neighbour resampling to the dataset mask (keyword names differ across nilearn versions)."""
    for kw in ({"force_resample": True, "copy_header": True}, {"force_resample": True}, {}):
        try:
            return image.resample_to_img(img, target, interpolation="nearest", **kw)
        except TypeError:
            continue
    raise RuntimeError("resample_to_img failed")


print("NiMARE", nimare.__version__)
dset = Dataset.load(str(config.NEUROSYNTH))

ref = pd.read_csv(config.BCS_TERMS, encoding="utf-8-sig")
terms = sorted({t.strip().lower().replace("_", " ") for t in ref.iloc[:, 0]} - EXCLUDE)
cols = [PREFIX + t for t in terms]
missing = [t for t, c in zip(terms, cols) if c not in dset.annotations.columns]
if missing:
    sys.exit(f"no exact Neurosynth match for: {missing}")
dset.annotations = dset.annotations[["id", "study_id", "contrast_id"] + cols]
print(f"{len(terms)} terms used for decoding")

img = nib.load(config.ALE_CLUSTERS)
data = np.asarray(img.dataobj)
masks = {f"Cluster {k}": data == k for k in (1, 2, 3, 4)}
masks["All clusters"] = data > 0

decoder = discrete.BrainMapDecoder(correction=None)     # uncorrected; BH applied in 02_make_variant_tables.py
decoder.fit(dset)
counts = {}
for name, arr in masks.items():
    m = resample(nib.Nifti1Image(arr.astype(np.uint8), img.affine), dset.masker.mask_img)
    ids = dset.get_studies_by_mask(m)
    counts[name] = len(ids)
    res = decoder.transform(ids=ids)
    res.index = [t.replace(PREFIX, "") for t in res.index]
    res.sort_values("zReverse", ascending=False).rename_axis("Term").reset_index() \
       .to_csv(config.DECODE_OUT / f"{name.replace(' ', '_')}_decoded_BrainMap.csv", index=False)
    print(f"{name}: {len(ids)} studies with a peak inside the mask")
pd.Series(counts, name="studies").to_csv(config.DECODE_OUT / "study_counts.csv")
print("written to", config.DECODE_OUT)
