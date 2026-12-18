"""
Download Neurosynth (version 7, abstract terms, TF-IDF) and save it as a NiMARE Dataset for 01_decode_clusters.py.

Environment: environments/requirements_nimare.txt (NiMARE 0.5.5).  Output: data/neurosynth/neurosynth_v7_dataset.pkl.gz
Note: the analyses in the paper used an existing NiMARE Dataset built from Neurosynth v7; this script rebuilds it
with NiMARE's standard functions. The download is several hundred MB.
"""
import sys
from pathlib import Path

from nimare.extract import fetch_neurosynth
from nimare.io import convert_neurosynth_to_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402

out_dir = config.NEUROSYNTH.parent
out_dir.mkdir(parents=True, exist_ok=True)
files = fetch_neurosynth(data_dir=str(out_dir), version="7", overwrite=False, source="abstract", vocab="terms")
f = files[0]
dset = convert_neurosynth_to_dataset(coordinates_file=f["coordinates"], metadata_file=f["metadata"],
                                     annotations_files=f["features"])
dset.save(str(config.NEUROSYNTH))
print("saved", config.NEUROSYNTH, "|", len(dset.ids), "studies |", dset.annotations.shape[1] - 3, "term features")
