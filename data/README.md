# Input data

The analyses use openly available third-party data, which are not redistributed here. Download them and place them as below (or point the `NAMING_DATA` environment variable to another folder with the same layout).

```
data/
├── ale/
│   ├── foci_C05_1k_clust.nii     # thresholded ALE cluster image; values 1–4 = clusters C1–C4
│   └── foci_Z.nii                # ALE Z map
├── bcs/
│   ├── 00_BCS_3D.sav             # fitted morphospace (UMAP) model
│   ├── BCS_3D.csv                # ordered 506-map reference table
│   ├── ROIs2mm.zip               # 442 parcel masks (keep zipped)
│   └── maps2017/Originals_2017_dataset/*.nii.gz   # 506 reference maps (unzipped 2017_dataset.zip)
└── neurosynth/
    └── neurosynth_v7_dataset.pkl.gz               # made by scripts/decoding/00_make_neurosynth_dataset.py
```

## Sources

**ALE meta-analysis of picture naming** (Piai & Eikelboom, 2023, *Neurobiology of Language*, 4(2), 280–296, https://doi.org/10.1162/nol_a_00097): the GingerALE outputs in the authors' Open Science Framework repository, https://osf.io/8xtp9/. Use the cluster-level thresholded results (`foci_C05_1k_clust.nii`, cluster-forming p < .01, cluster-level p < .05, 1,000 permutations) and the Z map (`foci_Z.nii`).

**Brain–cognition morphospace** (Pacella et al., 2024, *Nature Communications*, 15, 8452, https://doi.org/10.1038/s41467-024-52186-9), https://github.com/vale-pak/BCS (archived at https://doi.org/10.5281/zenodo.11186952):
- `00_BCS_3D.sav`: branch `BCS_computation`;
- `BCS_3D.csv`, `ROIs2mm.zip`, and `2017_dataset.zip` (unzip into `data/bcs/maps2017/`): branch `main`.

**Neurosynth** (Yarkoni et al., 2011), version 7: downloaded and converted with NiMARE by `scripts/decoding/00_make_neurosynth_dataset.py`.
