# From lesion location to distributed brain organisation in picture-naming deficits

Code for the functional analyses of: Bellin, I.\*, Preti, A. N.\*, Dulyan, L., & Forkel, S. J. *From lesion location to distributed brain organisation in picture-naming deficits* (in preparation). \*Equal contribution.

The paper characterises the four lesion-associated loci for picture-naming deficits identified by the ALE meta-analysis of Piai and Eikelboom (2023). This repository contains the code for:

- **Functional decoding** of the four ALE clusters against Neurosynth (NiMARE BrainMap decoder), restricted to the 505-term vocabulary of Pacella et al. (2024) — Figure 5 and Supplementary Figure S2;
- **Projection into the brain–cognition morphospace** of Pacella et al. (2024), using the published model in its original software environment — Figure 6 and Supplementary Figure S1.

The repository contains only the code for these new analyses. It does not reproduce or redistribute previously published work: the morphospace itself was built by Pacella et al. (2024; https://github.com/vale-pak/BCS) and is used here as published, without refitting; the ALE clusters come from Piai and Eikelboom (2023); and decoding uses the public Neurosynth database and NiMARE. These inputs are downloaded from their original sources (see [`data/README.md`](data/README.md)).

## Repository structure

```
config.py                         paths (inputs in data/, outputs in results/)
data/README.md                    how to obtain the input data
environments/                     package versions for the three environments
scripts/
  decoding/
    00_make_neurosynth_dataset.py   Neurosynth v7 as a NiMARE Dataset                 [nimare]
    01_decode_clusters.py           BrainMap decoding of C1–C4 and their union          [nimare]
    02_make_variant_tables.py       FDR correction; tables without / with variant merging [plotting]
    03_plot_decoding_figure.py      Figure 5 and Supplementary Figure S2                 [plotting]
  morphospace/
    bcs_utils.py                    shared helpers
    01_recover_feature_order.py     recover and validate the model's feature order      [bcs]
    02_project_clusters.py          project C1–C4 and an empty map (100 runs)            [bcs]
    03_morphospace_statistics.py    distances, neighbourhood overlap, reference-map ranks [bcs or plotting]
    04_plot_morphospace_figure.py   Figure 6                                             [plotting]
    05_plot_figureS1.py             Supplementary Figure S1 (reference-map ranks)        [plotting]
```

## Environments

| Name | File | Used for |
|---|---|---|
| bcs | `environments/requirements_bcs_original.txt` | the published morphospace model: Python 3.8, umap-learn 0.5.1, numba 0.53.1 (on Apple-silicon Macs, an x86_64 Python under Rosetta; see the file) |
| nimare | `environments/requirements_nimare.txt` | functional decoding (NiMARE 0.5.5) |
| plotting | `environments/requirements_plotting.txt` | tables and figures (Python 3.12) |

## Running the analyses

1. Download the inputs as described in [`data/README.md`](data/README.md).
2. Functional decoding:
   ```bash
   python scripts/decoding/00_make_neurosynth_dataset.py    # nimare
   python scripts/decoding/01_decode_clusters.py            # nimare
   python scripts/decoding/02_make_variant_tables.py        # plotting
   python scripts/decoding/03_plot_decoding_figure.py       # plotting
   ```
3. Morphospace:
   ```bash
   python scripts/morphospace/01_recover_feature_order.py   # bcs
   python scripts/morphospace/02_project_clusters.py        # bcs
   python scripts/morphospace/03_morphospace_statistics.py  # bcs or plotting
   python scripts/morphospace/04_plot_morphospace_figure.py # plotting
   python scripts/morphospace/05_plot_figureS1.py           # plotting
   ```

Outputs are written to `results/decoding/`, `results/morphospace/`, and `results/figures/`.

## Methodological notes

- **Multiple comparisons in decoding.** NiMARE 0.5.5's `brainmap_decode` applies its correction only for `correction="bh"` or `"by"`; its default string `"fdr_bh"` is treated as no correction. Decoding is therefore run uncorrected (`correction=None`), and Benjamini–Hochberg correction across the 505 terms (q < 0.05) is applied afterwards; for each cluster, the 20 highest-ranked terms (by reverse-inference z) that survive correction are reported.
- **Morphological variants.** Figure 5 uses the Neurosynth terms as defined (variants such as *memory* and *memories* are separate features). Supplementary Figure S2 repeats the analysis with all singular/plural and -ed/-ing variants of the same word, and the abbreviations of *theory of mind* and *working memory*, merged into one term (highest zReverse; groups in `results/decoding/merged_variant_groups.csv`).
- **Feature order of the morphospace.** The published model stores its training data but not the parcel names, and the order is not documented in the archived materials; `01_recover_feature_order.py` recovers it from the training data. Using alphabetical order instead displaces the model's own reference maps substantially.
- **Projection procedure.** New maps are prepared as in vale-pak/BCS: z maps thresholded at z ≥ 3.4, mean within the 440 parcels, then projected with the fitted model. UMAP projection of new data is stochastic, so each cluster is projected 100 times and its median position is used; all statistics are computed per run and summarised as medians. An empty (all-zero) map is projected in the same way as a reference for uninformative input.
- **Run-to-run variation.** The published model has no fixed random state, so re-running the projection gives slightly different values from those reported in the paper (for example, the proportion of runs in which C1 is separated from the other clusters, or the Jaccard ranges, can differ by a few percentage points or hundredths). The conclusions do not change: the four clusters project to the same position, close to that of an empty map.

## Citation

If you use this code, please cite the paper (reference to be added on publication), together with Piai and Eikelboom (2023), Pacella et al. (2024), and Salo et al. (2023, NiMARE).

## Licence

MIT (see [LICENSE](LICENSE)). The input data remain under the terms of their original sources.
