# Belle II TOP: pion/kaon preprocessing and ROC comparisons

This repository contains a ROOT-to-HDF5 preprocessing pipeline for Belle II TOP (time-of-propagation) detector ntuples, and a notebook that compares pion/kaon discrimination from machine-learning predictions against the stored TOP likelihood baseline. The included figure is a reference output; the original ROOT ntuples and model evaluation files are **not** included.

## Repository contents

| File | Purpose |
| --- | --- |
| `preprocess.py` | Select and transform TOP detector hits and track information from ROOT ntuples into a single HDF5 file. |
| `global_standardization.json` | Saved feature means/scales from a previous training sample, used for reproducible preprocessing and to recover momentum in the notebook. |
| `top_roc_comparison.ipynb` | Load model evaluation `.npz` files, compute ROC curves, and compare against TOP log-likelihood differences in two kinematic regions. |
| `top_roc_by_configuration.png` | Reference figure produced by the notebook. |
| `requirements.txt` | Python dependencies. |

## Installation

Use Python 3.10+ with a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Preprocess ROOT ntuples

Input ROOT files must contain a `topML` tree (or supply another tree using `--tree`) with the branches used by `HIT_FIELDS`, `GLOBAL_FIELDS`, the `PDG`, `evt` and `run` branches, and the `logL` record containing `ll_e`, `ll_mu`, `ll_pi`, `ll_K`, `ll_p`, and `ll_d`. The selected feature lists are defined near the top of `preprocess.py`.

**Processing steps:**

1. Resolve the supplied files, directories, or quoted globs, and read the ROOT tree in chunks (`--chunk-size`, default 1000 entries).
2. Select charged pions and kaons with `abs(PDG) ∈ {211, 321}`, keeping the original signed PDG code separately.
3. Keep only detector hits with finite times in **0–60 ns** (inclusive), sort hits by increasing time, and optionally retain only the earliest `--max-part` hits.
4. Transform the selected hit features. The default order is pixel row (`/8`), pixel column (`/16`), time (`/60`), pulse height (standardized using saved statistics), and module ID (unchanged, integers 1–16).
5. Build event-level features in the configured order: momentum `track_p` (standardized, or log-momentum with `--log-track-p`), `track_cth`, sine and cosine of track azimuth, extrapolated hit position (`eHit_x/y/z`), and `eHit_time`. Directional features are not standardized; the other selected globals use saved mean and scale.
6. Load the statistics JSON if present; otherwise fit statistics over the *selected input files* and save them. **Fit only on training samples** to avoid data leakage, then reuse the same file when transforming validation and test data. `--refit-global-stats` deliberately overwrites existing parameters.
7. Pad hit sequences to `--max-part` (if set) or the maximum selected hit count across input files; padding is zero and accompanied by an explicit boolean mask. Write a compressed HDF5 file with inputs, labels, likelihoods, provenance, and feature metadata.

Example: with new training inputs, use a **new statistics-file path** to fit training-only parameters rather than accidentally reusing the committed reference parameters:

```bash
python preprocess.py 'data/train/*.root' \
  -o data/train.h5 --max-part 128 \
  --global-stats data/train_standardization.json --plot
```

Reuse the training parameters for evaluation data:

```bash
python preprocess.py 'data/test/*.root' \
  -o data/test.h5 --max-part 128 \
  --global-stats data/train_standardization.json
```

For exact preprocessing compatible with evaluation files used for the included figure, use the committed `global_standardization.json` **only if the source feature definitions and preprocessing settings match those evaluation files**. The script refuses to overwrite an existing HDF5 output. `--plot` creates diagnostic histograms next to the HDF5 file (point features, global features, and likelihoods). Run `python preprocess.py --help` for all options.

### HDF5 datasets

| Dataset | Shape | Contents |
| --- | --- | --- |
| `data` | `(N, H, F)` | Padded per-hit features (`H` = chosen maximum, `F` = number of `HIT_FIELDS`). |
| `mask` | `(N, H)` | True for retained hits, false for padding. |
| `global` | `(N, G)` | Selected event/track features in `GLOBAL_FIELDS` order. |
| `llk` | `(N, 6)` | **Unstandardized** TOP log-likelihoods in order `e, μ, π, K, p, d`. |
| `pid` | `(N,)` | Class label: pion **0**, kaon **1**. |
| `truth_pdg` | `(N,)` | Original signed PDG ID. |
| `source_file`, `source_row` | `(N,)` | Input-file index and original entry index. |
| `evt`, `run` | `(N,)` | Event and run identifiers. |

HDF5 attributes record the feature order, transforms, source paths, statistics, and other preprocessing details. `source_file` indices correspond to the stored `source_files` attribute. The script does not shuffle entries.

## 2. Evaluate model performance in the notebook

The preprocessing script produces model **inputs**, not predictions. Model inference/training must be run separately and exported to `.npz` evaluation files. Open `top_roc_comparison.ipynb` and edit the first configuration cell as needed:

```bash
jupyter notebook top_roc_comparison.ipynb
```

By default, the notebook looks under `outputs/` for:

```text
outputs/outputs_belle_small_finetune_belle2*.npz    # OmniLearned
outputs/outputs_belle_small_scratch_belle2*.npz     # From Scratch
```

Specify your actual paths through `EVAL_GLOB` and `TRAININGS`. Each pattern may match multiple **shards of one training**; do not combine different models or overlapping patterns. `STATS_FILE` points to `global_standardization.json` by default. For models trained with different standardization or feature order, populate `TRAINING_STATS` / `TRAINING_GLOBAL_FIELDS`.

Required `.npz` arrays:

| Key | Expected content |
| --- | --- |
| `pid` | `(N,)` class labels (0 pion, 1 kaon). |
| `prediction` | `(N, 2)` per-class probabilities, or logits if `PREDICTIONS_ARE_LOGITS=True`. The second column is the kaon score. |
| `global` or `cond` | `(N, G)` globals, containing momentum and `track_cth`, unless those are available as separate arrays. |
| `track_p`, `track_cth` | Optional separate arrays; `track_p` is interpreted according to `DIRECT_P_IS_STANDARDIZED`. |
| `llk` | Preferably `(N, 6)` *raw* likelihoods in the HDF5 order above. If absent, the notebook tries to reconstruct `ll_pi` and `ll_K` from global features and saved statistics. |
| `global_features` | Optional metadata specifying the feature order, overriding `GLOBAL_FIELDS`. |

The default notebook considers two **broad regions**, despite the representative momentum/angle values in their labels:

- **“p = 2 GeV/c, theta = 120 deg”**: `0 ≤ p < 2.5 GeV/c` and `−1 ≤ cos(theta) < 0`.
- **“p = 3 GeV/c, theta = 60 deg”**: `p ≥ 2.5 GeV/c` and `0 ≤ cos(theta) < 1.000001`.

It filters non-finite scores and features, reconstructs physical momentum using the supplied statistics (including undoing log momentum if configured), and checks that both classes appear in each region. For each model and the TOP baseline it calculates ROC curves and prints ROC AUC values.

**Figure interpretation:** the horizontal axis is **kaon efficiency** (true positive rate), while the upper panel shows **pion rejection** (`1 /` pion misidentification rate, i.e. `1/FPR`) on a logarithmic scale. The dashed TOP baseline uses the discrimination score `ll_K − ll_pi`. The lower panel plots the *model-to-TOP rejection ratio*, computed as `FPR_TOP / FPR_model` at common kaon efficiency; values above one indicate higher rejection for the model. The x-axis range defaults to `0.5–1.0`. Adjust `CONFIGURATIONS` and `X_RANGE` (or per-configuration limits) to customize the plots. The notebook writes `top_roc_by_configuration.png` in the repository root.

![Example ROC and ratio panels](top_roc_by_configuration.png)

## Reproducibility notes

- The committed statistics file is a reference artifact fitted on an earlier training dataset. **Do not refit it on evaluation data**. An alternate training dataset should generally have its own training-fitted statistics file.
- The example figure is provided as-is; reproducing its curves requires the corresponding evaluation `.npz` files, which are not part of this repository.
- ROOT, HDF5, and `.npz` data products are ignored by Git; use separate storage for large datasets and model outputs.
- Before comparing models, verify that their labels, preprocessing, input feature order, and TOP likelihood conventions agree.
