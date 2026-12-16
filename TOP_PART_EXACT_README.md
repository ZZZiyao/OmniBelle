# Belle II TOP fixed 3-60-20 comparison sample

`preprocess_top_part_exact.py` reads the project CFS ROOT files without changing
them and writes a new dataset under the user's pscratch directory.

The script finds 100 pion and 100 kaon files across the existing CFS `root/train`,
`root/val`, and `root/test` directories. The target split is determined by each
species' file number, independent of the CFS directory: 0–79 train, 80–89 val,
90–99 test.

For each input file it keeps events with signed `PDG=211` for pion or `PDG=321`
for kaon. It keeps finite hit times in the inclusive range 5–70 ns, then keeps
events with 17–41 retained hits. Hits are sorted by increasing time, using a
stable sort for equal times.

Each split's HDF5 file contains `data` (41 padded hits with row, col, time),
`mask`, `global` (training-standardized track momentum, extHit x and z),
`global_raw`, raw TOP `llk`, labels and source file/row provenance. Row, col and
time in `data` are divided by 8, 16 and 70 respectively; the fixed scaling is
recorded in `normalization.json`. The three global means and scales are fitted
on selected training events only. Pairwise ParT features are not materialized;
they can be computed from the per-hit fields during model input preparation.

`file_manifest.json` maps every source file to its target split.
`selection_summary.json` records event counts at each selection stage and
calculates the traditional TOP likelihood's kaon mis-ID at 90% pion efficiency
on the selected test events. The script refuses to replace an existing dataset
directory.

The preprocessing Slurm jobs use
`OmniBelle/.local_deps/belle2_top_part_5_70_exact/python_deps` for `awkward`,
`uproot`, and their dependencies; the site Python module provides `h5py`.
This local dependency directory was rebuilt after the Home directory recovery;
both preprocessing scripts import successfully. The completed HDF5 datasets
remain under the user's pscratch directory.
The direct dependency versions are pinned in `requirements_belle_preprocess.txt`.

`preprocess_omnibelle_exact.slurm` runs the repository's `preprocess.py` with
the same source manifest and cuts. It writes a separate `omnibelle_preprocessed`
directory with the existing OmniBelle feature layout (5 hit features and 8
global features), a normalization JSON fitted on selected training events only,
and HDF5 train/val/test files that reuse those parameters.

The OmniBelle hit transforms remain row/8, col/16 and time/60, so times between
60 and 70 ns appear above 1 in the scaled time column. Pulse height and five
non-directional global features use training-fitted means and scales; module ID
and angular direction features retain the existing pipeline's treatment.
`validate_omnibelle_exact.py` checks each output event against the exact-cut
dataset, including provenance, labels, likelihoods, hit masks, and hit times.

## LR sweep and plots

Belle-specific configs, Slurm scripts, preprocessing, validation, and plots live
in this OmniBelle directory. `run_belle2_omnilearned.sh` starts the generic
OmniLearned `train` or `evaluate` command from the user's separate OmniLearned
source tree. The group CFS files are read only.

`train_belle2_exact_a_lite_lr_sweep.slurm` trains 12 configurations in
`lr_sweep_configs/`. `evaluate_belle2_exact_a_lite_lr_sweep.slurm` evaluates
their best checkpoints on the common test set. The rank predictions are stored
in the user's pscratch `lr_sweep_a_lite_evaluation/` directory.
`plot_belle2_roc.py` and `plot_belle2_probabilities.py` save all figures and
metric tables in `lr_sweep_plots/`.
