# Belle II exact-cut LR sweep plots

`plot_belle2_roc.py` writes one `roc_*.png/.pdf` per training config, a two-panel
`roc_all.png/.pdf`, and `metrics.csv/.json`. `plot_belle2_probabilities.py` writes
one `probability_*.png/.pdf` per config and `probability_metrics.csv/.json`.

All 12 models and the TOP likelihood baseline use the same 154,715-event test
HDF5 file. Model score is P(pion); TOP score is logL_pi − logL_K. Each prediction
is matched to its source test row using `file_id` and `row_id`, with complete
coverage and label agreement checked before plotting.

The main metric is K misidentification at 90% pion efficiency. The ROC plots
pion efficiency against 1 − K misidentification. The metric table also includes
Pion rejection = 1 / pion misidentification at 90% K efficiency and AUC with
pion as the positive class. Working points use linear interpolation after
selecting the lowest misidentification at tied efficiencies, matching the prior
OmniLearned Belle II comparison method.

Evaluation predictions are in
`/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/lr_sweep_a_lite_evaluation/`.
To regenerate plots after evaluation:

```bash
module load pytorch
python plot_belle2_roc.py
python plot_belle2_probabilities.py
```
