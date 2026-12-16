# Belle II TOP K and interaction diagnostics

Run `module load pytorch` and `python -u build_belle2_interpretability.py` from OmniBelle to regenerate the eight-page `k_interaction_interpretability.pdf` and the three CSV tables in this directory. The script reads existing test predictions and the exact-cut test HDF5; it does not train or modify models.

## What the files contain

- `paired_event_summary.csv`: event-aligned score thresholds, K mis-ID, and numbers of corrected and newly misidentified events for twelve comparisons, including K=1 to 5 and K=5 to 16 separately.
- `knn_rank_geometry.csv`: physical time and pixel separation by nearest-neighbor rank, measured from a reproducible 20,000-event sample (10,000 per species).
- `subgroup_metrics.csv`: K mis-ID gains and pion efficiencies by hit count, time span, spatial RMS, and absolute TOP likelihood difference; 95% intervals resample kaon source files 1,000 times.
- `method.json`: data sources, model tags, seed, and definitions.

Positive K mis-ID gain means that the candidate has fewer K events classified as pions. Each model's threshold is set to about 90% pion efficiency using all test pions and then kept fixed across subgroups. This is an exploratory, single-seed test-set analysis, not a causal estimate of the effect of changing the architecture. For formal model selection, set thresholds on validation data and confirm results on test data.

The HDF5 stores five hit fields, while these classifiers select row, column, and time. Their KNN metric uses row/8, column/16, and time in ns/60. Global `interaction` adds an all-hit-pair attention bias for `astro` and does not depend on K. Disabling `local_interaction` removes three additional pair features from the local branch; it leaves KNN active.
