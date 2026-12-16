#!/usr/bin/env python3
"""Why is the TOP likelihood over-confident? Fit the calibration temperature T
(P = sigmoid(score / T), T minimising the log loss) in subsets of the test set.

Writes reports/belle2_vs_top/temperature_by_subset.json.
Run:  module load python && python -u calibration_by_hits.py
"""
import json

import h5py
import numpy as np

import analyze_vs_top as A
from belle2_lr_sweep_analysis import load_probabilities
from calibration_check import fit_temperature

HIT_BINS = ((17, 22), (22, 26), (26, 30), (30, 34), (34, 42))


def main():
    with h5py.File(A.TEST, "r") as f:
        y = f["pid"][:]; llk = f["llk"][:]; fid = f["source_file"][:]
    is_pi = (y == 0).astype(float)
    z = {"TOP": np.clip(llk[:, 2] - llk[:, 3], -50, 50),
         "OmniLearned": A.logit(load_probabilities(A.BEST_TAG, y, root=A.BEST_DIR)[:, 0])}
    feat = np.load(A.ROOT / "reports/belle2_local_global/event_features.npz")
    end = feat["ended_before_TOP"] > 0
    nh = feat["n_hits"]
    fold = fid % 2

    def temp(m):
        # T fitted on each half of the test files; report both halves to show stability
        return {k: [fit_temperature(v[m & (fold == h)], is_pi[m & (fold == h)]) for h in (0, 1)] for k, v in z.items()}

    out = {"all": temp(np.ones_like(end)), "ended_before_TOP": temp(end), "reached_TOP": temp(~end),
           "ended_before_TOP_fraction": float(end.mean()), "by_hits_reached_TOP": []}
    for lo, hi in HIT_BINS:
        m = (nh >= lo) & (nh < hi) & ~end
        out["by_hits_reached_TOP"].append({"lo": lo, "hi": hi - 1, "fraction": float(m.mean()), **temp(m)})
    out["note"] = ("T > 1: scores too large (over-confident). Fit grid is 0.2-5, so 5 means >= 5. "
                   "Each value: T fitted separately on even and odd test files.")
    (A.OUT / "temperature_by_subset.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
