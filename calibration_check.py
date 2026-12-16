#!/usr/bin/env python3
"""Calibration of the best OmniLearned model and of the TOP likelihood on the test set.

P(pion) for TOP is sigmoid(log L_pi - log L_K), i.e. the likelihood ratio read as a
posterior with equal priors (the test set is ~50/50). Writes reports/belle2_vs_top/
calibration.csv, calibration_summary.json and f8_calibration.png.

Run:  module load python && python -u calibration_check.py
"""
import csv
import json

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import analyze_vs_top as A
from belle2_lr_sweep_analysis import load_probabilities

NBINS = 15


def sig(z):
    return 1 / (1 + np.exp(-z))


def reliability(p, is_pi, nb=NBINS):
    edges = np.linspace(0, 1, nb + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, nb - 1)
    rows, ece = [], 0.0
    for b in range(nb):
        m = idx == b
        if not m.any():
            continue
        conf, acc = p[m].mean(), is_pi[m].mean()
        ece += m.mean() * abs(conf - acc)
        rows.append({"bin_lo": edges[b], "bin_hi": edges[b + 1], "n": int(m.sum()), "mean_pred": conf, "frac_pion": acc})
    return rows, ece


def nll(z, y):
    return float(np.mean(np.logaddexp(0, -z) * y + np.logaddexp(0, z) * (1 - y)))


def fit_temperature(z, y):
    ts = np.exp(np.linspace(np.log(0.2), np.log(5), 400))
    losses = [nll(z / t, y) for t in ts]
    return float(ts[int(np.argmin(losses))])


def main():
    with h5py.File(A.TEST, "r") as f:
        y = f["pid"][:]; llk = f["llk"][:]; fid = f["source_file"][:]
    is_pi = (y == 0).astype(float)
    pred = load_probabilities(A.BEST_TAG, y, root=A.BEST_DIR)
    z_ml = A.logit(pred[:, 0])
    z_top = np.clip(llk[:, 2] - llk[:, 3], -50, 50)
    out, rows_all = {}, []
    fold = fid % 2
    for name, z in (("OmniLearned", z_ml), ("TOP likelihood", z_top)):
        p = sig(z)
        rows, ece = reliability(p, is_pi)
        for r in rows:
            rows_all.append({"method": name, **r})
        # temperature: fitted on one half of the test files, evaluated on the other (and averaged)
        t_fold = [fit_temperature(z[fold != k], is_pi[fold != k]) for k in (0, 1)]
        ece_after = np.mean([reliability(sig(z[fold == k] / t_fold[k]), is_pi[fold == k])[1] for k in (0, 1)])
        out[name] = {"ece_percent": 100 * ece, "nll": nll(z, is_pi),
                     "temperature_cross_fit": t_fold, "ece_after_temperature_percent": 100 * ece_after,
                     "nll_after_temperature": float(np.mean([nll(z[fold == k] / t_fold[k], is_pi[fold == k]) for k in (0, 1)]))}
    out["note"] = ("TOP P(pion) = sigmoid(log L_pi - log L_K) with equal priors; test set has "
                   f"{int(is_pi.sum())} pions / {int((1 - is_pi).sum())} kaons. Temperature T > 1 means over-confident "
                   "(scores should be shrunk), T < 1 under-confident. Fitted on half of the test files, evaluated on the other half.")
    with open(A.OUT / "calibration.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_all[0])); w.writeheader(); w.writerows(rows_all)
    (A.OUT / "calibration_summary.json").write_text(json.dumps(out, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], color="#9AA8A1", ls="--", lw=1.2, label="perfect calibration")
    for name, col in (("TOP likelihood", "#8A9690"), ("OmniLearned", "#135C45")):
        rr = [r for r in rows_all if r["method"] == name]
        ax.plot([r["mean_pred"] for r in rr], [r["frac_pion"] for r in rr], "o-", color=col, lw=2.2,
                label=f'{name}  (ECE {out[name]["ece_percent"]:.1f}%, T = {np.mean(out[name]["temperature_cross_fit"]):.2f})')
    ax.set_xlabel("predicted P(pion)"); ax.set_ylabel("observed fraction of pions")
    ax.set_title("Calibration on the test set"); ax.legend(fontsize=9, loc="upper left"); ax.grid(alpha=.3)
    fig.savefig(A.OUT / "f8_calibration.png", dpi=170, bbox_inches="tight")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
