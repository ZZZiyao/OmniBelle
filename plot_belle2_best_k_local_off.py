#!/usr/bin/env python3
"""Measure best-K local interaction controls for scratch and fine-tune."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from belle2_lr_sweep_analysis import ROOT, load_probabilities, load_test, measure
from plot_belle2_roc import decorate, draw, save

CONFIG = ROOT / "lr_sweep_configs/small_best_k_local_off/selection.json"
OUTPUT = ROOT / "lr_sweep_plots/small_best_k_local_off"
METRIC = "kaon_misid_at_90pct_pion_efficiency"


def baseline_root(method, k):
    from belle2_lr_sweep_analysis import DATA_ROOT
    if method == "scratch":
        return DATA_ROOT / ("model_size_followup_evaluation" if k == 5
                            else "interaction_ablation_evaluation")
    return DATA_ROOT / ("small_finetune_lr_sweep_evaluation" if k == 5
                        else "small_finetune_best_ablation_evaluation")


def main():
    tasks = json.loads(CONFIG.read_text())
    if len(tasks) != 2 or {task["method"] for task in tasks} != {"scratch", "finetune"}:
        raise ValueError("Expected scratch and fine-tune selections")
    labels, top_score = load_test()
    top_metric, top_curve = measure(labels, top_score)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, task in zip(axes, tasks):
        method, k = task["method"], task["K"]
        baseline_prob = load_probabilities(task["baseline_tag"], labels, baseline_root(method, k))
        off_prob = load_probabilities(task["tag"], labels, task["prediction_root"])
        baseline_metric, baseline_curve = measure(labels, baseline_prob[:, 0])
        off_metric, off_curve = measure(labels, off_prob[:, 0])
        rows.append({
            "method": method, "K": k, "baseline_config": task["baseline_tag"],
            "local_off_config": task["tag"],
            "baseline_kaon_misid": baseline_metric[METRIC],
            "local_off_kaon_misid": off_metric[METRIC],
            "local_off_minus_baseline": off_metric[METRIC] - baseline_metric[METRIC],
            "baseline_auc": baseline_metric["auc_pion_positive"],
            "local_off_auc": off_metric["auc_pion_positive"],
        })
        draw(ax, top_curve, "TOP likelihood", "#555555", top_metric[METRIC], "--")
        draw(ax, baseline_curve, "local on", "#2563eb", baseline_metric[METRIC])
        draw(ax, off_curve, "local off", "#d62728", off_metric[METRIC])
        decorate(ax, f"Small {method}; best K={k}")
        ax.legend(loc="lower left", fontsize=8)
    fig.suptitle(f"Best-K local interaction control · {len(labels):,} same test events")
    fig.tight_layout()
    save(fig, OUTPUT, "best_k_local_off_roc")
    with (OUTPUT / "best_k_local_off.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT / "best_k_local_off.json").write_text(json.dumps({
        "test_events": len(labels), "top_likelihood_kaon_misid": top_metric[METRIC],
        "rows": rows,
    }, indent=2) + "\n")
    for row in rows:
        print(f"{row['method']} K={row['K']}: local on {100*row['baseline_kaon_misid']:.2f}%, "
              f"local off {100*row['local_off_kaon_misid']:.2f}%")


if __name__ == "__main__":
    main()
