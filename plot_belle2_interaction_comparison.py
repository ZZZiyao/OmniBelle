#!/usr/bin/env python3
"""Compare matched lite and small interaction ablations on the same test events."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from belle2_lr_sweep_analysis import DATA_ROOT, ROOT, load_probabilities, load_test, measure
from plot_belle2_roc import decorate, draw, save


OUTPUT = ROOT / "lr_sweep_plots/interaction_ablation"
ABLATION = DATA_ROOT / "interaction_ablation_evaluation"
SMALL_BASELINE = DATA_ROOT / "model_size_followup_evaluation"
LITE = (
    ("belle2_exact_a_lite_scratch_int_on_fresh100", ABLATION, "interaction on"),
    ("belle2_exact_a_lite_scratch_int_off_fresh100", ABLATION, "interaction off"),
)
SMALL = (
    ("belle2_exact_a_small_scratch_lr1e-4_epoch100", SMALL_BASELINE, "both on, K=5"),
    ("belle2_exact_a_small_scratch_int_off_k5", ABLATION, "interaction off, K=5"),
    ("belle2_exact_a_small_scratch_local_int_off_k5", ABLATION, "local interaction off, K=5"),
    ("belle2_exact_a_small_scratch_k1", ABLATION, "both on, K=1"),
    ("belle2_exact_a_small_scratch_k3", ABLATION, "both on, K=3"),
    ("belle2_exact_a_small_scratch_k8", ABLATION, "both on, K=8"),
    ("belle2_exact_a_small_scratch_k12", ABLATION, "both on, K=12"),
    ("belle2_exact_a_small_scratch_k16", ABLATION, "both on, K=16"),
    ("belle2_exact_a_small_scratch_k24", ABLATION, "both on, K=24"),
)


def main():
    labels, top_score = load_test()
    top_metric, top_curve = measure(labels, top_score)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metrics = {"TOP": top_metric}
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.6), sharex=True, sharey=True)
    for ax, title, models in zip(axes, ("Lite", "Small"), (LITE, SMALL), strict=True):
        draw(ax, top_curve, "TOP likelihood", "#333333",
             top_metric["kaon_misid_at_90pct_pion_efficiency"], "--")
        for i, (tag, root, label) in enumerate(models):
            probabilities = load_probabilities(tag, labels, root)
            metric, curve = measure(labels, probabilities[:, 0])
            metrics[tag] = metric
            draw(ax, curve, label, plt.get_cmap("tab10")(i % 10),
                 metric["kaon_misid_at_90pct_pion_efficiency"])
        decorate(ax, title)
        ax.legend(loc="lower left", fontsize=7)
    fig.suptitle(f"Belle II interaction ablations · same {len(labels):,} test events")
    fig.tight_layout()
    save(fig, OUTPUT, "roc_comparison")
    (OUTPUT / "comparison_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    fields = ["config", *top_metric]
    with (OUTPUT / "comparison_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for tag, metric in metrics.items():
            writer.writerow({"config": tag, **metric})
    print(f"Comparison of {len(LITE) + len(SMALL)} models: {OUTPUT}")


if __name__ == "__main__":
    main()
