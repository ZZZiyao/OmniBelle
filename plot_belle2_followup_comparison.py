#!/usr/bin/env python3
"""Compare the two follow-up models with the best 100-epoch lite baselines."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from belle2_lr_sweep_analysis import DATA_ROOT, ROOT, load_probabilities, load_test, measure
from plot_belle2_roc import decorate, draw, save


OUTPUT = ROOT / "lr_sweep_plots/followup"
BASELINE = DATA_ROOT / "lr_sweep_a_lite_100_evaluation"
FOLLOWUP = DATA_ROOT / "model_size_followup_evaluation"
MODELS = (
    ("belle2_exact_a_lite_scratch_lr1e-4", BASELINE, "lite scratch · LR 1e-4"),
    ("belle2_exact_a_lite_finetune_lr5e-5_factor6", BASELINE, "lite finetune · LR 5e-5, factor 6"),
    ("belle2_exact_a_small_scratch_lr1e-4_epoch100", FOLLOWUP, "small scratch · LR 1e-4"),
    ("belle2_exact_a_lite_finetune_lr6e-5_factor5_epoch100", FOLLOWUP,
     "lite finetune · LR 6e-5, factor 5"),
)


def main():
    labels, top_score = load_test()
    top_metric, top_curve = measure(labels, top_score)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6.6))
    draw(ax, top_curve, "TOP likelihood", "#333333",
         top_metric["kaon_misid_at_90pct_pion_efficiency"], "--")
    metrics = {"TOP": top_metric}
    colors = ("#1d4ed8", "#9333ea", "#0f766e", "#ea580c")
    for (tag, folder, label), color in zip(MODELS, colors, strict=True):
        probabilities = load_probabilities(tag, labels, folder)
        metric, curve = measure(labels, probabilities[:, 0])
        metrics[tag] = metric
        draw(ax, curve, label, color, metric["kaon_misid_at_90pct_pion_efficiency"])
    decorate(ax, f"Belle II TOP · same {len(labels):,} test events · 100 epochs")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    save(fig, OUTPUT, "roc_comparison")
    (OUTPUT / "comparison_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    fields = ["config", *top_metric]
    with (OUTPUT / "comparison_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for tag, metric in metrics.items():
            writer.writerow({"config": tag, **metric})
    print(f"Comparison of {len(MODELS)} models: {OUTPUT}")


if __name__ == "__main__":
    main()
