#!/usr/bin/env python3
"""Summarize the K=5 small fine-tune LR scan against the scratch baseline."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from plot_belle2_roc import save


ROOT = Path(__file__).resolve().parent
CONFIGS = ROOT / "lr_sweep_configs/small_finetune_lr_sweep"
OUTPUT = ROOT / "lr_sweep_plots/small_finetune_lr_sweep"
METRIC = "kaon_misid_at_90pct_pion_efficiency"
SCRATCH_METRICS = ROOT / "lr_sweep_plots/followup/metrics.csv"
SCRATCH_TAG = "belle2_exact_a_small_scratch_lr1e-4_epoch100"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    by_tag = {row["config"]: row for row in read_csv(OUTPUT / "metrics.csv")}
    scratch = next(row for row in read_csv(SCRATCH_METRICS)
                   if row["config"] == SCRATCH_TAG)
    rows = []
    for path in CONFIGS.glob("*.yaml"):
        config = yaml.safe_load(path.read_text())
        tag = config["save_tag"]
        metric = by_tag[tag]
        rows.append({
            "config": tag,
            "base_lr": float(config["lr"]),
            "factor": float(config["lr_factor"]),
            "adjusted_lr": float(config["lr"]) * float(config["lr_factor"]),
            "kaon_misid_at_90pct_pion_efficiency": float(metric[METRIC]),
            "auc_pion_positive": float(metric["auc_pion_positive"]),
        })
    if len(rows) != 10:
        raise ValueError(f"Expected 10 evaluated configurations, got {len(rows)}")
    rows.sort(key=lambda row: row[METRIC])
    with (OUTPUT / "ranking.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    for factor in (1.0, 2.0, 3.0):
        group = sorted((row for row in rows if row["factor"] == factor),
                       key=lambda row: row["base_lr"])
        axes[0].plot([row["base_lr"] for row in group],
                     [100 * row[METRIC] for row in group],
                     marker="o", label=f"factor {factor:g}")
        axes[1].plot([row["base_lr"] for row in group],
                     [row["auc_pion_positive"] for row in group],
                     marker="o", label=f"factor {factor:g}")
    axes[0].axhline(100 * float(scratch[METRIC]), color="#444444",
                    linestyle="--", label="Small scratch, K=5")
    axes[0].set_ylabel("K mis-ID at 90% π efficiency (%)")
    axes[1].set_ylabel("AUC")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([1e-5, 2e-5, 5e-5, 1e-4],
                      ["1e-5", "2e-5", "5e-5", "1e-4"])
        ax.set_xlabel("Base learning rate")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Belle II small fine-tune · K=5 · 100 epochs")
    fig.tight_layout()
    save(fig, OUTPUT, "lr_scan")
    best = rows[0]
    print(f"Best: {best['config']} · K mis-ID {100 * best[METRIC]:.2f}%")
    print(f"Ranking and plots: {OUTPUT}")


if __name__ == "__main__":
    main()
