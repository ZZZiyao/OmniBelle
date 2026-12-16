#!/usr/bin/env python3
"""Compare small scratch and selected fine-tune interaction settings."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from belle2_lr_sweep_analysis import DATA_ROOT, ROOT, load_probabilities, load_test, measure
from plot_belle2_roc import save

CONFIG = ROOT / "lr_sweep_configs/small_finetune_best_ablation"
OUTPUT = ROOT / "lr_sweep_plots/small_finetune_best_ablation"
METRIC = "kaon_misid_at_90pct_pion_efficiency"
KS = (1, 3, 5, 8, 12, 16, 24)
SCRATCH = "belle2_exact_a_small_scratch"
FT = "belle2_exact_a_small_finetune_best"


def scratch_run(k):
    if k == 5:
        return f"{SCRATCH}_lr1e-4_epoch100", DATA_ROOT / "model_size_followup_evaluation"
    return f"{SCRATCH}_k{k}", DATA_ROOT / "interaction_ablation_evaluation"


def ft_run(k, baseline):
    if k == 5:
        return baseline, DATA_ROOT / "small_finetune_lr_sweep_evaluation"
    return f"{FT}_k{k}", DATA_ROOT / "small_finetune_best_ablation_evaluation"


def metrics_for(tag, root, labels):
    probabilities = load_probabilities(tag, labels, root)
    return measure(labels, probabilities[:, 0])


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    selection = json.loads((CONFIG / "selection.json").read_text())
    baseline = selection["baseline_tag"]
    labels, top_score = load_test()
    top_metric, _ = measure(labels, top_score)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in KS:
        scratch_tag, scratch_root = scratch_run(k)
        ft_tag, ft_root = ft_run(k, baseline)
        scratch_metric, _ = metrics_for(scratch_tag, scratch_root, labels)
        ft_metric, _ = metrics_for(ft_tag, ft_root, labels)
        rows.append({
            "setting": f"K={k}", "K": k, "scratch_config": scratch_tag,
            "finetune_config": ft_tag,
            "scratch_kaon_misid": scratch_metric[METRIC],
            "finetune_kaon_misid": ft_metric[METRIC],
            "finetune_minus_scratch": ft_metric[METRIC] - scratch_metric[METRIC],
            "scratch_auc": scratch_metric["auc_pion_positive"],
            "finetune_auc": ft_metric["auc_pion_positive"],
        })
    for setting, scratch_suffix, ft_suffix in (
        ("interaction off", "int_off_k5", "int_off_k5"),
        ("local interaction off", "local_int_off_k5", "local_int_off_k5"),
    ):
        scratch_tag = f"{SCRATCH}_{scratch_suffix}"
        ft_tag = f"{FT}_{ft_suffix}"
        scratch_metric, _ = metrics_for(scratch_tag, DATA_ROOT / "interaction_ablation_evaluation", labels)
        ft_metric, _ = metrics_for(ft_tag, DATA_ROOT / "small_finetune_best_ablation_evaluation", labels)
        rows.append({
            "setting": setting, "K": "", "scratch_config": scratch_tag,
            "finetune_config": ft_tag,
            "scratch_kaon_misid": scratch_metric[METRIC],
            "finetune_kaon_misid": ft_metric[METRIC],
            "finetune_minus_scratch": ft_metric[METRIC] - scratch_metric[METRIC],
            "scratch_auc": scratch_metric["auc_pion_positive"],
            "finetune_auc": ft_metric["auc_pion_positive"],
        })
    write_csv(OUTPUT / "scratch_vs_finetune.csv", rows)
    (OUTPUT / "scratch_vs_finetune.json").write_text(json.dumps({
        "test_events": len(labels), "top_likelihood_kaon_misid": top_metric[METRIC],
        "selected_lr_baseline": baseline, "rows": rows,
    }, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    sweep = rows[:len(KS)]
    for key, label, color in (
        ("scratch_kaon_misid", "Small scratch", "#1f77b4"),
        ("finetune_kaon_misid", "Small fine-tune", "#d62728"),
    ):
        axes[0].plot(KS, [100 * row[key] for row in sweep], marker="o", label=label, color=color)
    axes[0].axhline(100 * top_metric[METRIC], color="#555555", linestyle="--", label="TOP likelihood")
    axes[0].set_xticks(KS)
    axes[0].set_xlabel("K nearest neighbors")
    axes[0].set_ylabel("K mis-ID at 90% π efficiency (%)")
    axes[0].set_title("Neighbor sweep; both interactions on")
    axes[0].legend()
    variants = [rows[2], rows[7], rows[8]]
    xs = list(range(len(variants)))
    width = 0.35
    for offset, key, label, color in (
        (-1, "scratch_kaon_misid", "Small scratch", "#1f77b4"),
        (1, "finetune_kaon_misid", "Small fine-tune", "#d62728"),
    ):
        axes[1].bar([x + offset * width / 2 for x in xs],
                    [100 * row[key] for row in variants], width, label=label, color=color)
    axes[1].set_xticks(xs, ["both on", "interaction off", "local off"])
    axes[1].set_ylabel("K mis-ID at 90% π efficiency (%)")
    axes[1].set_title("Interaction settings; K=5")
    axes[1].legend()
    fig.suptitle(f"Small scratch vs fine-tune · same {len(labels):,} test events")
    fig.tight_layout()
    save(fig, OUTPUT, "scratch_vs_finetune")
    print(f"Wrote {len(rows)} matched settings to {OUTPUT}")


if __name__ == "__main__":
    main()
