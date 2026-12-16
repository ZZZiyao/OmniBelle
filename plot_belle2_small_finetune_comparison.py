#!/usr/bin/env python3
"""Compare matched small scratch and fine-tune runs on the same test events."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from belle2_lr_sweep_analysis import DATA_ROOT, ROOT, load_probabilities, load_test, measure
from plot_belle2_roc import save


OUTPUT = ROOT / "lr_sweep_plots/small_finetune_ablation"
SCRATCH_ABLATION = DATA_ROOT / "interaction_ablation_evaluation"
SCRATCH_BASELINE = DATA_ROOT / "model_size_followup_evaluation"
FINETUNE = DATA_ROOT / "small_finetune_ablation_evaluation"
FT_PREFIX = "belle2_exact_a_small_finetune_lr5e-5_factor6"
SCRATCH_PREFIX = "belle2_exact_a_small_scratch"
SETTINGS = (
    ("K=1", f"{SCRATCH_PREFIX}_k1", f"{FT_PREFIX}_k1", SCRATCH_ABLATION, 1),
    ("K=3", f"{SCRATCH_PREFIX}_k3", f"{FT_PREFIX}_k3", SCRATCH_ABLATION, 3),
    ("K=5", f"{SCRATCH_PREFIX}_lr1e-4_epoch100", f"{FT_PREFIX}_k5", SCRATCH_BASELINE, 5),
    ("K=8", f"{SCRATCH_PREFIX}_k8", f"{FT_PREFIX}_k8", SCRATCH_ABLATION, 8),
    ("K=12", f"{SCRATCH_PREFIX}_k12", f"{FT_PREFIX}_k12", SCRATCH_ABLATION, 12),
    ("K=16", f"{SCRATCH_PREFIX}_k16", f"{FT_PREFIX}_k16", SCRATCH_ABLATION, 16),
    ("K=24", f"{SCRATCH_PREFIX}_k24", f"{FT_PREFIX}_k24", SCRATCH_ABLATION, 24),
    ("interaction off", f"{SCRATCH_PREFIX}_int_off_k5", f"{FT_PREFIX}_int_off_k5", SCRATCH_ABLATION, None),
    ("local interaction off", f"{SCRATCH_PREFIX}_local_int_off_k5", f"{FT_PREFIX}_local_int_off_k5", SCRATCH_ABLATION, None),
)
MISID = "kaon_misid_at_90pct_pion_efficiency"


def main() -> None:
    labels, top_score = load_test()
    top_metric, _ = measure(labels, top_score)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for setting, scratch_tag, ft_tag, scratch_root, k in SETTINGS:
        scratch_prob = load_probabilities(scratch_tag, labels, scratch_root)
        ft_prob = load_probabilities(ft_tag, labels, FINETUNE)
        scratch_metric, _ = measure(labels, scratch_prob[:, 0])
        ft_metric, _ = measure(labels, ft_prob[:, 0])
        rows.append({
            "setting": setting,
            "K": k,
            "scratch_config": scratch_tag,
            "finetune_config": ft_tag,
            "scratch_kaon_misid": scratch_metric[MISID],
            "finetune_kaon_misid": ft_metric[MISID],
            "finetune_minus_scratch": ft_metric[MISID] - scratch_metric[MISID],
            "scratch_auc": scratch_metric["auc_pion_positive"],
            "finetune_auc": ft_metric["auc_pion_positive"],
        })
    with (OUTPUT / "scratch_vs_finetune.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT / "scratch_vs_finetune.json").write_text(json.dumps({
        "test_events": len(labels), "top_likelihood_kaon_misid": top_metric[MISID],
        "rows": rows,
    }, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    sweep = [row for row in rows if row["K"] is not None]
    for key, label, color in (
        ("scratch_kaon_misid", "Small scratch", "#1f77b4"),
        ("finetune_kaon_misid", "Small fine-tune", "#d62728"),
    ):
        axes[0].plot([row["K"] for row in sweep],
                     [100 * row[key] for row in sweep],
                     marker="o", label=label, color=color)
    axes[0].axhline(100 * top_metric[MISID], color="#555555", linestyle="--", label="TOP likelihood")
    axes[0].set_xticks([row["K"] for row in sweep])
    axes[0].set_xlabel("K nearest neighbors")
    axes[0].set_ylabel("K mis-ID at 90% π efficiency (%)")
    axes[0].set_title("Neighbor sweep; both interactions on")
    axes[0].legend()

    variants = [rows[2], rows[7], rows[8]]
    xs = list(range(len(variants)))
    width = 0.35
    axes[1].bar([x - width / 2 for x in xs],
                [100 * row["scratch_kaon_misid"] for row in variants],
                width, label="Small scratch", color="#1f77b4")
    axes[1].bar([x + width / 2 for x in xs],
                [100 * row["finetune_kaon_misid"] for row in variants],
                width, label="Small fine-tune", color="#d62728")
    axes[1].set_xticks(xs, ["both on", "interaction off", "local off"])
    axes[1].set_ylabel("K mis-ID at 90% π efficiency (%)")
    axes[1].set_title("Interaction settings; K=5")
    axes[1].legend()
    fig.suptitle(f"Small scratch vs fine-tune · same {len(labels):,} test events")
    fig.tight_layout()
    save(fig, OUTPUT, "scratch_vs_finetune")
    print(f"Compared {len(rows)} matched settings: {OUTPUT}")


if __name__ == "__main__":
    main()
