#!/usr/bin/env python3
"""Tell the Belle II TOP experiment sequence in a concise PDF."""

import csv
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.backends.backend_pdf import PdfPages

from belle2_lr_sweep_analysis import DATA_ROOT, load_probabilities, load_test, measure
from build_belle2_experiment_report import (
    OUT, PARt_MAIN, ROOT, draw_reference, load_reference, load_runs, save, setup_roc,
)

PDF = OUT / "belle2_exact_experiment_summary.pdf"
TEMP = OUT / "belle2_exact_experiment_summary.tmp.pdf"
METRIC = "kaon_misid_at_90pct_pion_efficiency"
KS = (1, 3, 5, 8, 12, 16, 24)
TRAIN_FOLDERS = {
    "lite_100": "lr_sweep_a_lite_100",
    "ft_lr": "small_finetune_lr_sweep",
    "scratch_interaction": "interaction_ablation",
    "ft_best": "small_finetune_best_ablation",
}


def pick(runs, stage, suffix):
    matches = [r for r in runs if r.stage == stage and r.tag.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one {stage}/{suffix}, got {len(matches)}")
    return matches[0]


def best(runs, stage, method):
    candidates = [r for r in runs if r.stage == stage and f"_{method}_" in r.tag]
    if not candidates:
        raise ValueError(f"No {method} in {stage}")
    return min(candidates, key=lambda r: r.misid)


def config(stage, run):
    folder = {
        "lite_60": ROOT / "lr_sweep_configs",
        "lite_100": ROOT / "lr_sweep_configs/epoch100",
        "ft_lr": ROOT / "lr_sweep_configs/small_finetune_lr_sweep",
    }[stage]
    return yaml.safe_load((folder / f"{run.tag}.yaml").read_text())


def training_history(run):
    path = (DATA_ROOT / TRAIN_FOLDERS[run.stage] / run.tag /
            f"training_{run.tag}.json")
    raw = json.loads(path.read_text())
    train = np.asarray(raw["train_loss"], dtype=float)
    val = np.asarray(raw["val_loss"], dtype=float)
    if (train.shape != (100,) or val.shape != (100,) or
            not np.isfinite(train).all() or not np.isfinite(val).all()):
        raise ValueError(f"Incomplete 100-epoch training history: {path}")
    return train, val


def draw_training(ax, run):
    train, val = training_history(run)
    epochs = np.arange(1, 101)
    ax.plot(epochs, train, color="#2563eb", lw=1.7, label="Training loss")
    ax.plot(epochs, val, color="#f97316", lw=1.7, label="Validation loss")
    best_epoch = int(np.argmin(val)) + 1
    ax.scatter([best_epoch], [val[best_epoch - 1]], color="#a21caf",
               marker="*", s=75, zorder=4,
               label=f"Lowest val: epoch {best_epoch}")
    ax.set(xlim=(1, 100), xlabel="Epoch in this run", ylabel="Cross-entropy loss")
    ax.grid(alpha=.18)
    ax.legend(fontsize=8)


def probability_hist(ax, prob, labels, column):
    bins = np.linspace(0, 1, 51)
    ymax = 0.0
    for truth, label, color in ((0, "True pion", "#2563eb"),
                                (1, "True kaon", "#f97316")):
        values = prob[labels == truth, column]
        counts, _ = np.histogram(values, bins)
        fractions = counts / len(values)
        ymax = max(ymax, float(fractions.max()))
        ax.stairs(fractions, bins, color=color, lw=1.7, label=label)
    ax.set(xlim=(0, 1), ylim=(0, ymax * 1.08),
           xlabel=f"Predicted P({'pion' if column == 0 else 'kaon'})",
           ylabel="Fraction per 0.02 bin")
    ax.grid(alpha=.17)
    ax.legend(fontsize=8)


def model_page_with_training(pdf, run, data, labels, curves, summaries):
    prob, curve = data[run.key]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.4))
    fig.subplots_adjust(left=.07, right=.97, top=.79, bottom=.08,
                        hspace=.38, wspace=.25)
    fig.text(.07, .96, run.stage_title, fontsize=12, color="#475569")
    fig.text(.07, .915, textwrap.fill(run.short, width=96),
             fontsize=14, weight="bold")
    fig.text(.07, .855, f"Accuracy {run.accuracy*100:.2f}%    "
             f"K mis-ID at 90% pion efficiency {run.misid*100:.2f}%    AUC {run.auc:.4f}",
             fontsize=11, color="#334155")
    draw_reference(axes[0, 0], curves, summaries, names=PARt_MAIN)
    axes[0, 0].plot(curve[0], curve[1], color="#dc2626", lw=2.25,
                    label=f"This model ({run.misid*100:.2f}%)")
    axes[0, 0].scatter([.9], [1 - run.misid], color="#dc2626", s=32, zorder=5)
    setup_roc(axes[0, 0])
    axes[0, 0].set_title("ROC vs TOP and ParT")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    draw_training(axes[0, 1], run)
    axes[0, 1].set_title("Training and validation curves")
    probability_hist(axes[1, 0], prob, labels, 0)
    probability_hist(axes[1, 1], prob, labels, 1)
    axes[1, 0].set_title("Pion probability distribution")
    axes[1, 1].set_title("Kaon probability distribution")
    save(pdf, fig)


def final_roc_with_training(pdf, runs, data, curves, summaries):
    scratch = pick(runs, "scratch_interaction", "small_scratch_k1")
    ft = pick(runs, "ft_best", "small_finetune_best_k16")
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.4))
    fig.subplots_adjust(left=.07, right=.97, top=.89, bottom=.08,
                        hspace=.36, wspace=.26)
    fig.suptitle("Final ROC: best small scratch and fine-tune vs TOP and ParT",
                 fontsize=16, y=.97)
    for ax in axes[0]:
        draw_reference(ax, curves, summaries, names=PARt_MAIN)
        for run, color, label in ((scratch, "#ef4444", "Scratch K=1"),
                                  (ft, "#0ea5e9", "Fine-tune K=16")):
            x, y = data[run.key][1]
            ax.plot(x, y, color=color, lw=2.2,
                    label=f"{label} ({run.misid*100:.2f}%)")
        setup_roc(ax)
        ax.legend(fontsize=7, loc="lower left")
    axes[0, 0].set_title("Full ROC")
    axes[0, 1].set(xlim=(.65, 1), ylim=(.5, .9),
                   title="90% pion-efficiency region")
    draw_training(axes[1, 0], scratch)
    axes[1, 0].set_title("Scratch K=1: training history")
    draw_training(axes[1, 1], ft)
    axes[1, 1].set_title("Fine-tune K=16: training history")
    save(pdf, fig)


def intro(pdf, runs, summaries, top_accuracy):
    scratch = pick(runs, "scratch_interaction", "small_scratch_k1")
    ft = pick(runs, "ft_best", "small_finetune_best_k16")
    rows = [
        ("TOP likelihood", f"{top_accuracy*100:.2f}%", "33.91%"),
        ("ParT 20 ep", "unavailable", "27.36%"),
        ("ParT 40 ep", "unavailable", "25.58%"),
        ("Best small scratch, K=1", f"{scratch.accuracy*100:.2f}%", f"{scratch.misid*100:.2f}%"),
        ("Best small fine-tune, K=16", f"{ft.accuracy*100:.2f}%", f"{ft.misid*100:.2f}%"),
    ]
    fig = plt.figure(figsize=(11.7, 8.3))
    fig.text(.07, .91, "Belle II TOP: experimental progression", fontsize=21, weight="bold")
    fig.text(.07, .855, "Same 154,715-event test set | 5-70 ns hit window | 17-41 retained hits", fontsize=11)
    fig.text(.07, .78, "1  Tune scratch and fine-tune learning rates on lite", fontsize=12)
    fig.text(.07, .735, "2  Increase model size and scan K; observe fine-tune collapse", fontsize=12)
    fig.text(.07, .69, "3  Retune the small fine-tune learning rate", fontsize=12)
    fig.text(.07, .645, "4  Revisit K, global interaction and local pair features", fontsize=12)
    fig.text(.07, .60, "5  Compare final selected models with TOP and ParT ROC", fontsize=12)
    ax = fig.add_axes((.07, .29, .86, .25))
    ax.axis("off")
    table = ax.table(cellText=rows,
                     colLabels=("Reference or selected model", "Accuracy", "K mis-ID @ 90% pi"),
                     colWidths=(.53, .19, .28), loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)
    for cell in table.get_celld().values():
        cell.set_edgecolor("#cbd5e1")
    for j in range(3):
        table[(0, j)].set_facecolor("#e2e8f0")
        table[(0, j)].set_text_props(weight="bold")
    fig.text(.07, .19, "Accuracy: argmax model probability (TOP: sign of logL_pi - logL_K).", fontsize=9.5)
    fig.text(.07, .15, "TOP likelihood was not a model input. ParT per-event scores are unavailable, so its accuracy is not reported.",
             fontsize=9.5)
    fig.text(.07, .10, "All 73 evaluated configurations, including earlier 60-epoch checkpoints: companion all_model_metrics.csv.",
             fontsize=9.5)
    save(pdf, fig)


def lite_lr(pdf, runs):
    scratch_points = sorted((float(config("lite_100", r)["lr"]), r) for r in runs
                            if r.stage == "lite_100" and "_scratch_" in r.tag)
    # For readability show one fine-tune run per base LR: the lowest mis-ID
    # among its tested factors. The complete factor grid remains in the CSV.
    ft_at_lr = {}
    for run in (r for r in runs if r.stage == "lite_100" and "_finetune_" in r.tag):
        cfg = config("lite_100", run)
        lr = float(cfg["lr"])
        if lr not in ft_at_lr or run.misid < ft_at_lr[lr][0].misid:
            ft_at_lr[lr] = (run, float(cfg["lr_factor"]))
    ft_points = sorted(ft_at_lr.items())
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8))
    fig.subplots_adjust(left=.08, right=.98, top=.72, bottom=.17, wspace=.24)
    fig.suptitle("Step 1: lite learning-rate scan (100 epochs)", fontsize=17, y=.97)
    fig.text(.5, .87, "X = base learning rate; Y = K mis-ID at 90% pion efficiency. Lower is better.",
             ha="center", fontsize=11)
    fig.text(.5, .82, "Fine-tune shows the best tested factor at each base LR; labels give that factor. Full scan: all_model_metrics.csv.",
             ha="center", fontsize=9.5, color="#475569")

    axes[0].plot([x for x, _ in scratch_points],
                 [100 * r.misid for _, r in scratch_points], marker="o", lw=2.2,
                 color="#2563eb")
    for lr, run in scratch_points:
        axes[0].annotate(f"{run.misid*100:.2f}%", (lr, run.misid*100),
                         xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
    axes[0].set_title("Scratch: three base LRs")

    axes[1].plot([lr for lr, _ in ft_points],
                 [100 * r.misid for _, (r, _) in ft_points], marker="o", lw=2.2,
                 color="#dc2626")
    offsets = {3e-5: (-14, 11), 4e-5: (-2, -20), 5e-5: (16, 11), 1e-4: (-15, -22)}
    for lr, (run, factor) in ft_points:
        label = f"factor {factor:g}\n{run.misid*100:.2f}%"
        axes[1].annotate(label, (lr, run.misid*100),
                         xytext=offsets.get(lr, (0, 10)), textcoords="offset points",
                         ha="center", fontsize=8.3)
    axes[1].set_title("Fine-tune: lowest mis-ID factor at each LR")
    for ax in axes:
        ax.set(xscale="log", ylim=(15, 95), xlabel="Base learning rate",
               ylabel="K mis-ID at 90% pion efficiency (%)")
        ax.grid(alpha=.18)
    scratch = best(runs, "lite_100", "scratch")
    ft = best(runs, "lite_100", "finetune")
    fig.text(.5, .05, f"Best: scratch LR=1e-4 -> {scratch.misid*100:.2f}%; "
             f"fine-tune LR=5e-5, factor=6 -> {ft.misid*100:.2f}%",
             ha="center", fontsize=11, weight="bold")
    save(pdf, fig)


def initial_k(pdf, runs):
    scratch = [pick(runs, "size_followup", "small_scratch_lr1e-4_epoch100") if k == 5
               else pick(runs, "scratch_interaction", f"small_scratch_k{k}") for k in KS]
    ft = [pick(runs, "ft_legacy", f"small_finetune_lr5e-5_factor6_k{k}") for k in KS]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8), constrained_layout=True)
    for ax, field, ylabel, ylim in (
        (axes[0], "misid", "K mis-ID at 90% pion efficiency (%)", (15, 95)),
        (axes[1], "accuracy", "Accuracy at argmax (%)", (45, 90)),
    ):
        for group, color, label in ((scratch, "#2563eb", "Small scratch"),
                                    (ft, "#dc2626", "Initial small fine-tune")):
            ax.plot(KS, [100 * getattr(r, field) for r in group], marker="o", lw=2,
                    color=color, label=label)
        ax.set(xticks=KS, xlabel="K nearest neighbors", ylabel=ylabel, ylim=ylim)
        ax.grid(alpha=.18)
        ax.legend(fontsize=9)
    fig.suptitle("Step 2: first small K scan | lite-tuned fine-tune LR=5e-5, factor=6 collapsed",
                 fontsize=14)
    save(pdf, fig)


def small_ft_lr(pdf, runs):
    group = [r for r in runs if r.stage == "ft_lr"]
    scratch_k5 = pick(runs, "size_followup", "small_scratch_lr1e-4_epoch100")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8), constrained_layout=True)
    for factor, color in ((1, "#2563eb"), (2, "#f97316"), (3, "#16a34a")):
        points = sorted((float(config("ft_lr", r)["lr"]), r) for r in group
                        if float(config("ft_lr", r)["lr_factor"]) == factor)
        for ax in axes:
            ax.plot([x for x, _ in points], [100 * r.misid for _, r in points],
                    marker="o", lw=2, color=color, label=f"factor {factor}")
    for ax in axes:
        ax.axhline(scratch_k5.misid * 100, color="#64748b", ls="--", lw=1.4,
                   label=f"Scratch K=5 ({scratch_k5.misid*100:.2f}%)")
        ax.set(xscale="log", xlabel="Base learning rate",
               ylabel="K mis-ID at 90% pion efficiency (%)")
        ax.grid(alpha=.18)
        ax.legend(fontsize=8)
    axes[0].set(ylim=(18, 95), title="Full LR sweep")
    axes[1].set(ylim=(20, 30), title="Useful region")
    winner = best(runs, "ft_lr", "finetune")
    fig.suptitle(f"Step 3: retune small fine-tune at K=5 | best base LR=2e-5, factor=2: "
                 f"{winner.misid*100:.2f}% mis-ID, {winner.accuracy*100:.2f}% accuracy", fontsize=13)
    save(pdf, fig)


def retuned_k(pdf, runs):
    scratch = [pick(runs, "size_followup", "small_scratch_lr1e-4_epoch100") if k == 5
               else pick(runs, "scratch_interaction", f"small_scratch_k{k}") for k in KS]
    ft = [pick(runs, "ft_lr", "small_finetune_k5_lr2e-5_factor2") if k == 5
          else pick(runs, "ft_best", f"small_finetune_best_k{k}") for k in KS]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8), constrained_layout=True)
    for ax, field, ylabel, ylim in (
        (axes[0], "misid", "K mis-ID at 90% pion efficiency (%)", (20, 24)),
        (axes[1], "accuracy", "Accuracy at argmax (%)", (83, 87)),
    ):
        for group, color, label in ((scratch, "#2563eb", "Small scratch"),
                                    (ft, "#dc2626", "Retuned small fine-tune")):
            ax.plot(KS, [100 * getattr(r, field) for r in group], marker="o", lw=2,
                    color=color, label=label)
        ax.set(xticks=KS, xlabel="K nearest neighbors", ylabel=ylabel, ylim=ylim)
        ax.grid(alpha=.18)
        ax.legend(fontsize=9)
    fig.suptitle("Step 4: repeat K scan with the retuned fine-tune LR | K=5 and K=16 are close",
                 fontsize=14)
    save(pdf, fig)


def interaction(pdf, runs):
    scratch = [pick(runs, "size_followup", "small_scratch_lr1e-4_epoch100"),
               pick(runs, "scratch_interaction", "small_scratch_int_off_k5"),
               pick(runs, "scratch_interaction", "small_scratch_local_int_off_k5")]
    ft = [pick(runs, "ft_lr", "small_finetune_k5_lr2e-5_factor2"),
          pick(runs, "ft_best", "small_finetune_best_int_off_k5"),
          pick(runs, "ft_best", "small_finetune_best_local_int_off_k5")]
    best_k = [
        ("Scratch K=1", pick(runs, "scratch_interaction", "small_scratch_k1"),
         pick(runs, "best_k_local_off", "small_scratch_best_local_int_off_k1")),
        ("Fine-tune K=16", pick(runs, "ft_best", "small_finetune_best_k16"),
         pick(runs, "best_k_local_off", "small_finetune_best_local_int_off_k16")),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8))
    fig.subplots_adjust(left=.075, right=.98, top=.73, bottom=.17, wspace=.22)
    fig.suptitle("Step 5: interaction and local pair-feature controls", fontsize=17, y=.96)
    fig.text(.5, .865, "Global off disables interaction bias; local off removes extra local pair features (KNN remains).",
             ha="center", fontsize=10, color="#475569")
    fig.text(.5, .81, "Bar labels give accuracy at argmax; bar heights give K mis-ID at 90% pion efficiency.",
             ha="center", fontsize=10, color="#475569")

    def bars(ax, xs, group, offset, color, label, hatch=None):
        values = [100 * r.misid for r in group]
        drawn = ax.bar(xs + offset, values, width=.34, color=color, label=label,
                       edgecolor="white", hatch=hatch, alpha=.92 if hatch is None else .58)
        for bar, run in zip(drawn, group):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .07,
                    f"{run.accuracy*100:.2f}%", ha="center", fontsize=8)

    xs = np.arange(3)
    bars(axes[0], xs, scratch, -.18, "#2563eb", "Scratch")
    bars(axes[0], xs, ft, .18, "#dc2626", "Fine-tune")
    axes[0].set(xticks=xs, xticklabels=("Both on", "Global off", "Local off"),
                ylim=(0, 25.5), title="Matched K=5 experiments")
    axes[0].legend(fontsize=9)
    xs = np.arange(2)
    bars(axes[1], xs, [x[1] for x in best_k], -.18, "#2563eb", "Both on")
    bars(axes[1], xs, [x[2] for x in best_k], .18, "#dc2626", "Local off", hatch="//")
    axes[1].set(xticks=xs, xticklabels=[x[0] for x in best_k], ylim=(0, 26.5),
                title="Local features at each method's best K")
    axes[1].legend(fontsize=9)
    for ax in axes:
        ax.set_ylabel("K mis-ID at 90% pion efficiency (%)")
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    save(pdf, fig)


def main():
    runs = load_runs()
    recorded = {(row["stage"], row["config"]): row for row in
                csv.DictReader((OUT / "all_model_metrics.csv").open())}
    for run in runs:
        if not np.isfinite(run.accuracy):
            run.accuracy = float(recorded[(run.stage, run.tag)]["accuracy_at_argmax"])
    labels, top_score = load_test()
    top_metric, top_curve = measure(labels, top_score)
    top_accuracy = float(np.mean(np.where(top_score >= 0, 0, 1) == labels))
    curves, summaries = load_reference(len(labels), top_metric, top_curve)
    lite_scratch = best(runs, "lite_100", "scratch")
    lite_ft = best(runs, "lite_100", "finetune")
    small_ft_k5 = pick(runs, "ft_lr", "small_finetune_k5_lr2e-5_factor2")
    scratch_best = pick(runs, "scratch_interaction", "small_scratch_k1")
    ft_best = pick(runs, "ft_best", "small_finetune_best_k16")
    chosen = [lite_scratch, lite_ft, small_ft_k5, scratch_best, ft_best]
    data = {}
    for run in chosen:
        prob = load_probabilities(run.tag, labels, run.pred_root)
        metric, curve = measure(labels, prob[:, 0])
        accuracy = float(np.mean(prob.argmax(axis=1) == labels))
        if abs(metric[METRIC] - run.misid) > 1e-7 or abs(accuracy - run.accuracy) > 1e-7:
            raise ValueError(f"Prediction metrics disagree with report table: {run.key}")
        data[run.key] = (prob, curve)
    if len(recorded) != len(runs):
        raise ValueError("Companion metrics CSV is incomplete")
    metadata = {"Title": "Belle II TOP experiments in chronological order", "Author": "OmniBelle"}
    with PdfPages(TEMP, metadata=metadata) as pdf:
        intro(pdf, runs, summaries, top_accuracy)
        lite_lr(pdf, runs)
        model_page_with_training(pdf, lite_scratch, data, labels, curves, summaries)
        model_page_with_training(pdf, lite_ft, data, labels, curves, summaries)
        initial_k(pdf, runs)
        small_ft_lr(pdf, runs)
        model_page_with_training(pdf, small_ft_k5, data, labels, curves, summaries)
        retuned_k(pdf, runs)
        interaction(pdf, runs)
        final_roc_with_training(pdf, runs, data, curves, summaries)
    TEMP.replace(PDF)
    print(f"Chronological PDF: {PDF}")
    print("Pages: 10; complete numeric table: all_model_metrics.csv")


if __name__ == "__main__":
    main()
