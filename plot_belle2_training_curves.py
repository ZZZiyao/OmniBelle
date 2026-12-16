#!/usr/bin/env python3
"""Reconstruct and plot Belle II input-variant and Parquet training histories."""

import glob
import json
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages


HERE = Path(__file__).resolve().parent
LOGS = Path("/pscratch/sd/x/xziyao/logs/belle2_kanata")
CHECKPOINTS = Path("/pscratch/sd/x/xziyao/omnilearned_checkpoints/belle2_kanata_part")
EPOCH = re.compile(
    r"0: Epoch \[(\d+)/60\] Loss: ([0-9.eE+-]+), "
    r"Val Loss: ([0-9.eE+-]+), lr: ([0-9.eE+-]+)"
)


def log_history(paths, name, expected_start):
    if not paths:
        raise FileNotFoundError(f"No training log for {name}")
    data = {}
    for path in paths:
        for match in EPOCH.finditer(path.read_text(errors="replace")):
            epoch = int(match.group(1))
            values = (float(match.group(2)), float(match.group(3)))
            if epoch in data and not np.allclose(data[epoch], values, atol=5e-4, rtol=0):
                raise ValueError(f"Conflicting epoch {epoch} for {name}")
            data[epoch] = values
    expected = set(range(expected_start, 61))
    if set(data) != expected:
        raise ValueError(f"{name}: missing {sorted(expected - set(data))}; "
                         f"unexpected {sorted(set(data) - expected)}")
    train = np.full(60, np.nan)
    val = np.full(60, np.nan)
    for epoch, (a, b) in data.items():
        train[epoch - 1], val[epoch - 1] = a, b
    return {"train": train, "val": val, "source": [str(p) for p in paths]}


def teacher_history(variant, run):
    suffix = "_interactive" if run == "interactive" else ""
    tag = f"belle2_part_teacher_{variant}{suffix}"
    path = CHECKPOINTS / f"teacher_{variant}{suffix}" / f"training_{tag}.json"
    raw = json.loads(path.read_text())
    train = np.asarray(raw["train_loss"], dtype=float)
    val = np.asarray(raw["val_loss"], dtype=float)
    if train.shape != (60,) or val.shape != (60,) or not np.isfinite(train).all() or not np.isfinite(val).all():
        raise ValueError(f"Incomplete teacher history: {path}")
    return {"train": train, "val": val, "source": [str(path)]}


def draw_panel(ax, title, history, missing_note=False, log_y=False):
    epochs = np.arange(1, 61)
    ax.plot(epochs, history["train"], color="#2563eb", lw=1.7, label="Training")
    ax.plot(epochs, history["val"], color="#e76f51", lw=1.7, label="Validation")
    best = int(np.nanargmin(history["val"]))
    ax.scatter(best + 1, history["val"][best], color="#a21caf", marker="*",
               s=80, zorder=5,
               label=f"Best shown: {history['val'][best]:.4f} (epoch {best + 1})")
    if missing_note:
        ax.axvspan(0.5, 19.5, color="0.9", alpha=0.65, zorder=-1)
        ax.text(2, 0.96, "Epochs 1–19: loss log unavailable",
                transform=ax.get_xaxis_transform(), fontsize=8, va="top")
    if log_y:
        ax.set_yscale("log")
    ax.set(title=title, xlabel="Epoch", ylabel="Cross-entropy loss", xlim=(1, 60))
    ax.grid(alpha=0.2)
    legend_location = "lower left" if missing_note else ("lower right" if log_y else "upper right")
    ax.legend(loc=legend_location, fontsize=8)


def save_group(data, panels, title, stem, pdf):
    rows, cols = (2, 2) if len(panels) == 4 else (1, 2)
    fig, axes = plt.subplots(rows, cols, figsize=(13.5, 9 if rows == 2 else 5.3),
                             constrained_layout=True)
    axes = np.asarray(axes).ravel()
    for ax, (key, label, missing, log_y) in zip(axes, panels):
        draw_panel(ax, label, data[key], missing_note=missing, log_y=log_y)
    fig.suptitle(title, fontsize=15)
    fig.savefig(HERE / f"{stem}.png", dpi=200)
    fig.savefig(HERE / f"{stem}.pdf")
    pdf.savefig(fig)
    plt.close(fig)


def main():
    data = {}
    for variant in ("A", "D"):
        data[f"{variant}_scratch_interactive"] = log_history(
            [LOGS / f"continue_{variant}_lite.log"],
            f"{variant} scratch interactive", expected_start=20)
        data[f"{variant}_finetune_interactive"] = log_history(
            [LOGS / f"continue_{variant}_lite_finetune.log"],
            f"{variant} fine-tune interactive", expected_start=1)
        data[f"{variant}_finetune_regular"] = log_history(
            [Path(p) for p in sorted(glob.glob(str(LOGS / f"belle2-{variant}-lite-ft-regular-*.out")))],
            f"{variant} fine-tune regular", expected_start=1)
    for run in ("interactive", "batch"):
        for variant in ("scratch", "finetune"):
            data[f"teacher_{variant}_{run}"] = teacher_history(variant, run)

    with PdfPages(HERE / "belle2_training_curves_all.pdf") as pdf:
        save_group(data, [
            ("A_scratch_interactive", "Core inputs — scratch", True, False),
            ("D_scratch_interactive", "Expanded inputs — scratch", True, False),
            ("A_finetune_interactive", "Core inputs — fine-tune", False, False),
            ("D_finetune_interactive", "Expanded inputs — fine-tune", False, False),
        ], "Core vs expanded inputs — interactive runs", "training_curves_feature_variants_interactive", pdf)
        save_group(data, [
            ("A_finetune_regular", "Core inputs — fine-tune", False, False),
            ("D_finetune_regular", "Expanded inputs — fine-tune", False, False),
        ], "Core vs expanded inputs — Regular runs", "training_curves_feature_variants_regular", pdf)
        for run in ("interactive", "batch"):
            label = "interactive" if run == "interactive" else "Regular"
            save_group(data, [
                (f"teacher_scratch_{run}", "Scratch", False, False),
                (f"teacher_finetune_{run}", "Fine-tune (log scale)", False, True),
            ], f"Parquet experiments — {label} runs",
                f"training_curves_parquet_{run}", pdf)

    for current, previous in (
        ("training_curves_feature_variants_interactive", "training_curves_ad_interactive"),
        ("training_curves_feature_variants_regular", "training_curves_ad_regular"),
        ("training_curves_parquet_interactive", "training_curves_fixed_iteration_interactive"),
        ("training_curves_parquet_batch", "training_curves_fixed_iteration_batch"),
        ("training_curves_parquet_interactive", "training_curves_teacher_interactive"),
        ("training_curves_parquet_batch", "training_curves_teacher_batch"),
    ):
        for ext in ("png", "pdf"):
            shutil.copyfile(HERE / f"{current}.{ext}", HERE / f"{previous}.{ext}")

    summary = {}
    for name, history in data.items():
        val = history["val"]
        best = int(np.nanargmin(val))
        summary[name] = {
            "recorded_epochs": int(np.isfinite(val).sum()),
            "missing_epochs": (np.flatnonzero(~np.isfinite(val)) + 1).tolist(),
            "best_recorded_epoch": best + 1,
            "best_recorded_val_loss": float(val[best]),
            "final_train_loss": float(history["train"][-1]),
            "final_val_loss": float(val[-1]),
            "sources": history["source"],
        }
    (HERE / "belle2_training_curves_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, item in summary.items():
        print(f"{name}: {item['recorded_epochs']}/60 epochs; "
              f"best shown epoch {item['best_recorded_epoch']} "
              f"val {item['best_recorded_val_loss']:.4f}")


if __name__ == "__main__":
    main()
