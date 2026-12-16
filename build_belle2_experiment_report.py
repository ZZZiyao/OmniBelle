#!/usr/bin/env python3
"""Build a reproducible PDF of exact-cut Belle II experiments and ParT ROC."""

import csv
import json
import textwrap
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from belle2_lr_sweep_analysis import DATA_ROOT, ROOT, load_probabilities, load_test, measure


OUT = ROOT / "reports/belle2_exact_experiments"
PDF = OUT / "belle2_exact_experiment_detailed.pdf"
TEMP_PDF = OUT / "belle2_exact_experiment_detailed.tmp.pdf"
MAIN_METRIC = "kaon_misid_at_90pct_pion_efficiency"
REFERENCE_POINTS = ROOT / "roc_points.csv"
REFERENCE_SUMMARY = ROOT / "roc_summary.csv"
STAGES = (
    ("lite_60", "Lite LR scan | initial", ROOT / "lr_sweep_plots", DATA_ROOT / "lr_sweep_a_lite_evaluation"),
    ("lite_100", "Lite LR scan | 100 epochs", ROOT / "lr_sweep_plots/epoch100", DATA_ROOT / "lr_sweep_a_lite_100_evaluation"),
    ("size_followup", "Model size follow-up", ROOT / "lr_sweep_plots/followup", DATA_ROOT / "model_size_followup_evaluation"),
    ("scratch_interaction", "Scratch interaction and K scan", ROOT / "lr_sweep_plots/interaction_ablation", DATA_ROOT / "interaction_ablation_evaluation"),
    ("ft_legacy", "Earlier small fine-tune K scan", ROOT / "lr_sweep_plots/small_finetune_ablation", DATA_ROOT / "small_finetune_ablation_evaluation"),
    ("ft_lr", "Small fine-tune LR scan", ROOT / "lr_sweep_plots/small_finetune_lr_sweep", DATA_ROOT / "small_finetune_lr_sweep_evaluation"),
    ("ft_best", "Selected small fine-tune ablations", ROOT / "lr_sweep_plots/small_finetune_best_ablation", DATA_ROOT / "small_finetune_best_ablation_evaluation"),
)
PARt_MAIN = ("TOP_likelihood", "ParT_1.24M_20ep", "ParT_1.24M_40ep")
REF_COLORS = {"TOP_likelihood": "#666666", "ParT_1.24M_20ep": "#8b5cf6",
              "ParT_1.24M_40ep": "#111827", "ParT_619k_20ep": "#c084fc",
              "ParT+TOPlikelihood_1.24M_20ep": "#a855f7"}


@dataclass
class Run:
    stage: str
    stage_title: str
    tag: str
    pred_root: Path
    accuracy: float
    misid: float
    auc: float

    @property
    def key(self):
        return f"{self.stage}:{self.tag}"

    @property
    def short(self):
        return self.tag.removeprefix("belle2_exact_a_")


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def close(actual, expected, description, tol=1e-7):
    if not np.isclose(actual, expected, atol=tol, rtol=0):
        raise ValueError(f"{description}: {actual} != {expected}")


def load_runs():
    runs = []
    for stage, title, folder, pred_root in STAGES:
        rows = [r for r in csv_rows(folder / "metrics.csv") if r["config"] != "TOP"]
        accuracy = {r["config"]: float(r["argmax_accuracy"])
                    for r in csv_rows(folder / "probability_metrics.csv")}
        if len(rows) != len(accuracy) or {r["config"] for r in rows} != set(accuracy):
            raise ValueError(f"Missing or duplicate accuracy in {folder}")
        for row in rows:
            tag = row["config"]
            runs.append(Run(stage, title, tag, pred_root, accuracy[tag],
                            float(row[MAIN_METRIC]), float(row["auc_pion_positive"])))
    chosen = json.loads((ROOT / "lr_sweep_configs/small_best_k_local_off/selection.json").read_text())
    rows = {r["local_off_config"]: r for r in csv_rows(
        ROOT / "lr_sweep_plots/small_best_k_local_off/best_k_local_off.csv")}
    if len(chosen) != 2 or set(rows) != {t["tag"] for t in chosen}:
        raise ValueError("Expected both best-K local-off controls")
    for task in chosen:
        tag = task["tag"]
        if not task["run"]:
            continue  # Already represented by the K=5 local-off experiment.
        row = rows[tag]
        runs.append(Run("best_k_local_off", "Best-K local interaction off", tag,
                        Path(task["prediction_root"]), float("nan"),
                        float(row["local_off_kaon_misid"]), float(row["local_off_auc"])))
    if len(runs) != 73 or len({run.key for run in runs}) != len(runs):
        raise ValueError(f"Expected 73 distinct run-stage pairs, found {len(runs)}")
    return runs


def load_reference(n_events, top_metric, top_curve):
    summaries = {r["curve"]: r for r in csv_rows(REFERENCE_SUMMARY)}
    curves = {}
    for row in csv_rows(REFERENCE_POINTS):
        curves.setdefault(row["curve"], [[], []])
        curves[row["curve"]][0].append(float(row["pi_efficiency"]))
        curves[row["curve"]][1].append(float(row["k_misid_rate"]))
    if set(curves) != set(summaries):
        raise ValueError("ParT ROC point and summary curve names differ")
    for name, (x, y) in curves.items():
        x, y = np.asarray(x), np.asarray(y)
        if (len(x) < 100 or int(summaries[name]["n_test_events"]) != n_events
                or np.any(np.diff(x) < -1e-9) or np.any(np.diff(y) < -1e-9)
                or x.min() < 0 or x.max() > 1 or y.min() < 0 or y.max() > 1):
            raise ValueError(f"Invalid reference ROC curve {name}")
        curves[name] = (x, 1 - y)
    close(float(summaries["TOP_likelihood"]["k_misid_at_pi_eff_0.90_percent"]),
          top_metric[MAIN_METRIC] * 100, "TOP reference (%)", tol=0.02)
    # Plot the original TOP likelihood reconstructed from test.h5, rather than
    # relying on the collaborator's sampled CSV for this baseline.
    curves["TOP_likelihood"] = top_curve
    return curves, summaries


def read_predictions(runs, labels):
    result = {}
    for i, run in enumerate(runs, 1):
        prob = load_probabilities(run.tag, labels, run.pred_root)
        metric, curve = measure(labels, prob[:, 0])
        accuracy = float(np.mean(prob.argmax(axis=1) == labels))
        close(metric[MAIN_METRIC], run.misid, f"{run.key} mis-ID")
        close(metric["auc_pion_positive"], run.auc, f"{run.key} AUC")
        if np.isfinite(run.accuracy):
            close(accuracy, run.accuracy, f"{run.key} accuracy")
        else:
            run.accuracy = accuracy
        result[run.key] = (prob, curve)
        if i % 10 == 0 or i == len(runs):
            print(f"Validated {i}/{len(runs)} prediction sets", flush=True)
    return result


def write_metrics(runs):
    with (OUT / "all_model_metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("stage", "stage_title", "config", "accuracy_at_argmax",
                         "kaon_misid_at_90pct_pion_efficiency", "auc_pion_positive",
                         "prediction_root"))
        for run in runs:
            writer.writerow((run.stage, run.stage_title, run.tag, run.accuracy,
                             run.misid, run.auc, run.pred_root))


def save(pdf, fig):
    pdf.savefig(fig)
    plt.close(fig)


def draw_reference(ax, curves, summaries, names=PARt_MAIN):
    for name in names:
        x, rejection = curves[name]
        misid = float(summaries[name]["k_misid_at_pi_eff_0.90_percent"])
        label = {"TOP_likelihood": "TOP likelihood", "ParT_1.24M_20ep": "ParT 20 ep",
                 "ParT_1.24M_40ep": "ParT 40 ep",
                 "ParT_619k_20ep": "ParT 619k, 20 ep",
                 "ParT+TOPlikelihood_1.24M_20ep": "ParT + TOP, 20 ep"}[name]
        ax.plot(x, rejection, lw=1.6, color=REF_COLORS[name],
                ls="--" if name == "TOP_likelihood" else "-",
                label=f"{label} ({misid:.2f}%)")


def setup_roc(ax):
    ax.axvline(.9, color="0.75", lw=.8, ls=":")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Pion efficiency",
           ylabel="Kaon rejection = 1 - K mis-ID")
    ax.grid(alpha=.18)


def cover(pdf, runs, summaries, n, top_accuracy):
    fig = plt.figure(figsize=(11.7, 8.3))
    fig.patch.set_facecolor("#f8fafc")
    fig.text(.07, .88, "Belle II TOP: exact-cut PID experiments", fontsize=24,
             weight="bold", color="#111827")
    fig.text(.07, .82, "Small / lite OmniBelle models compared with ParT and TOP likelihood",
             fontsize=13, color="#475569")
    best = min(runs, key=lambda r: r.misid)
    ft = min((r for r in runs if "finetune" in r.tag and "small" in r.tag),
             key=lambda r: r.misid)
    rows = [
        ("Best OmniBelle", best.short, f"{best.accuracy*100:.2f}%", f"{best.misid*100:.2f}%"),
        ("Best small fine-tune", ft.short, f"{ft.accuracy*100:.2f}%", f"{ft.misid*100:.2f}%"),
        ("ParT 1.24M, 40 ep", "reference ROC", "unavailable",
         f"{float(summaries['ParT_1.24M_40ep']['k_misid_at_pi_eff_0.90_percent']):.2f}%"),
        ("TOP likelihood", "logL_pi >= logL_K", f"{top_accuracy*100:.2f}%",
         f"{float(summaries['TOP_likelihood']['k_misid_at_pi_eff_0.90_percent']):.2f}%"),
    ]
    ax = fig.add_axes((.07, .42, .87, .32))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=("Series", "Configuration", "Accuracy", "K mis-ID @ 90% pi"),
                     loc="center", cellLoc="left", colWidths=(.23, .41, .16, .20))
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.2)
    for cell in table.get_celld().values():
        cell.set_edgecolor("#cbd5e1")
    for j in range(4):
        table[(0, j)].set_facecolor("#e2e8f0")
        table[(0, j)].set_text_props(weight="bold")
    fig.text(.07, .32, f"Test set: {n:,} events | 5-70 ns hits | 17-41 retained hits | file-level split",
             fontsize=11, color="#334155")
    fig.text(.07, .26, f"Included: {len(runs)} model evaluations in {len(set(r.stage for r in runs))} experiment stages.",
             fontsize=11, color="#334155")
    fig.text(.07, .16, "Accuracy = argmax of P(pi), P(K).  K mis-ID = interpolated ROC value at 90% pion efficiency.",
             fontsize=10, color="#475569")
    fig.text(.07, .135, "Model inputs: hit row, column, time; track momentum and extHit x, z. TOP likelihood is evaluation-only.",
             fontsize=9, color="#475569")
    fig.text(.07, .10, "TOP accuracy uses logL_pi >= logL_K. ParT accuracy needs per-event scores; ROC CSV cannot provide it.",
             fontsize=10, color="#475569")
    save(pdf, fig)


def reference_metrics_page(pdf, summaries, top_accuracy):
    fig = plt.figure(figsize=(11.7, 8.3))
    fig.text(.07, .91, "External ROC reference metrics", fontsize=19, weight="bold")
    fig.text(.07, .85, "ParT CSV from collaborator; TOP likelihood recomputed from the original test HDF5.",
             fontsize=11, color="#475569")
    rows = []
    for name, row in summaries.items():
        display = name.replace("_", " ")
        accuracy = f"{top_accuracy*100:.2f}" if name == "TOP_likelihood" else "n/a"
        rows.append((display, row["n_test_events"], accuracy,
                     f"{float(row['k_misid_at_pi_eff_0.90_percent']):.2f}",
                     f"{float(row['auc']):.4f}"))
    ax = fig.add_axes((.07, .42, .86, .34))
    ax.axis("off")
    table = ax.table(cellText=rows,
                     colLabels=("Curve", "Test events", "Accuracy %", "K mis-ID %", "AUC"),
                     colWidths=(.41, .16, .14, .15, .14), cellLoc="left", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.1)
    for cell in table.get_celld().values():
        cell.set_edgecolor("#cbd5e1")
    for j in range(5):
        table[(0, j)].set_facecolor("#e2e8f0")
        table[(0, j)].set_text_props(weight="bold")
    fig.text(.07, .30, "K mis-ID is measured at 90% pion efficiency. AUC uses pion as the positive class.",
             fontsize=10, color="#334155")
    fig.text(.07, .24, "TOP accuracy predicts pion when logL_pi >= logL_K; model accuracy uses argmax probability.",
             fontsize=10, color="#334155")
    fig.text(.07, .18, "ParT accuracy and probability histograms are unavailable without test_scores.parquet.",
             fontsize=10, color="#334155")
    save(pdf, fig)


def reference_page(pdf, runs, data, curves, summaries, names=None, title=None):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8), constrained_layout=True)
    names = tuple(summaries) if names is None else names
    best = min(runs, key=lambda r: r.misid)
    ft = min((r for r in runs if "finetune" in r.tag and "small" in r.tag),
             key=lambda r: r.misid)
    for ax in axes:
        draw_reference(ax, curves, summaries, names)
        for run, color, label in ((best, "#ef4444", "Best OmniBelle"),
                                  (ft, "#0ea5e9", "Best small FT")):
            x, y = data[run.key][1]
            ax.plot(x, y, color=color, lw=2.2,
                    label=f"{label} ({run.misid*100:.2f}%)")
        setup_roc(ax)
    axes[1].set(xlim=(.65, 1), ylim=(.5, .9), title="Working-point region")
    axes[0].set_title("All reference ROC curves")
    axes[0].legend(fontsize=7, loc="lower left")
    axes[1].legend(fontsize=7, loc="lower left")
    fig.suptitle(title or "Same 154,715-event test sample | ParT points supplied by collaborator", fontsize=15)
    save(pdf, fig)


def selection_page(pdf, runs, data, curves, summaries):
    lookup = {r.key: r for r in runs}
    compare = csv_rows(ROOT / "lr_sweep_plots/small_finetune_best_ablation/scratch_vs_finetune.csv")
    by_k = [r for r in compare if r["K"]]
    if [int(r["K"]) for r in by_k] != [1, 3, 5, 8, 12, 16, 24]:
        raise ValueError("Unexpected small K comparison rows")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8), constrained_layout=True)
    ks = [int(r["K"]) for r in by_k]
    for column, label, color in (("scratch_kaon_misid", "Small scratch", "#2563eb"),
                                 ("finetune_kaon_misid", "Small fine-tune", "#dc2626")):
        axes[0].plot(ks, [float(r[column]) * 100 for r in by_k], color=color,
                     lw=2, marker="o", label=label)
    axes[0].axhline(float(summaries["ParT_1.24M_40ep"]["k_misid_at_pi_eff_0.90_percent"]),
                    color="#111827", ls="--", label="ParT 40 ep")
    axes[0].set(xticks=ks, xlabel="K nearest neighbors", ylabel="K mis-ID at 90% pion efficiency (%)",
                title="Small-model K scan")
    axes[0].grid(alpha=.2)
    axes[0].legend(fontsize=9)
    controls = csv_rows(ROOT / "lr_sweep_plots/small_best_k_local_off/best_k_local_off.csv")
    for i, r in enumerate(controls):
        x = [i * 2, i * 2 + .7]
        y = [float(r["baseline_kaon_misid"]) * 100,
             float(r["local_off_kaon_misid"]) * 100]
        axes[1].bar(x, y, color=["#2563eb", "#f97316"], width=.6)
        for xpos, val in zip(x, y):
            axes[1].text(xpos, val + .15, f"{val:.2f}%", ha="center", fontsize=9)
    axes[1].set(xticks=[0, .7, 2, 2.7],
                xticklabels=["Scratch K=1\nlocal on", "Scratch K=1\nlocal off",
                             "Fine-tune K=16\nlocal on", "Fine-tune K=16\nlocal off"],
                ylabel="K mis-ID at 90% pion efficiency (%)",
                title="Best-K local interaction controls", ylim=(0, 29))
    axes[1].grid(axis="y", alpha=.2)
    fig.suptitle("Interaction results | local off removes extra pair features; KNN remains active", fontsize=14)
    save(pdf, fig)


def lr_page(pdf, runs):
    group = [r for r in runs if r.stage == "ft_lr"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.8), constrained_layout=True)
    configs = ROOT / "lr_sweep_configs/small_finetune_lr_sweep"
    import yaml
    by_factor = {}
    for run in group:
        c = yaml.safe_load((configs / f"{run.tag}.yaml").read_text())
        by_factor.setdefault(float(c["lr_factor"]), []).append((float(c["lr"]), run))
    for factor, points in sorted(by_factor.items()):
        points.sort(key=lambda item: item[0])
        axes[0].plot([x for x, _ in points], [100 * r.misid for _, r in points],
                     marker="o", lw=2, label=f"factor {factor:g}")
        axes[1].plot([x for x, _ in points], [100 * r.accuracy for _, r in points],
                     marker="o", lw=2, label=f"factor {factor:g}")
    axes[0].set(ylabel="K mis-ID at 90% pion efficiency (%)", ylim=(18, 95))
    axes[1].set(ylabel="Accuracy at argmax (%)", ylim=(45, 90))
    for ax in axes:
        ax.set(xscale="log", xlabel="Base learning rate", xticks=[1e-5, 2e-5, 5e-5, 1e-4])
        ax.set_xticklabels(["1e-5", "2e-5", "5e-5", "1e-4"])
        ax.grid(alpha=.2)
        ax.legend(fontsize=9)
    fig.suptitle("Small fine-tune LR/factor scan | K=5, 100 epochs", fontsize=15)
    save(pdf, fig)


def summary_tables(pdf, runs):
    for stage, title, _, _ in STAGES:
        group = [r for r in runs if r.stage == stage]
        for first in range(0, len(group), 16):
            subset = group[first:first + 16]
            fig = plt.figure(figsize=(11.7, 8.3))
            fig.text(.06, .93, title, fontsize=17, weight="bold")
            fig.text(.06, .89, f"{first+1}-{first+len(subset)} of {len(group)} model evaluations",
                     fontsize=10, color="#475569")
            ax = fig.add_axes((.06, .10, .88, .75))
            ax.axis("off")
            rows = [(textwrap.shorten(r.short, width=56, placeholder="..."),
                     f"{r.accuracy*100:.2f}", f"{r.misid*100:.2f}", f"{r.auc:.4f}")
                    for r in subset]
            table = ax.table(cellText=rows,
                             colLabels=("Configuration", "Accuracy %", "K mis-ID %", "AUC"),
                             colWidths=(.64, .12, .13, .11), cellLoc="left", loc="upper center")
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            table.scale(1, 1.85)
            for cell in table.get_celld().values():
                cell.set_edgecolor("#cbd5e1")
            for j in range(4):
                table[(0, j)].set_facecolor("#e2e8f0")
                table[(0, j)].set_text_props(weight="bold")
            fig.text(.06, .055, "Accuracy uses argmax at 0.5; K mis-ID uses the 90% pion efficiency ROC point.",
                     fontsize=9, color="#475569")
            save(pdf, fig)
    group = [r for r in runs if r.stage == "best_k_local_off"]
    fig = plt.figure(figsize=(11.7, 8.3))
    fig.text(.06, .91, "Best-K local interaction off", fontsize=18, weight="bold")
    fig.text(.06, .84, "These are additional controls selected after the K scan.", fontsize=11)
    ax = fig.add_axes((.06, .56, .88, .23))
    ax.axis("off")
    rows = [(r.short, f"{r.accuracy*100:.2f}", f"{r.misid*100:.2f}", f"{r.auc:.4f}")
            for r in group]
    table = ax.table(cellText=rows, colLabels=("Configuration", "Accuracy %", "K mis-ID %", "AUC"),
                     colWidths=(.64, .12, .13, .11), cellLoc="left", loc="upper center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    save(pdf, fig)


def hist(ax, prob, labels, column):
    bins = np.linspace(0, 1, 51)
    for truth, text, color in ((0, "True pion", "#2563eb"),
                               (1, "True kaon", "#f97316")):
        values = prob[labels == truth, column]
        count, _ = np.histogram(values, bins)
        fraction = count / len(values)
        ax.stairs(np.maximum(fraction, 1e-7), bins, color=color, lw=1.7, label=text)
    ax.set(xlim=(0, 1), ylim=(1e-5, 1), yscale="log",
           xlabel=f"Predicted P({'pion' if column == 0 else 'kaon'})",
           ylabel="Fraction per 0.02 bin (log)")
    ax.grid(alpha=.17)
    ax.legend(fontsize=8)


def model_page(pdf, run, data, labels, curves, summaries, number, total):
    prob, curve = data[run.key]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.5))
    fig.subplots_adjust(left=.055, right=.98, top=.69, bottom=.13, wspace=.32)
    draw_reference(axes[0], curves, summaries)
    axes[0].plot(curve[0], curve[1], color="#dc2626", lw=2.25,
                 label=f"This model ({run.misid*100:.2f}%)")
    axes[0].scatter([.9], [1 - run.misid], color="#dc2626", s=35, zorder=5)
    setup_roc(axes[0])
    axes[0].set_title("ROC against TOP and ParT")
    axes[0].legend(fontsize=7, loc="lower left")
    hist(axes[1], prob, labels, 0)
    hist(axes[2], prob, labels, 1)
    axes[1].set_title("Pion probability distribution")
    axes[2].set_title("Kaon probability distribution")
    fig.text(.055, .93, f"{run.stage_title}   |   Model {number}/{total}",
             fontsize=12, color="#475569")
    fig.text(.055, .875, textwrap.fill(run.short, width=105), fontsize=13,
             weight="bold", color="#111827")
    fig.text(.055, .80, f"Accuracy {run.accuracy*100:.2f}%    K mis-ID at 90% pion efficiency "
             f"{run.misid*100:.2f}%    AUC {run.auc:.4f}", fontsize=12,
             color="#334155")
    save(pdf, fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels, top_score = load_test()
    top_metric, top_curve = measure(labels, top_score)
    top_accuracy = float(np.mean(np.where(top_score >= 0, 0, 1) == labels))
    runs = load_runs()
    curves, summaries = load_reference(len(labels), top_metric, top_curve)
    data = read_predictions(runs, labels)
    write_metrics(runs)
    metadata = {
        "Title": "Belle II TOP exact-cut experiment summary",
        "Author": "OmniBelle",
        "Subject": "ROC, accuracy, K mis-ID and class probabilities versus TOP and ParT",
    }
    with PdfPages(TEMP_PDF, metadata=metadata) as pdf:
        cover(pdf, runs, summaries, len(labels), top_accuracy)
        reference_metrics_page(pdf, summaries, top_accuracy)
        reference_page(pdf, runs, data, curves, summaries)
        selection_page(pdf, runs, data, curves, summaries)
        lr_page(pdf, runs)
        summary_tables(pdf, runs)
        for i, run in enumerate(runs, 1):
            model_page(pdf, run, data, labels, curves, summaries, i, len(runs))
            if i % 10 == 0 or i == len(runs):
                print(f"Rendered {i}/{len(runs)} model pages", flush=True)
    TEMP_PDF.replace(PDF)
    (OUT / "sources.json").write_text(json.dumps({
        "test_file": str(DATA_ROOT / "omnibelle_preprocessed/test/test.h5"),
        "test_events": len(labels),
        "model_count": len(runs),
        "part_roc_points": str(REFERENCE_POINTS),
        "part_roc_summary": str(REFERENCE_SUMMARY),
        "top_likelihood_misid": top_metric[MAIN_METRIC],
        "top_likelihood_accuracy_at_log_likelihood_zero": top_accuracy,
        "parT_event_order_verified": False,
        "notes": [
            "TOP likelihood ROC is recomputed from test.h5 llk columns.",
            "TOP likelihood was not a model training feature.",
            "ParT ROC CSV declares the same event count, but per-event scores were unavailable for row alignment or accuracy.",
            "Each model evaluation is identified by stage plus config; identically named 60/100 epoch checkpoints are distinct.",
        ],
    }, indent=2) + "\n")
    print(f"PDF: {PDF}")
    print(f"Metrics: {OUT / 'all_model_metrics.csv'}")


if __name__ == "__main__":
    main()
