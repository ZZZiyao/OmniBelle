#!/usr/bin/env python3
"""Event-aligned Belle II TOP diagnostics for K and interaction ablations."""

import csv
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from belle2_lr_sweep_analysis import DATA_ROOT, load_probabilities
from build_belle2_experiment_report import ROOT, load_runs

OUT = ROOT / "reports/belle2_exact_interpretability"
PDF = OUT / "k_interaction_interpretability.pdf"
TEST = DATA_ROOT / "omnibelle_preprocessed/test/test.h5"
SAMPLE_PER_SPECIES = 10000
BOOTSTRAPS = 1000
SEED = 42
RANKS = (1, 3, 5, 8, 12, 16, 24)


def pick(runs, stage, suffix):
    found = [r for r in runs if r.stage == stage and r.tag.endswith(suffix)]
    if len(found) != 1:
        raise ValueError(f"Expected one run for {stage}/{suffix}; found {len(found)}")
    return found[0]


def comparisons(runs):
    get = lambda stage, suffix: pick(runs, stage, suffix)
    s1 = get("scratch_interaction", "small_scratch_k1")
    s5 = get("size_followup", "small_scratch_lr1e-4_epoch100")
    s16 = get("scratch_interaction", "small_scratch_k16")
    f1 = get("ft_best", "small_finetune_best_k1")
    f5 = get("ft_lr", "small_finetune_k5_lr2e-5_factor2")
    f16 = get("ft_best", "small_finetune_best_k16")
    return [
        ("scratch_k1_to_k5", "K: scratch 1 -> 5", s1, s5),
        ("scratch_k5_to_k16", "K: scratch 5 -> 16", s5, s16),
        ("scratch_k1_to_k16", "K: scratch 1 -> 16", s1, s16),
        ("finetune_k1_to_k5", "K: fine-tune 1 -> 5", f1, f5),
        ("finetune_k5_to_k16", "K: fine-tune 5 -> 16", f5, f16),
        ("finetune_k1_to_k16", "K: fine-tune 1 -> 16", f1, f16),
        ("scratch_global_on", "Global: scratch K=5 off -> on",
         get("scratch_interaction", "small_scratch_int_off_k5"), s5),
        ("finetune_global_on", "Global: fine-tune K=5 off -> on",
         get("ft_best", "small_finetune_best_int_off_k5"), f5),
        ("scratch_local_k5_on", "Local: scratch K=5 off -> on",
         get("scratch_interaction", "small_scratch_local_int_off_k5"), s5),
        ("finetune_local_k5_on", "Local: fine-tune K=5 off -> on",
         get("ft_best", "small_finetune_best_local_int_off_k5"), f5),
        ("scratch_local_k1_on", "Local: scratch K=1 off -> on",
         get("best_k_local_off", "small_scratch_best_local_int_off_k1"), s1),
        ("finetune_local_k16_on", "Local: fine-tune K=16 off -> on",
         get("best_k_local_off", "small_finetune_best_local_int_off_k16"), f16),
    ]


def threshold_at_90(scores, labels):
    pion = np.sort(scores[labels == 0])
    position = len(pion) - int(np.ceil(.9 * len(pion)))
    return float(pion[position])


def read_test():
    with h5py.File(TEST) as source:
        names = json.loads(source.attrs["point_features"])
        transforms = json.loads(source.attrs["transforms"])
        wanted = ("dgtPixelRow", "dgtPixelCol", "dgtTime")
        if names[:3] != list(wanted) or "time / 60" not in transforms["dgtTime"]:
            raise ValueError(f"Unexpected training hit layout: {names}, {transforms}")
        fields = {name: source[name][:] for name in
                  ("mask", "pid", "llk", "source_file")}
        fields["data"] = source["data"][:, :, :3]
    labels = fields["pid"].reshape(-1).astype(np.int8)
    mask = fields["mask"].astype(bool)
    if fields["data"].shape != (154715, 41, 3) or mask.shape != (len(labels), 41):
        raise ValueError(f"Unexpected exact-cut test shape: data={fields['data'].shape}, mask={mask.shape}")
    n = mask.sum(1)
    if n.min() < 17 or n.max() > 41:
        raise ValueError("Hit-count selection differs from 17-41")
    raw = fields["data"].astype(np.float32) * np.array([8, 16, 60], dtype=np.float32)
    time = raw[:, :, 2]
    time_span = np.where(mask, time, -np.inf).max(1) - np.where(mask, time, np.inf).min(1)
    row, col = raw[:, :, 0], raw[:, :, 1]
    mean_row = np.sum(row * mask, axis=1) / n
    mean_col = np.sum(col * mask, axis=1) / n
    spatial_spread = np.sqrt(
        np.sum(((row - mean_row[:, None]) ** 2 + (col - mean_col[:, None]) ** 2) * mask, axis=1) / n
    )
    top_margin = np.abs(fields["llk"][:, 2] - fields["llk"][:, 3])
    features = {"hit_count": n, "time_span_ns": time_span,
                "spatial_rms_pixel": spatial_spread, "top_abs_delta_logl": top_margin}
    return labels, mask, raw, fields["source_file"].reshape(-1), features


def load_scores(runs, labels):
    scores, thresholds = {}, {}
    for run in runs:
        if run.key in scores:
            continue
        score = load_probabilities(run.tag, labels, run.pred_root)[:, 0]
        threshold = threshold_at_90(score, labels)
        if abs(np.mean(score[labels == 0] >= threshold) - .9) > .001:
            raise ValueError(f"Cannot establish 90% pion working point: {run.key}")
        scores[run.key] = score
        thresholds[run.key] = threshold
    return scores, thresholds


def pair_metrics(items, scores, thresholds, labels):
    pion, kaon = labels == 0, labels == 1
    results, rows = {}, []
    for key, title, base, candidate in items:
        a, b = scores[base.key], scores[candidate.key]
        ta, tb = thresholds[base.key], thresholds[candidate.key]
        a_pass, b_pass = a >= ta, b >= tb
        a_wrong = np.where(pion, ~a_pass, a_pass)
        b_wrong = np.where(pion, ~b_pass, b_pass)
        corrected = a_wrong & ~b_wrong
        introduced = ~a_wrong & b_wrong
        gain = float(np.mean(a_wrong[kaon]) - np.mean(b_wrong[kaon]))
        results[key] = {"base": base, "candidate": candidate, "a_wrong": a_wrong,
                        "b_wrong": b_wrong, "corrected": corrected,
                        "introduced": introduced, "score_change_true":
                        np.where(pion, b - a, a - b)}
        rows.append({"comparison": key, "description": title,
                     "base_config": base.tag, "candidate_config": candidate.tag,
                     "base_threshold_pion_score": ta, "candidate_threshold_pion_score": tb,
                     "base_k_misid_percent": 100 * np.mean(a_wrong[kaon]),
                     "candidate_k_misid_percent": 100 * np.mean(b_wrong[kaon]),
                     "k_misid_gain_pp": 100 * gain,
                     "kaons_corrected": int(np.sum(corrected & kaon)),
                     "kaons_newly_wrong": int(np.sum(introduced & kaon)),
                     "pions_corrected": int(np.sum(corrected & pion)),
                     "pions_newly_wrong": int(np.sum(introduced & pion))})
    return results, rows


def feature_bins(features):
    result = {}
    for key, values in features.items():
        if key == "hit_count":
            edges = np.array([16.5, 22.5, 28.5, 34.5, 41.5])
            names = ["17-22", "23-28", "29-34", "35-41"]
        else:
            edges = np.quantile(values, [0, .25, .5, .75, 1]).astype(float)
            if len(np.unique(edges)) != len(edges):
                raise ValueError(f"Feature quantile boundaries are repeated: {key}")
            names = [f"< {edges[1]:.1f}", f"{edges[1]:.1f}-{edges[2]:.1f}",
                     f"{edges[2]:.1f}-{edges[3]:.1f}", f"> {edges[3]:.1f}"]
            edges[0] = -np.inf
            edges[-1] = np.inf
        result[key] = (np.searchsorted(edges[1:-1], values, side="right"), names, edges)
    return result


def bootstrap_gain(difference, mask, file_id, rng):
    files = np.unique(file_id[mask])
    if len(files) < 2:
        return np.nan, np.nan
    sums = np.array([difference[mask & (file_id == f)].sum() for f in files])
    counts = np.array([np.sum(mask & (file_id == f)) for f in files])
    draws = rng.integers(0, len(files), size=(BOOTSTRAPS, len(files)))
    denominator = counts[draws].sum(axis=1)
    sampled = sums[draws].sum(axis=1) / np.maximum(denominator, 1)
    return tuple(100 * np.quantile(sampled, [.025, .975]))


def subgroup_metrics(items, pair_data, bins, labels, file_id):
    kaon, pion = labels == 1, labels == 0
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for key, title, _, _ in items:
        detail = pair_data[key]
        a_wrong, b_wrong = detail["a_wrong"], detail["b_wrong"]
        difference = a_wrong.astype(np.int8) - b_wrong.astype(np.int8)
        for feature, (group, names, edges) in bins.items():
            for index, name in enumerate(names):
                mk, mp = (group == index) & kaon, (group == index) & pion
                low, high = bootstrap_gain(difference, mk, file_id, rng)
                rows.append({"comparison": key, "feature": feature, "bin": name,
                             "bin_index": index, "lower_edge": edges[index],
                             "upper_edge": edges[index + 1],
                             "n_kaon": int(mk.sum()), "n_pion": int(mp.sum()),
                             "kaon_misid_gain_pp": 100 * difference[mk].mean(),
                             "gain_ci_low_pp": low, "gain_ci_high_pp": high,
                             "base_kaon_misid_percent": 100 * a_wrong[mk].mean(),
                             "candidate_kaon_misid_percent": 100 * b_wrong[mk].mean(),
                             "base_pion_efficiency_percent": 100 * (1 - a_wrong[mp].mean()),
                             "candidate_pion_efficiency_percent": 100 * (1 - b_wrong[mp].mean())})
    return rows


def knn_geometry(labels, mask, raw):
    rng = np.random.default_rng(SEED)
    sample = np.concatenate([rng.choice(np.flatnonzero(labels == species),
                                        size=SAMPLE_PER_SPECIES, replace=False)
                             for species in (0, 1)])
    all_dt = [[] for _ in range(24)]
    all_dxy = [[] for _ in range(24)]
    example = None
    # The exact KNN metric is Euclidean distance in row/8, col/16, time/60.
    for start in range(0, len(sample), 256):
        chosen = sample[start:start + 256]
        x = raw[chosen].astype(np.float32)
        m = mask[chosen]
        scaled = x / np.array([8, 16, 60], dtype=np.float32)
        delta = scaled[:, :, None, :] - scaled[:, None, :, :]
        d2 = np.sum(delta * delta, axis=-1)
        d2[:, np.arange(41), np.arange(41)] = np.inf
        d2 = np.where(m[:, None, :], d2, np.inf)
        nearest = np.argsort(d2, axis=-1)[:, :, :24]
        neigh = np.take_along_axis(x[:, None, :, :], nearest[:, :, :, None], axis=2)
        center = x[:, :, None, :]
        dt = np.abs(center[..., 2] - neigh[..., 2])
        dxy = np.hypot(center[..., 0] - neigh[..., 0], center[..., 1] - neigh[..., 1])
        valid = m[:, :, None] & (np.arange(24)[None, None, :] < m.sum(1)[:, None, None] - 1)
        for rank in range(24):
            all_dt[rank].append(dt[:, :, rank][valid[:, :, rank]])
            all_dxy[rank].append(dxy[:, :, rank][valid[:, :, rank]])
        if example is None:
            counts = m.sum(1)
            eligible = np.flatnonzero((labels[chosen] == 1) & (counts >= 27) & (counts <= 32))
            if len(eligible):
                i = int(eligible[0])
                valid_rows = np.flatnonzero(m[i])
                center_hit = valid_rows[len(valid_rows) // 2]
                example = {"row_id": int(chosen[i]), "hits": x[i, valid_rows],
                           "center": int(center_hit),
                           "neighbors": nearest[i, center_hit, :16]}
    rows = []
    for rank in range(24):
        dt = np.concatenate(all_dt[rank])
        dxy = np.concatenate(all_dxy[rank])
        rows.append({"neighbor_rank": rank + 1, "n_pairs": len(dt),
                     "median_abs_dt_ns": np.median(dt),
                     "p10_abs_dt_ns": np.quantile(dt, .1),
                     "p90_abs_dt_ns": np.quantile(dt, .9),
                     "median_spatial_distance_pixels": np.median(dxy),
                     "p10_spatial_distance_pixels": np.quantile(dxy, .1),
                     "p90_spatial_distance_pixels": np.quantile(dxy, .9)})
    return rows, example


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(pdf, fig):
    pdf.savefig(fig)
    plt.close(fig)


def summary_page(pdf, rows, n_events):
    fig = plt.figure(figsize=(11.7, 8.3))
    fig.text(.055, .92, "What do K and interaction change?", fontsize=20, weight="bold")
    fig.text(.055, .865, f"Paired analysis of {n_events:,} exact-cut test events; 100-epoch small models.", fontsize=10)
    fig.text(.055, .825, "Positive gain means the candidate has fewer kaons misidentified as pions at the global 90% pion point.",
             fontsize=9.5)
    table_rows = [[r["description"], f'{r["k_misid_gain_pp"]:+.2f}',
                   str(r["kaons_corrected"]), str(r["kaons_newly_wrong"])] for r in rows]
    ax = fig.add_axes((.055, .31, .89, .48))
    ax.axis("off")
    table = ax.table(cellText=table_rows,
                     colLabels=("Comparison (base -> candidate)", "K gain pp", "K corrected", "K newly wrong"),
                     colWidths=(.59, .13, .14, .14), cellLoc="left", loc="upper center")
    table.auto_set_font_size(False)
    table.set_fontsize(8.7)
    table.scale(1, 1.8)
    for cell in table.get_celld().values():
        cell.set_edgecolor("#cbd5e1")
    for j in range(4):
        table[(0, j)].set_facecolor("#e2e8f0")
        table[(0, j)].set_text_props(weight="bold")
    fig.text(.055, .22, "All comparisons use the same event rows; each model gets one threshold from all test pions.", fontsize=9)
    fig.text(.055, .18, "Subgroup rates keep those thresholds fixed. Confidence intervals resample kaon source files in pairs.", fontsize=9)
    fig.text(.055, .14, "KNN uses scaled (row/8, col/16, time/60); global astro interaction uses all hit pairs, independent of K.", fontsize=9)
    fig.text(.055, .10, "Exploratory test-set analysis; training-seed variation and validation-set thresholding need follow-up.", fontsize=9)
    save(pdf, fig)


def event_shift_page(pdf, items, pair_data, labels):
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.7))
    fig.subplots_adjust(left=.07, right=.98, top=.89, bottom=.09, hspace=.33, wspace=.21)
    fig.suptitle("1. Same events: K=1 to 5, then K=5 to 16", fontsize=16)
    xbins = np.linspace(-.5, .5, 81)
    selected = ("scratch_k1_to_k5", "scratch_k5_to_k16",
                "finetune_k1_to_k5", "finetune_k5_to_k16")
    index = {item[0]: item for item in items}
    for ax, selected_key in zip(axes.flat, selected):
        key, title, _, _ = index[selected_key]
        detail = pair_data[key]
        delta = detail["score_change_true"]
        for species, label, color in ((0, "True pion", "#2563eb"),
                                       (1, "True kaon", "#f97316")):
            vals = delta[labels == species]
            count, _ = np.histogram(vals, xbins)
            ax.stairs(count / len(vals), xbins, color=color, lw=1.7,
                      label=f"{label} (median {np.median(vals):+.3f})")
        ax.axvline(0, color="0.45", ls="--", lw=1)
        ax.set(xlabel="Change in P(true class): candidate minus base",
               ylabel="Fraction per 0.0125 bin", title=title)
        ax.grid(alpha=.17)
        ax.legend(fontsize=8)
        kc = int(np.sum(detail["corrected"] & (labels == 1)))
        kn = int(np.sum(detail["introduced"] & (labels == 1)))
        tail = 100 * np.mean(np.abs(delta) > .5)
        ax.text(.98, .76, f"Kaons corrected: {kc:,}\nNew errors: {kn:,}\n|change| > 0.5: {tail:.2f}%",
                transform=ax.transAxes, ha="right", fontsize=9,
                bbox={"facecolor": "white", "alpha": .85, "edgecolor": "none"})
    save(pdf, fig)


def geometry_page(pdf, rows):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.9))
    fig.subplots_adjust(left=.065, right=.98, top=.77, bottom=.18, wspace=.30)
    fig.suptitle("2. What additional neighbors does larger K include?", fontsize=17, y=.96)
    fig.text(.5, .86, "20,000 events sampled equally from pion and kaon; distance uses row/8, col/16, time/60.",
             ha="center", fontsize=10)
    ranks = np.array([r["neighbor_rank"] for r in rows])
    for ax, field, lo, hi, title, ylabel in (
        (axes[0], "median_abs_dt_ns", "p10_abs_dt_ns", "p90_abs_dt_ns",
         "Time separation by neighbor rank", "|Delta time| (ns)"),
        (axes[1], "median_spatial_distance_pixels", "p10_spatial_distance_pixels",
         "p90_spatial_distance_pixels", "Pixel distance by neighbor rank", "Distance (row/col pixels)"),
    ):
        ax.plot(ranks, [r[field] for r in rows], color="#2563eb", lw=2, label="Median")
        ax.fill_between(ranks, [r[lo] for r in rows], [r[hi] for r in rows],
                        color="#93c5fd", alpha=.4, label="10th-90th percentile")
        for k in (1, 5, 16, 24):
            ax.axvline(k, color="0.7", lw=.8, ls=":")
        ax.set(xlabel="Neighbor rank", ylabel=ylabel, title=title, xlim=(1, 24))
        ax.grid(alpha=.17)
        ax.legend(fontsize=8)
    hit_counts = np.arange(17, 42)
    for k, color in ((1, "#2563eb"), (5, "#16a34a"),
                     (16, "#dc2626"), (24, "#7c3aed")):
        axes[2].plot(hit_counts, np.minimum(k, hit_counts - 1) / (hit_counts - 1),
                     label=f"K={k}", color=color, lw=1.8)
    axes[2].set(xlabel="Event hit count", ylabel="Fraction of other hits included",
                title="Local context coverage", ylim=(0, 1.05))
    axes[2].grid(alpha=.17)
    axes[2].legend(fontsize=8)
    save(pdf, fig)


def neighbor_example_page(pdf, example):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.1))
    fig.subplots_adjust(left=.065, right=.92, top=.78, bottom=.14, wspace=.20)
    fig.suptitle("2. Example event: K=1, 5 and 16 for the same hit", fontsize=16, y=.96)
    fig.text(.5, .86, f"Test row {example['row_id']}; same hit and event in all three panels; color = hit time (ns).",
             ha="center", fontsize=10)
    points = example["hits"]
    center = example["center"]
    for ax, k in zip(axes, (1, 5, 16)):
        for index in example["neighbors"][:k]:
            ax.plot([points[center, 1], points[index, 1]],
                    [points[center, 0], points[index, 0]],
                    color="#94a3b8", alpha=.55, lw=1, zorder=1)
        sc = ax.scatter(points[:, 1], points[:, 0], c=points[:, 2],
                        cmap="viridis", s=48, edgecolor="black", lw=.4, zorder=2,
                        vmin=5, vmax=70)
        ax.scatter([points[center, 1]], [points[center, 0]], marker="*", s=230,
                   color="#ef4444", edgecolor="black", lw=.6, zorder=3)
        ax.set(xlabel="Pixel column", ylabel="Pixel row", title=f"K={k}")
        ax.grid(alpha=.15)
    fig.colorbar(sc, ax=axes, fraction=.028, pad=.02, label="Hit time (ns)")
    save(pdf, fig)


def k_subgroup_page(pdf, title, key5, key16, subgroup_rows):
    features = ("hit_count", "time_span_ns", "spatial_rms_pixel", "top_abs_delta_logl")
    titles = ("Hit count", "Hit-time span (ns)", "Spatial RMS (pixels)",
              "|TOP logL_pi - logL_K|")
    colors = ("#2563eb", "#16a34a", "#f97316", "#7c3aed")
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.7))
    fig.subplots_adjust(left=.08, right=.98, top=.88, bottom=.10, hspace=.35, wspace=.22)
    fig.suptitle(title, fontsize=16)
    for ax, feature, axis_title in zip(axes.flat, features, titles):
        by_key = {}
        for key in (key5, key16):
            by_key[key] = sorted((r for r in subgroup_rows if r["comparison"] == key
                                  and r["feature"] == feature), key=lambda r: r["bin_index"])
        for index, color in enumerate(colors):
            r5, r16 = by_key[key5][index], by_key[key16][index]
            if r5["bin"] != r16["bin"]:
                raise ValueError(f"K subgroup bins differ for {feature}")
            x = np.array([1, 5, 16])
            y = np.array([0, r5["kaon_misid_gain_pp"], r16["kaon_misid_gain_pp"]])
            ax.plot(x, y, color=color, marker="o", lw=1.7, label=r5["bin"])
            for xpos, row in ((5, r5), (16, r16)):
                lower = row["kaon_misid_gain_pp"] - row["gain_ci_low_pp"]
                upper = row["gain_ci_high_pp"] - row["kaon_misid_gain_pp"]
                ax.errorbar([xpos], [row["kaon_misid_gain_pp"]],
                            yerr=[[max(0, lower)], [max(0, upper)]],
                            color=color, capsize=2, lw=1)
        ax.axhline(0, color="0.5", lw=1)
        ax.set(xticks=(1, 5, 16), xlabel="K nearest neighbors",
               ylabel="K mis-ID gain vs K=1 (pp)", title=axis_title)
        ax.grid(alpha=.17)
        ax.legend(fontsize=7, title="Event group", title_fontsize=8)
    fig.text(.5, .035, "Positive = fewer kaons misidentified than K=1; 95% intervals resample source files. Global 90% pion thresholds stay fixed.",
             ha="center", fontsize=9)
    save(pdf, fig)


def subgroup_page(pdf, title, ids, names, subgroup_rows):
    features = ("hit_count", "time_span_ns", "spatial_rms_pixel", "top_abs_delta_logl")
    titles = ("Hit count", "Hit-time span (quartiles)",
              "Spatial RMS (quartiles)", "|TOP logL_pi - logL_K| (quartiles)")
    colors = ("#2563eb", "#dc2626")
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.7))
    fig.subplots_adjust(left=.08, right=.98, top=.88, bottom=.10, hspace=.35, wspace=.22)
    fig.suptitle(title, fontsize=16)
    for ax, feature, label in zip(axes.flat, features, titles):
        for key, name, color, offset in zip(ids, names, colors, (-.05, .05)):
            rows = sorted((r for r in subgroup_rows if r["comparison"] == key
                           and r["feature"] == feature), key=lambda r: r["bin_index"])
            x = np.arange(4) + offset
            y = np.array([r["kaon_misid_gain_pp"] for r in rows])
            lower = np.maximum(0, y - np.array([r["gain_ci_low_pp"] for r in rows]))
            upper = np.maximum(0, np.array([r["gain_ci_high_pp"] for r in rows]) - y)
            ax.errorbar(x, y, yerr=(lower, upper), color=color, marker="o", lw=1.6,
                        capsize=2.5, label=name)
        ax.axhline(0, color="0.5", lw=1)
        ax.set(xticks=np.arange(4), xticklabels=[r["bin"] for r in rows],
               title=label, ylabel="K mis-ID gain (percentage points)")
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(alpha=.17)
        ax.legend(fontsize=8)
    fig.text(.5, .035, "Positive = candidate improves; global 90% pion threshold stays fixed in each subgroup. Bars: 95% source-file bootstrap interval.",
             ha="center", fontsize=9)
    save(pdf, fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels, mask, raw, file_id, features = read_test()
    runs = load_runs()
    items = comparisons(runs)
    unique_runs = {run.key: run for _, _, a, b in items for run in (a, b)}
    scores, thresholds = load_scores(unique_runs.values(), labels)
    pair_data, pair_rows = pair_metrics(items, scores, thresholds, labels)
    bins = feature_bins(features)
    subgroup_rows = subgroup_metrics(items, pair_data, bins, labels, file_id)
    knn_rows, example = knn_geometry(labels, mask, raw)
    write_csv(OUT / "paired_event_summary.csv", pair_rows)
    write_csv(OUT / "subgroup_metrics.csv", subgroup_rows)
    write_csv(OUT / "knn_rank_geometry.csv", knn_rows)
    (OUT / "method.json").write_text(json.dumps({
        "test_file": str(TEST), "test_events": len(labels),
        "prediction_models": [r.tag for r in unique_runs.values()],
        "knn_sample_per_species": SAMPLE_PER_SPECIES, "seed": SEED,
        "bootstrap_resamples": BOOTSTRAPS,
        "threshold_note": "Each model threshold is set from all test pions to approximate 90% pion efficiency, then held fixed for subgroups.",
        "knn_metric": "Euclidean in row/8, col/16, time_ns/60; excludes self and padded hits.",
        "interpretation": "Descriptive, single-seed, test-set analysis; not a causal estimate of training effects."
    }, indent=2) + "\n")
    temp = PDF.with_name(PDF.stem + ".tmp.pdf")
    with PdfPages(temp, metadata={"Title": "Belle II K and interaction interpretability"}) as pdf:
        summary_page(pdf, pair_rows, len(labels))
        event_shift_page(pdf, items, pair_data, labels)
        geometry_page(pdf, knn_rows)
        neighbor_example_page(pdf, example)
        k_subgroup_page(pdf, "3. Scratch: K=1, 5, 16 across event groups",
                        "scratch_k1_to_k5", "scratch_k1_to_k16", subgroup_rows)
        k_subgroup_page(pdf, "3. Fine-tune: K=1, 5, 16 across event groups",
                        "finetune_k1_to_k5", "finetune_k1_to_k16", subgroup_rows)
        subgroup_page(pdf, "3. Where does global interaction help?", [x[0] for x in items[6:8]],
                      ("Scratch K=5", "Fine-tune K=5"), subgroup_rows)
        subgroup_page(pdf, "3. Where do local pair features help?", [items[10][0], items[11][0]],
                      ("Scratch K=1", "Fine-tune K=16"), subgroup_rows)
    temp.replace(PDF)
    print(f"PDF: {PDF}")
    print(f"Paired comparison and subgroup tables: {OUT}")


if __name__ == "__main__":
    main()
