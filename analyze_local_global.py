#!/usr/bin/env python3
"""Local vs global pair information: ablation table, event overlap, and where each helps.

Uses the optimizer_grid100 test predictions (Lion, cosine). Families (each trained once):
  scratch k=3 (best scratch on validation), scratch k=5, fine-tune k=5, fine-tune k=16.
Within a family the only change is the switch named.  "space only" (belle_xy_distance) keeps
time as a per-hit input but removes it from every pair feature and picks neighbours in the
pixel plane.  "no pairs" switches off both the global bias and the local pair features of the
space-only model, so the local branch carries no information.

Noise reference: two scratch k=5 models that differ only by 0 vs 5 warm-up epochs.

Run:  module load python
      PYTHONPATH=.local_deps/belle2_top_part_5_70_exact/python_deps python -u analyze_local_global.py
Writes reports/belle2_local_global/.
"""
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import analyze_vs_top as V
from belle2_lr_sweep_analysis import DATA_ROOT, load_probabilities

OUT = Path(__file__).resolve().parent / "reports/belle2_local_global"
GRID = DATA_ROOT / "optimizer_grid100_20261212a"
PRED = GRID / "test_evaluation/predictions"
S = "scratch_lion_cosine_lr2e-04_f1_w5"
F = "finetune_lion_cosine_lr2e-05_f2_w0"
FAMILIES = {
    "scratch k=3": {"full": S + "_k3", "global off": S + "_k3_global0_local1", "local off": S + "_k3_global1_local0",
                    "space only": S + "_k3_xy_distance", "space only, global off": S + "_k3_xy_distance_global0_local1",
                    "space only, local off": S + "_k3_xy_distance_global1_local0", "no pairs": S + "_k3_xy_distance_global0_local0"},
    "scratch k=5": {"full": S, "global off": S + "_global0_local1", "local off": S + "_global1_local0", "space only": S + "_xy_distance"},
    "fine-tune k=5": {"full": F, "global off": F + "_global0_local1", "local off": F + "_global1_local0", "space only": F + "_xy_distance"},
    "fine-tune k=16": {"full": F + "_k16", "global off": F + "_k16_global0_local1", "local off": F + "_k16_global1_local0",
                       "space only": F + "_k16_xy_distance"},
}
NOISE = [("retrain: 0 vs 5 warm-up epochs (scratch k=5, lr 2e-4)", S.replace("_w5", "_w0"), S),
         ("retrain: 0 vs 5 warm-up epochs (scratch k=5, lr 1e-4)", "scratch_lion_cosine_lr1e-04_f1_w0", "scratch_lion_cosine_lr1e-04_f1_w5")]
COMPONENTS = [("global pair bias", "global off"), ("local pair features", "local off"),
              ("time in pair features", "space only"), ("all pair information", "no pairs")]
BOOT = 300
FEATURES = [("abs_dll_top", "TOP |Δ log L|", "quartile"), ("n_hits", "hits per track", "quartile"),
            ("t_span_ns", "hit time span (ns)", "quartile"), ("col_rms_px", "column spread (px)", "quartile"),
            ("frac_first10ns", "fraction of hits in first 10 ns", "quartile"),
            ("n_isolated_hits", "isolated hits", "isolated"), ("ended_before_TOP", "ended before TOP", "binary"),
            ("top_best_hyp_is_pi_or_K", "TOP best fit is π or K", "binary")]


def features(d, is_pi):
    cache = OUT / "event_features.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    f, _, _ = V.hit_features(d)
    rt = V.read_root(d)
    llk = d["llk"]
    f.update({"abs_dll_top": np.abs(llk[:, 2] - llk[:, 3]),
              "top_best_hyp_is_pi_or_K": np.isin(np.argmax(llk, 1), [2, 3]).astype(float),
              "ended_before_TOP": ((rt["rhoDec"] > 0) & (rt["rhoDec"] < V.R_TOP_CM)).astype(float),
              "numPhot": rt["numPhot"], "numBkg": rt["numBkg"]})
    np.savez_compressed(cache, **f)
    return f


def bins_of(values, kind):
    if kind == "binary":
        return values.astype(int), ["no", "yes"]
    if kind == "isolated":
        b = np.clip(values.astype(int), 0, 2)
        return b, ["0", "1", "≥2"]
    q = np.quantile(values, [0.25, 0.5, 0.75])
    b = np.digitize(values, q)
    fmt = (lambda v: f"{v:.0f}") if np.nanmax(values) > 20 else (lambda v: f"{v:.2g}")
    return b, [f"< {fmt(q[0])}", f"{fmt(q[0])}–{fmt(q[1])}", f"{fmt(q[1])}–{fmt(q[2])}", f"> {fmt(q[2])}"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(V.SEED)
    d = V.read_test()
    y = d["pid"]; is_pi, is_k = y == 0, y == 1
    fid = d["source_file"]
    kidx = np.where(is_k)[0]
    kfid = fid[is_k]
    files = np.unique(kfid)
    by_file = {f: np.where(kfid == f)[0] for f in files}
    boot_sets = [np.concatenate([by_file[f] for f in rng.choice(files, len(files))]) for _ in range(BOOT)]

    tags = {t for fam in FAMILIES.values() for t in fam.values()} | {t for _, a, b in NOISE for t in (a, b)}
    passk = {}                                    # kaon passes the 90% pion cut (= mis-ID'd)
    misid = {}
    for t in sorted(tags):
        s = V.logit(load_probabilities(t, y, root=PRED)[:, 0])
        thr = V.thr_at(s, is_pi)
        passk[t] = s[is_k] >= thr
        misid[t] = 100 * passk[t].mean()
        print(f"{misid[t]:6.2f}  {t}", flush=True)

    # ---------------- ablation table
    rows = []
    for fam, m in FAMILIES.items():
        for variant, t in m.items():
            rows.append({"family": fam, "variant": variant, "tag": t, "kaon_misid_percent": misid[t]})
    for name, a, b in NOISE:
        rows.append({"family": "noise reference", "variant": name, "tag": f"{a} | {b}", "kaon_misid_percent": abs(misid[a] - misid[b])})
    V.write_csv(OUT / "ablation_table.csv", rows)

    # ---------------- paired comparisons
    comps = []
    for fam, m in FAMILIES.items():
        for comp, off in COMPONENTS:
            if off in m:
                comps.append((fam, comp, m[off], m["full"]))
    for name, a, b in NOISE:
        comps.append(("noise reference", name, a, b))
    crow = []
    for fam, comp, off, on in comps:
        gain = misid[off] - misid[on]
        bs = [100 * (passk[off][ii].mean() - passk[on][ii].mean()) for ii in boot_sets]
        fixed = passk[off] & ~passk[on]; broken = ~passk[off] & passk[on]
        crow.append({"family": fam, "component": comp, "off": off, "on": on, "misid_off": misid[off], "misid_on": misid[on],
                     "gain_pp": gain, "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5),
                     "kaons_fixed": int(fixed.sum()), "kaons_broken": int(broken.sum()),
                     "kaons_changed_percent": 100 * (fixed | broken).mean()})
    V.write_csv(OUT / "component_gains.csv", crow)

    # ---------------- analysis 1: do the components fix the same kaons?
    ov = []
    for fam, m in FAMILIES.items():
        sets = {c: passk[m[o]] & ~passk[m["full"]] for c, o in COMPONENTS if o in m}
        if fam == "scratch k=5":
            sets["retraining (reference)"] = passk[NOISE[0][1]] & ~passk[NOISE[0][2]]
        for a in sets:
            for b in sets:
                inter = (sets[a] & sets[b]).sum()
                ov.append({"family": fam, "fixed_by": a, "also_fixed_by": b, "n_fixed_by": int(sets[a].sum()),
                           "fraction_also": inter / max(sets[a].sum(), 1),
                           "jaccard": inter / max((sets[a] | sets[b]).sum(), 1)})
    V.write_csv(OUT / "fix_overlap.csv", ov)

    # ---------------- analysis 2: where does each component help?
    feat = features(d, is_pi)
    srow = []
    for key, label, kind in FEATURES:
        b, names = bins_of(feat[key][is_k], kind)
        for fam, comp, off, on in comps:
            diff = passk[off].astype(float) - passk[on].astype(float)
            for bi, bn in enumerate(names):
                sel = b == bi
                if sel.sum() < 200:
                    continue
                bs = [diff[ii][sel[ii]].mean() * 100 for ii in boot_sets[:200]]
                srow.append({"feature": key, "feature_label": label, "bin": bn, "bin_index": bi, "n_kaons": int(sel.sum()),
                             "family": fam, "component": comp, "gain_pp": 100 * diff[sel].mean(),
                             "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5),
                             "misid_on_percent": 100 * passk[on][sel].mean()})
    V.write_csv(OUT / "gain_by_feature.csv", srow)
    json.dump({"grid": str(GRID), "families": FAMILIES, "noise": NOISE, "bootstrap": BOOT,
               "note": "Single training seed per model. Thresholds at 90% pion efficiency per model on the full test set; "
                       "bin gains use those global thresholds. Bootstrap over test files (kaons)."},
              open(OUT / "method.json", "w"), indent=1)
    plots(rows, crow, ov, srow)


def plots(rows, crow, ov, srow):
    # fig 1: ablation table as grouped bars
    fams = list(FAMILIES)
    variants = ["full", "local off", "global off", "space only", "no pairs"]
    cols = {"full": "#135C45", "local off": "#D2643F", "global off": "#3B78C3", "space only": "#C9A227", "no pairs": "#8A9690"}
    fig, ax = plt.subplots(figsize=(10, 4.6))
    w = 0.16
    for i, fam in enumerate(fams):
        for j, v in enumerate(variants):
            r = [x for x in rows if x["family"] == fam and x["variant"] == v]
            if r:
                ax.bar(i + (j - 2) * w, r[0]["kaon_misid_percent"], w * 0.92, color=cols[v], label=v if i == 0 or (v == "no pairs") else None)
                ax.text(i + (j - 2) * w, r[0]["kaon_misid_percent"] + 0.1, f'{r[0]["kaon_misid_percent"]:.1f}', ha="center", fontsize=7.5)
    h, l = ax.get_legend_handles_labels(); seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    ax.legend(seen.values(), seen.keys(), ncol=5, fontsize=9, frameon=False, loc="upper center")
    ax.set_xticks(range(len(fams)), fams); ax.set_ylim(20, 29.5); ax.set_ylabel("kaon mis-ID at 90% pion eff. (%)")
    ax.set_title("Pair-information ablations (one training seed each)")
    fig.savefig(OUT / "f1_ablation.png", dpi=160, bbox_inches="tight"); plt.close(fig)

    # fig 3: gain by feature
    comps = ["global pair bias", "local pair features", "time in pair features"]
    fams3 = ["scratch k=3", "fine-tune k=16"]
    feats = [f for f in FEATURES]
    fig, axes = plt.subplots(len(fams3), len(feats), figsize=(22, 7), sharey="row")
    cc = {"global pair bias": "#3B78C3", "local pair features": "#D2643F", "time in pair features": "#C9A227"}
    for r_, fam in enumerate(fams3):
        for c_, (key, label, _) in enumerate(feats):
            ax = axes[r_, c_]
            noise = [s for s in srow if s["feature"] == key and s["family"] == "noise reference" and s["component"] == NOISE[0][0]]
            if noise:
                xs = [s["bin_index"] for s in noise]
                ax.fill_between(xs, [s["ci_low"] for s in noise], [s["ci_high"] for s in noise], color="#ccc", alpha=.5)
            for k_, comp in enumerate(comps):
                pts = [s for s in srow if s["feature"] == key and s["family"] == fam and s["component"] == comp]
                if not pts:
                    continue
                xs = np.array([s["bin_index"] for s in pts]) + (k_ - 1) * 0.12
                ax.errorbar(xs, [s["gain_pp"] for s in pts], yerr=[[s["gain_pp"] - s["ci_low"] for s in pts], [s["ci_high"] - s["gain_pp"] for s in pts]],
                            fmt="o-", color=cc[comp], ms=4, lw=1.5, capsize=2, label=comp)
                ax.set_xticks(range(len(pts)), [s["bin"] for s in pts], fontsize=7, rotation=20)
            ax.axhline(0, color="#999", lw=.8)
            if r_ == 0:
                ax.set_title(label, fontsize=9)
            if c_ == 0:
                ax.set_ylabel(f"{fam}\nfewer kaons mis-ID'd (pp)")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Gain of each pair component by event class (grey: retraining noise band)")
    fig.savefig(OUT / "f3_gain_by_feature.png", dpi=140, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
