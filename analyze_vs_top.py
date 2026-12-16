#!/usr/bin/env python3
"""Event-level comparison of the best OmniLearned model with the TOP likelihood.

Reads existing test predictions, the exact-cut test HDF5 and the source ROOT
files (read only). Writes CSV tables, PNG figures and one PDF to
reports/belle2_vs_top/. Nothing is trained.

Run:  module load python
      PYTHONPATH=.local_deps/belle2_top_part_5_70_exact/python_deps python -u analyze_vs_top.py
"""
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

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports/belle2_vs_top"
TEST = DATA_ROOT / "omnibelle_preprocessed/test/test.h5"
BEST_TAG = "scratch_lion_cosine_lr1e-04_f1_w5_k1_e150"   # best on validation and test (2026-12-13)
BEST_DIR = DATA_ROOT / "optimizer_grid150_20261213a/test_evaluation/predictions"
PI_EFF = 0.90
BOOT = 1000
SEED = 42
R_TOP_CM = 119.0          # MC end vertex inside this radius = track ended before the TOP bar
HYP = ["e", "mu", "pi", "K", "p", "d"]
QUAD = ["both right", "OmniLearned only", "TOP only", "both wrong"]
QCOL = {"both right": "#9AA8A1", "OmniLearned only": "#135C45", "TOP only": "#D9962B", "both wrong": "#7C69C4"}


# ------------------------------------------------------------------ data
def read_test():
    with h5py.File(TEST, "r") as f:
        src = f.attrs["source_files"]
        src = json.loads(src) if isinstance(src, str) else [str(s) for s in src]
        d = {k: f[k][:] for k in ("pid", "llk", "data", "mask", "source_file", "source_row", "evt")}
    d["source_paths"] = src
    return d


def read_root(d):
    import uproot
    n = len(d["pid"])
    cols = {k: np.full(n, np.nan) for k in (
        "rhoDec", "zDec", "seen", "primary", "numPhot", "numBkg", "ph_pi", "ph_K",
        "eHit_x", "eHit_z", "eHit_time", "track_p", "track_cth", "track_phi", "track_pValue", "n_dgt_all")}
    for fi, path in enumerate(d["source_paths"]):
        sel = np.where(d["source_file"] == fi)[0]
        if not len(sel):
            continue
        t = uproot.open(path)["topML"]
        a = t.arrays(["evt", "rhoDec", "zDec", "seen", "primary", "numPhot", "numBkg", "phot", "extHit",
                      "track_p", "track_cth", "track_phi", "track_pValue", "dgtTime"], library="ak")
        rows = d["source_row"][sel]
        if not np.array_equal(np.asarray(a["evt"])[rows], d["evt"][sel]):
            raise ValueError(f"event numbers disagree for {path}")
        for k in ("rhoDec", "zDec", "seen", "primary", "numPhot", "numBkg", "track_p", "track_cth", "track_phi", "track_pValue"):
            cols[k][sel] = np.asarray(a[k])[rows]
        cols["ph_pi"][sel] = np.asarray(a["phot"]["ph_pi"])[rows]
        cols["ph_K"][sel] = np.asarray(a["phot"]["ph_K"])[rows]
        for k in ("eHit_x", "eHit_z", "eHit_time"):
            cols[k][sel] = np.asarray(a["extHit"][k])[rows]
        import awkward as ak
        cols["n_dgt_all"][sel] = np.asarray(ak.num(a["dgtTime"]))[rows]
        print(f"  ROOT {fi + 1}/{len(d['source_paths'])}: {Path(path).name} ({len(sel)} events)", flush=True)
    return cols


def hit_features(d):
    x, m = d["data"], d["mask"]
    row, col, t = x[..., 0] * 8, x[..., 1] * 16, x[..., 2] * 60
    ph = x[..., 3] * 268.5860636718053 + 396.3682793898425
    n = m.sum(1)
    big = np.where(m, t, np.inf); small = np.where(m, t, -np.inf)
    t_first, t_last = big.min(1), small.max(1)
    tm = np.where(m, t, np.nan)
    f = {
        "n_hits": n.astype(float),
        "t_first_ns": t_first,
        "t_span_ns": t_last - t_first,
        "t_median_ns": np.nanmedian(tm, 1),
        "frac_first10ns": (m & (t < t_first[:, None] + 10)).sum(1) / n,
        "col_rms_px": np.nanstd(np.where(m, col, np.nan), 1),
        "row_rms_px": np.nanstd(np.where(m, row, np.nan), 1),
        "ph_mean_adc": np.nanmean(np.where(m, ph, np.nan), 1),
    }
    # isolated hits: nearest neighbour (model metric) farther than the global 95th percentile
    p = np.stack([x[..., 0], x[..., 1], x[..., 2]], -1)
    nn = np.empty(m.shape, dtype=np.float32)
    for s in range(0, len(p), 20000):
        q = p[s:s + 20000]; mm = m[s:s + 20000]
        dd = np.sqrt(((q[:, :, None] - q[:, None]) ** 2).sum(-1))
        dd[:, np.arange(41), np.arange(41)] = np.inf
        dd = np.where(mm[:, None, :], dd, np.inf)
        nn[s:s + 20000] = dd.min(-1)
    cut = np.quantile(nn[m], 0.95)
    f["n_isolated_hits"] = (m & (nn > cut)).sum(1).astype(float)
    low = np.quantile(ph[m], 0.10)
    f["frac_low_ph"] = (m & (ph < low)).sum(1) / n
    return f, {"isolated_nn_cut_scaled": float(cut), "low_ph_cut_adc": float(low)}, (row, col, t)


def thr_at(score_pion_like, is_pion, eff=PI_EFF):
    return np.quantile(score_pion_like[is_pion], 1 - eff)


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


# ------------------------------------------------------------------ stats helpers
def file_boot(values_by_event, groups, file_id, stat, rng, n=BOOT):
    """Bootstrap over test files: stat(values, mask_of_selected) re-evaluated on resampled files."""
    files = np.unique(file_id)
    idx_by_file = {f: np.where(file_id == f)[0] for f in files}
    out = []
    for _ in range(n):
        pick = rng.choice(files, len(files), replace=True)
        ii = np.concatenate([idx_by_file[f] for f in pick])
        out.append(stat(ii))
    return np.percentile(out, [2.5, 97.5])


def fit_logreg(X, y, iters=50, l2=1e-4):
    X = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(w))
        w -= np.linalg.solve(H, g)
    return w


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)



def overlay_figure(s_ml, s_top, is_pi, is_k, t_ml, t_top, path):
    """TOP Delta log L (filled) with OmniLearned log P(pi)/P(K) overlaid (lines) on one axis."""
    edges = np.linspace(-16, 24, 81)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for sc, sp, col in ((s_top, is_pi, "#2E8B6A"), (s_top, is_k, "#C9851C")):
        ax.hist(sc[sp], edges, weights=np.full(sp.sum(), 1 / sp.sum()), histtype="stepfilled", color=col, alpha=.2)
    for sc, sp, col, lab in ((s_ml, is_pi, "#2E8B6A", "pions"), (s_ml, is_k, "#C9851C", "kaons")):
        ax.hist(sc[sp], edges, weights=np.full(sp.sum(), 1 / sp.sum()), histtype="step", color=col, lw=2.4, label=f"OmniLearned, {lab}")
    ax.fill_between([], [], color="#7A8780", alpha=.25, label="TOP likelihood (filled)")
    ax.axvline(t_top, color="#7A8780", ls="--", lw=1.6, label=f"TOP cut: K mis-ID {100 * np.mean(s_top[is_k] >= t_top):.1f}%")
    ax.axvline(t_ml, color="#0A3326", lw=1.6, label=f"OmniLearned cut: K mis-ID {100 * np.mean(s_ml[is_k] >= t_ml):.1f}%")
    ax.set_xlabel("log-ratio pion vs kaon:  TOP  log L_pi - log L_K   |   OmniLearned  log P(pi)/P(K)")
    ax.set_ylabel("fraction of tracks per 0.5 bin"); ax.set_xlim(-16, 24); ax.legend(fontsize=9, frameon=False)
    ax.set_title("Test set, cuts at 90% pion efficiency (TOP tracks outside −16…24, ~0.3%, not drawn)", fontsize=11)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    return fig

# ------------------------------------------------------------------ main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    print("reading test HDF5", flush=True)
    d = read_test()
    y = d["pid"]; is_pi, is_k = y == 0, y == 1
    pred = load_probabilities(BEST_TAG, y, root=BEST_DIR)
    s_ml = logit(pred[:, 0])                      # pion-like score
    llk = d["llk"]
    s_top = llk[:, 2] - llk[:, 3]                 # pion-like score
    t_ml, t_top = thr_at(s_ml, is_pi), thr_at(s_top, is_pi)
    ml_pion, top_pion = s_ml >= t_ml, s_top >= t_top
    ml_ok = np.where(is_pi, ml_pion, ~ml_pion)
    top_ok = np.where(is_pi, top_pion, ~top_pion)
    quad = np.select([ml_ok & top_ok, ml_ok & ~top_ok, ~ml_ok & top_ok], QUAD[:3], QUAD[3])
    fid = d["source_file"]
    print(f"K mis-ID: OmniLearned {np.mean(ml_pion[is_k]):.4f}, TOP {np.mean(top_pion[is_k]):.4f}", flush=True)

    print("hit features", flush=True)
    feat, cuts, (row, col, t) = hit_features(d)
    print("ROOT truth", flush=True)
    rt = read_root(d)
    true_yield = np.where(is_pi, rt["ph_pi"], rt["ph_K"])
    feat.update({
        "abs_dll_top": np.abs(s_top),
        "top_best_hyp_is_pi_or_K": np.isin(np.argmax(llk, 1), [2, 3]).astype(float),
        "top_llmax_per_photon": llk.max(1) / np.maximum(rt["numPhot"], 1),
        "numPhot_minus_expected": rt["numPhot"] - true_yield,
        "n_dgt_outside_5_70ns": rt["n_dgt_all"] - feat["n_hits"],
        "ended_before_TOP": ((rt["rhoDec"] > 0) & (rt["rhoDec"] < R_TOP_CM)).astype(float),
        "end_radius_cm": rt["rhoDec"],
        "extHit_x_cm": rt["eHit_x"],
        "extHit_z_cm": rt["eHit_z"],
        "track_p_dev_GeV": np.abs(rt["track_p"] - 3.0),
        "track_theta_dev_deg": np.abs(np.degrees(np.arccos(np.clip(rt["track_cth"], -1, 1))) - 60.0),
        "track_pValue": rt["track_pValue"],
    })

    # ---------------- 1. quadrants
    qrows = []
    for sp, sm in (("pion", is_pi), ("kaon", is_k)):
        for q in QUAD:
            frac = np.mean(quad[sm] == q)
            ci = file_boot(None, None, fid[sm], lambda ii, sm=sm, q=q: np.mean(quad[np.where(sm)[0][ii]] == q), rng)
            qrows.append({"species": sp, "quadrant": q, "events": int(np.sum(quad[sm] == q)),
                          "fraction_percent": 100 * frac, "ci_low": 100 * ci[0], "ci_high": 100 * ci[1]})
    write_csv(OUT / "quadrants.csv", qrows)

    # ---------------- 2. feature separation per quadrant (kaons and pions)
    srows = []
    for sp, sm in (("kaon", is_k), ("pion", is_pi)):
        ref = sm & (quad == "both right")
        for name, v in feat.items():
            r0 = v[ref]; r0 = r0[np.isfinite(r0)]
            for q in QUAD[1:]:
                sel = sm & (quad == q); vq = v[sel]; vq = vq[np.isfinite(vq)]
                if len(vq) < 20:
                    continue
                sd = np.sqrt((r0.var() + vq.var()) / 2) or 1
                grid = np.unique(np.quantile(np.concatenate([r0, vq]), np.linspace(0, 1, 201)))
                ks = np.max(np.abs(np.searchsorted(np.sort(r0), grid, "right") / len(r0)
                                   - np.searchsorted(np.sort(vq), grid, "right") / len(vq)))
                srows.append({"species": sp, "feature": name, "quadrant": q, "n": len(vq),
                              "mean_quadrant": vq.mean(), "mean_both_right": r0.mean(),
                              "median_quadrant": np.median(vq), "median_both_right": np.median(r0),
                              "std_mean_diff": (vq.mean() - r0.mean()) / sd, "ks": ks})
    srows.sort(key=lambda r: (r["species"], r["quadrant"], -abs(r["std_mean_diff"])))
    write_csv(OUT / "feature_separation.csv", srows)

    # ---------------- 2b. K mis-ID vs feature (fixed global thresholds)
    curve_feats = ["abs_dll_top", "n_hits", "numPhot_minus_expected", "t_first_ns", "t_span_ns",
                   "frac_first10ns", "col_rms_px", "n_isolated_hits", "n_dgt_outside_5_70ns",
                   "top_llmax_per_photon", "extHit_z_cm", "track_p_dev_GeV"]
    crows = []
    for name in curve_feats:
        v = feat[name]
        edges = np.unique(np.quantile(v[is_k & np.isfinite(v)], np.linspace(0, 1, 6)))
        for b in range(len(edges) - 1):
            inb = (v >= edges[b]) & ((v < edges[b + 1]) if b < len(edges) - 2 else (v <= edges[b + 1]))
            k = is_k & inb; p_ = is_pi & inb
            if k.sum() < 50:
                continue
            gain = lambda ii, k=k: np.mean(top_pion[np.where(k)[0][ii]]) - np.mean(ml_pion[np.where(k)[0][ii]])
            ci = file_boot(None, None, fid[k], gain, rng, n=300)
            crows.append({"feature": name, "bin": b, "lo": edges[b], "hi": edges[b + 1], "n_kaon": int(k.sum()),
                          "kmisid_top": 100 * np.mean(top_pion[k]), "kmisid_ml": 100 * np.mean(ml_pion[k]),
                          "gain_pp": 100 * (np.mean(top_pion[k]) - np.mean(ml_pion[k])),
                          "gain_ci_low": 100 * ci[0], "gain_ci_high": 100 * ci[1],
                          "pi_eff_top": 100 * np.mean(top_pion[p_]) if p_.sum() else np.nan,
                          "pi_eff_ml": 100 * np.mean(ml_pion[p_]) if p_.sum() else np.nan})
    write_csv(OUT / "kmisid_vs_feature.csv", crows)

    # ---------------- 3. decay / end-before-TOP
    drows = []
    end = feat["ended_before_TOP"] > 0
    for sp, sm in (("kaon", is_k), ("pion", is_pi)):
        for label, g in (("ended before TOP", sm & end), ("reached TOP", sm & ~end)):
            row_ = {"species": sp, "group": label, "events": int(g.sum()), "share_percent": 100 * g.sum() / sm.sum()}
            for q in QUAD:
                row_[q] = 100 * np.mean(quad[g] == q) if g.sum() else np.nan
            if sp == "kaon":
                row_["kmisid_top"] = 100 * np.mean(top_pion[g]); row_["kmisid_ml"] = 100 * np.mean(ml_pion[g])
            drows.append(row_)
    write_csv(OUT / "end_before_top.csv", drows)

    # ---------------- 4. operating points
    orows = []
    for eff in (0.80, 0.85, 0.90, 0.95, 0.98, 0.99):
        a, b = thr_at(s_ml, is_pi, eff), thr_at(s_top, is_pi, eff)
        km, kt = np.mean(s_ml[is_k] >= a), np.mean(s_top[is_k] >= b)
        orows.append({"pion_efficiency": eff, "kmisid_top": 100 * kt, "kmisid_ml": 100 * km,
                      "ratio_ml_over_top": km / kt, "kaon_rejection_top": 1 / kt, "kaon_rejection_ml": 1 / km})
    write_csv(OUT / "operating_points.csv", orows)

    # ---------------- 5. complementarity: cross-fitted combination on test files
    fold = (fid % 2)
    comb = np.empty(len(y))
    X = np.column_stack([s_ml, np.clip(s_top, -40, 40)])
    mu, sd = X.mean(0), X.std(0)
    Xs = (X - mu) / sd
    for k in (0, 1):
        w = fit_logreg(Xs[fold != k], (y[fold != k] == 0).astype(float))
        comb[fold == k] = np.column_stack([np.ones((fold == k).sum()), Xs[fold == k]]) @ w
    tc = thr_at(comb, is_pi)
    rows5 = [{"model": "TOP likelihood", "kmisid": 100 * np.mean(top_pion[is_k])},
             {"model": "OmniLearned", "kmisid": 100 * np.mean(ml_pion[is_k])},
             {"model": "OmniLearned + TOP (logistic, 2-fold by file)", "kmisid": 100 * np.mean(comb[is_k] >= tc)}]
    corr = np.corrcoef(np.argsort(np.argsort(s_ml)), np.argsort(np.argsort(s_top)))[0, 1]
    rows5.append({"model": "Spearman correlation of the two scores (all test)", "kmisid": corr})
    write_csv(OUT / "combination.csv", rows5)

    # ---------------- figures
    pdf = PdfPages(OUT / "omnilearned_vs_top.pdf")

    def save(fig, name):
        fig.savefig(OUT / f"{name}.png", dpi=170, bbox_inches="tight"); pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

    # F1 2-D score maps
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, (sp, sm) in zip(axs, (("pions", is_pi), ("kaons", is_k))):
        h = ax.hist2d(np.clip(s_top[sm], -20, 25), np.clip(s_ml[sm], -8, 8), bins=[90, 90],
                      range=[[-20, 25], [-8, 8]], cmap="Greens", norm=matplotlib.colors.LogNorm())
        ax.axvline(t_top, color="#D9962B", lw=1.6); ax.axhline(t_ml, color="#135C45", lw=1.6)
        # x: TOP pion-like to the right; y: OmniLearned pion-like upward
        corners = ({"both right": (0.98, 0.98, "right", "top"), "OmniLearned only": (0.02, 0.98, "left", "top"),
                    "TOP only": (0.98, 0.02, "right", "bottom"), "both wrong": (0.02, 0.02, "left", "bottom")} if sp == "pions" else
                   {"both right": (0.02, 0.02, "left", "bottom"), "OmniLearned only": (0.98, 0.02, "right", "bottom"),
                    "TOP only": (0.02, 0.98, "left", "top"), "both wrong": (0.98, 0.98, "right", "top")})
        for q, (xx, yy, ha, va) in corners.items():
            ax.text(xx, yy, f"{q}\n{100 * np.mean(quad[sm] == q):.1f}%", transform=ax.transAxes, ha=ha, va=va, fontsize=10,
                    bbox=dict(fc="white", ec="none", alpha=.8))
        ax.set_xlabel("TOP  log L_pi - log L_K"); ax.set_ylabel("OmniLearned  logit P(pion)"); ax.set_title(f"Test {sp}")
    fig.suptitle("Each method at its own 90% pion-efficiency threshold", fontsize=12)
    save(fig, "f1_score_map")

    # F2 K mis-ID vs features
    fig, axs = plt.subplots(3, 4, figsize=(16, 10.5)); axs = axs.ravel()
    for ax, name in zip(axs, curve_feats):
        rr = [r for r in crows if r["feature"] == name]
        xc = np.arange(len(rr))
        ax.plot(xc, [r["kmisid_top"] for r in rr], "o-", color="#8A9690", label="TOP likelihood")
        ax.plot(xc, [r["kmisid_ml"] for r in rr], "o-", color="#135C45", label="OmniLearned")
        ax.set_xticks(xc, [f'{r["lo"]:.3g}–{r["hi"]:.3g}' for r in rr], fontsize=7, rotation=25)
        ax.set_title(name, fontsize=10); ax.set_ylabel("K mis-ID (%)"); ax.grid(alpha=.3)
    axs[0].legend(fontsize=9)
    fig.suptitle("Kaon mis-ID in quintiles of each feature (global 90% pion-efficiency thresholds); x = quintile range")
    fig.tight_layout(); save(fig, "f2_kmisid_vs_feature")

    # F3 mean hit maps (column vs time) for kaon quadrants
    def hmap(sel):
        mm = d["mask"][sel]
        H, xe, ye = np.histogram2d(col[sel][mm], t[sel][mm], bins=[32, 33], range=[[0, 64], [4, 70]])
        return H / max(sel.sum(), 1), xe, ye
    ref, xe, ye = hmap(is_k & (quad == "both right"))
    pimap, _, _ = hmap(is_pi & (quad == "both right"))
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.4))
    axs[0].imshow(ref.T, origin="lower", aspect="auto", extent=[0, 64, 4, 70], cmap="Greens")
    axs[0].set_title("kaons, both right: hits per event")
    panels = [("pions − kaons (both right)", pimap - ref)] + [
        (f"kaons, {q} − both right", hmap(is_k & (quad == q))[0] - ref) for q in ("OmniLearned only", "TOP only")]
    for ax, (title, D) in zip(axs[1:], panels):
        v = np.abs(D).max()
        ax.imshow(D.T, origin="lower", aspect="auto", extent=[0, 64, 4, 70], cmap="PuOr_r", vmin=-v, vmax=v)
        ax.set_title(title, fontsize=10)
    for ax in axs:
        ax.set_xlabel("pixel column"); ax.set_ylabel("time (ns)")
    fig.tight_layout(); save(fig, "f3_hit_maps")

    # F4 ROC ratio
    effs = np.linspace(0.70, 0.995, 60)
    km = np.array([np.mean(s_ml[is_k] >= thr_at(s_ml, is_pi, e)) for e in effs])
    kt = np.array([np.mean(s_top[is_k] >= thr_at(s_top, is_pi, e)) for e in effs])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    a1.plot(effs, 100 * kt, color="#8A9690", label="TOP likelihood"); a1.plot(effs, 100 * km, color="#135C45", label="OmniLearned")
    a1.set_ylabel("K mis-ID (%)"); a1.legend(); a1.grid(alpha=.3)
    a2.plot(effs, km / kt, color="#135C45"); a2.axhline(1, color="#8A9690", ls="--"); a2.set_ylabel("OmniLearned / TOP")
    a2.set_xlabel("pion efficiency"); a2.grid(alpha=.3)
    save(fig, "f4_roc_ratio")

    fig = overlay_figure(s_ml, s_top, is_pi, is_k, t_ml, t_top, OUT / "f7_logratio_overlay.png")
    pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

    # ---------------- 6. by TOP best-fit hypothesis
    best = np.argmax(llk, 1)
    hrows = []
    for h in range(6):
        g = is_k & (best == h)
        if g.sum() < 100:
            continue
        hrows.append({"top_best_hypothesis": HYP[h], "kaon_share_percent": 100 * g.sum() / is_k.sum(), "n_kaon": int(g.sum()),
                      "kmisid_top": 100 * np.mean(top_pion[g]), "kmisid_ml": 100 * np.mean(ml_pion[g]),
                      **{f"quad_{q}": 100 * np.mean(quad[g] == q) for q in QUAD}})
    g = is_k & (best != 3)
    hrows.append({"top_best_hypothesis": "not K (any)", "kaon_share_percent": 100 * g.sum() / is_k.sum(), "n_kaon": int(g.sum()),
                  "kmisid_top": 100 * np.mean(top_pion[g]), "kmisid_ml": 100 * np.mean(ml_pion[g]),
                  **{f"quad_{q}": 100 * np.mean(quad[g] == q) for q in QUAD}})
    write_csv(OUT / "by_top_best_hypothesis.csv", hrows)

    # ---------------- 7. special groups: ended before TOP, poorly reconstructed tracks
    groups = {
        "all kaons": is_k,
        "ended before TOP": is_k & (feat["ended_before_TOP"] > 0),
        "track θ off by > 0.2°": is_k & (feat["track_theta_dev_deg"] > 0.2),
        "track |p − 3| > 0.05 GeV": is_k & (feat["track_p_dev_GeV"] > 0.05),
    }
    grows = []
    for name, g in groups.items():
        pg = is_pi & {"all kaons": np.ones_like(is_pi), "ended before TOP": feat["ended_before_TOP"] > 0,
                      "track θ off by > 0.2°": feat["track_theta_dev_deg"] > 0.2,
                      "track |p − 3| > 0.05 GeV": feat["track_p_dev_GeV"] > 0.05}[name]
        grows.append({"group": name, "kaon_share_percent": 100 * g.sum() / is_k.sum(), "n_kaon": int(g.sum()),
                      "kmisid_top": 100 * np.mean(top_pion[g]), "kmisid_ml": 100 * np.mean(ml_pion[g]),
                      "n_pion": int(pg.sum()), "pi_eff_top": 100 * np.mean(top_pion[pg]), "pi_eff_ml": 100 * np.mean(ml_pion[pg])})
    write_csv(OUT / "special_groups.csv", grows)

    def bars(rows, key, title, name):
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        xx = np.arange(len(rows))
        ax.bar(xx - 0.2, [r["kmisid_top"] for r in rows], 0.38, color="#8A9690", label="TOP likelihood")
        ax.bar(xx + 0.2, [r["kmisid_ml"] for r in rows], 0.38, color="#135C45", label="OmniLearned")
        ax.set_xticks(xx, [f'{r[key]}\n({r["kaon_share_percent"]:.1f}% of K)' for r in rows], fontsize=9)
        ax.set_ylabel("K mis-ID at 90% π eff (%)"); ax.set_title(title); ax.legend(); ax.grid(axis="y", alpha=.3)
        save(fig, name)
    bars(hrows, "top_best_hypothesis", "Kaons grouped by the TOP likelihood's best-fit hypothesis", "f5_by_top_hypothesis")
    bars(grows, "group", "Special kaon groups (MC truth / track reconstruction)", "f6_special_groups")
    pdf.close()

    (OUT / "method.json").write_text(json.dumps({
        "test_file": str(TEST), "events": int(len(y)), "best_model": BEST_TAG,
        "thresholds": {"omnilearned_logit_pion": float(t_ml), "top_dll": float(t_top),
                       "definition": "each method at 90% pion efficiency on all test pions"},
        "bootstrap": f"{BOOT} resamples of test source files (300 for feature bins), seed {SEED}",
        "end_before_top": f"MC end vertex radius 0 < rhoDec < {R_TOP_CM} cm (decay or interaction before the TOP bar)",
        **cuts,
        "note": "Descriptive single-seed test-set analysis; thresholds set on test pions."}, indent=2) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
