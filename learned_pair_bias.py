#!/usr/bin/env python3
"""What the global pair bias learned: evaluate each model's interaction network on real test hit pairs.

The global interaction maps the features of a hit pair (built from row/8, col/16, t/60) to one
additive attention bias per head; the same bias is added in every attention block.  Softmax
ignores a constant per query hit, so each query row is centred over its valid keys before
averaging.  Reported: head-averaged centred bias binned in (signed) column and time difference,
and in pixel distance vs |time difference|.

Run:  module load pytorch
      PYTHONPATH=<grid>/OmniLearned/src:. python -u learned_pair_bias.py
Writes reports/belle2_local_global/pair_bias_*.npz and f4_pair_bias.png.
"""
import json
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from omnilearned import evaluate
from belle2_xy_interaction import make_model

DATA = Path("/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact")
GRID = DATA / "optimizer_grid100_20261212a"
OUT = Path(__file__).resolve().parent / "reports/belle2_local_global"
TEST = DATA / "omnibelle_preprocessed/test/test.h5"
S = "scratch_lion_cosine_lr2e-04_f1_w5"
MODELS = {
    "scratch k=1 (deck model)": (Path(__file__).resolve().parent / "lr_sweep_configs/interaction_ablation/belle2_exact_a_small_scratch_k1.yaml",
                                 DATA / "interaction_ablation/belle2_exact_a_small_scratch_k1/best_model_belle2_exact_a_small_scratch_k1.pt"),
    "scratch k=3": (GRID / f"configs/{S}_k3.yaml", GRID / f"runs/{S}_k3/best_model_{S}_k3.pt"),
    "fine-tune k=16": (Path(__file__).resolve().parent / "lr_sweep_configs/small_finetune_best_ablation/belle2_exact_a_small_finetune_best_k16.yaml",
                       DATA / "small_finetune_best_ablation/belle2_exact_a_small_finetune_best_k16/best_model_belle2_exact_a_small_finetune_best_k16.pt"),
    "scratch k=3, space only": (GRID / f"configs/{S}_k3_xy_distance.yaml", GRID / f"runs/{S}_k3_xy_distance/best_model_{S}_k3_xy_distance.pt"),
}
N_EVENTS = 4000
DCOL = np.arange(-40.5, 41, 1.0)          # signed column difference (pixels)
DT = np.arange(-20, 20.01, 0.5)            # signed time difference (ns)
DIST = np.arange(0, 42, 1.0)               # pixel distance
ADT = np.arange(0, 30.01, 0.5)             # |time difference|


def load(cfg_path, ckpt):
    c = yaml.safe_load(open(cfg_path))
    c["checkpoint_path"] = str(ckpt)
    evaluate.make_model = make_model
    return evaluate.load_for_evaluation(c, "cpu")


def binned(stat_sum, stat_n, a, b, va, vb, w):
    s, _, _ = np.histogram2d(va, vb, [a, b], weights=w)
    n, _, _ = np.histogram2d(va, vb, [a, b])
    stat_sum += s; stat_n += n


def main():
    torch.set_num_threads(16)
    with h5py.File(TEST, "r") as f:
        pid = f["pid"][:]
        rng = np.random.default_rng(7)
        idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(pid == s), N_EVENTS // 2, replace=False) for s in (0, 1)]))
        x = f["data"][idx][..., :3].astype(np.float32)
        m = f["mask"][idx].astype(bool)
    row, col, t = x[..., 0] * 8, x[..., 1] * 16, x[..., 2] * 60
    summary = {}
    fig, axes = plt.subplots(2, len(MODELS), figsize=(5 * len(MODELS), 8.5))
    for mi, (name, (cfg, ckpt)) in enumerate(MODELS.items()):
        model = load(cfg, ckpt)
        inter = model.body.interaction
        H = model.body.num_heads
        acc = {k: np.zeros((len(a) - 1, len(b) - 1)) for k, (a, b) in {"cdt": (DCOL, DT), "dist": (DIST, ADT)}.items()}
        cnt = {k: np.zeros_like(v) for k, v in acc.items()}
        head_spread = []
        with torch.no_grad():
            for s in range(0, len(idx), 250):
                xb = torch.from_numpy(x[s:s + 250]); mb = torch.from_numpy(m[s:s + 250])[..., None]
                xb = torch.where(mb, xb, 0.0)
                out = inter(xb, mb, None)
                B, M = xb.shape[:2]
                bias = out.reshape(B, H, M, M).float().numpy()
                pm = (m[s:s + 250, :, None] & m[s:s + 250, None, :])
                eye = np.eye(M, dtype=bool)[None]
                pm = pm & ~eye
                # centre each query row over its valid keys (softmax is shift invariant per row)
                cnt_row = pm.sum(-1, keepdims=True)[:, None]
                mean_row = np.where(pm[:, None], bias, 0).sum(-1, keepdims=True) / np.maximum(cnt_row, 1)
                cb = (bias - mean_row)
                head_spread.append(cb.std(axis=(0, 2, 3)))
                hb = cb.mean(1)                                  # head average
                r, c_, tt = row[s:s + 250], col[s:s + 250], t[s:s + 250]
                dcol = (c_[:, None, :] - c_[:, :, None])          # key minus query
                drow = (r[:, None, :] - r[:, :, None])
                dt = (tt[:, None, :] - tt[:, :, None])
                sel = pm
                binned(acc["cdt"], cnt["cdt"], DCOL, DT, dcol[sel], dt[sel], hb[sel])
                binned(acc["dist"], cnt["dist"], DIST, ADT, np.hypot(dcol, drow)[sel], np.abs(dt)[sel], hb[sel])
        res = {k: np.where(cnt[k] > 30, acc[k] / np.maximum(cnt[k], 1), np.nan) for k in acc}
        np.savez_compressed(OUT / f"pair_bias_{mi}.npz", name=name, dcol=DCOL, dt=DT, dist=DIST, adt=ADT,
                            col_dt=res["cdt"], col_dt_n=cnt["cdt"], dist_adt=res["dist"], dist_adt_n=cnt["dist"])
        summary[name] = {"heads": int(H), "per_head_spread": np.mean(head_spread, 0).round(3).tolist()}
        lim = np.nanpercentile(np.abs(res["cdt"]), 98)
        ax = axes[0, mi]
        im = ax.pcolormesh(DCOL, DT, res["cdt"].T, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="flat")
        ax.set(xlabel="Δ column (pixels, key − query)", ylabel="Δ t (ns, key − query)", title=name)
        fig.colorbar(im, ax=ax, label="centred bias (head mean)")
        ax = axes[1, mi]
        lim2 = np.nanpercentile(np.abs(res["dist"]), 98)
        im = ax.pcolormesh(DIST, ADT, res["dist"].T, cmap="RdBu_r", vmin=-lim2, vmax=lim2, shading="flat")
        ax.set(xlabel="pixel distance", ylabel="|Δ t| (ns)")
        fig.colorbar(im, ax=ax, label="centred bias (head mean)")
        print(name, summary[name], flush=True)
    fig.suptitle("Learned global pair bias on real test hit pairs (red: attend more, blue: attend less)")
    fig.savefig(OUT / "f4_pair_bias.png", dpi=140, bbox_inches="tight")
    json.dump(summary, open(OUT / "pair_bias_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
