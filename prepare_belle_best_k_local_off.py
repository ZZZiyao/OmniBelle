#!/usr/bin/env python3
"""Select each training method's best K and configure its local-off control."""

import csv
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
COMPARE = ROOT / "lr_sweep_plots/small_finetune_best_ablation/scratch_vs_finetune.csv"
OUTPUT = ROOT / "lr_sweep_configs/small_best_k_local_off"
BASE = Path("/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact")
KS = {1, 3, 5, 8, 12, 16, 24}
RUNS = (
    ("scratch", "scratch_kaon_misid", "scratch_config"),
    ("finetune", "finetune_kaon_misid", "finetune_config"),
)


def source_path(method, k, tag):
    if method == "scratch":
        return ROOT / "lr_sweep_configs/interaction_ablation" / f"{tag}.yaml"
    return ROOT / "lr_sweep_configs/small_finetune_best_ablation" / f"{tag}.yaml"


def write_once(path, contents):
    if path.exists() and path.read_text() != contents:
        raise FileExistsError(f"Existing file differs: {path}")
    if not path.exists():
        path.write_text(contents)


def main():
    with COMPARE.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    sweep = {int(row["K"]): row for row in rows if row["K"]}
    if len(sweep) != 7 or set(sweep) != KS:
        raise ValueError("Expected seven distinct, evaluated K settings")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for method, metric, tag_key in RUNS:
        k = min(KS, key=lambda candidate: float(sweep[candidate][metric]))
        baseline = sweep[k][tag_key]
        if k == 5:
            tag = ("belle2_exact_a_small_scratch_local_int_off_k5"
                   if method == "scratch" else
                   "belle2_exact_a_small_finetune_best_local_int_off_k5")
            prediction_root = (BASE / "interaction_ablation_evaluation"
                               if method == "scratch" else
                               BASE / "small_finetune_best_ablation_evaluation")
            tasks.append({"method": method, "K": k, "baseline_tag": baseline,
                          "tag": tag, "run": False, "prediction_root": str(prediction_root)})
            continue
        path = source_path(method, k, baseline)
        config = yaml.safe_load(path.read_text())
        if not (config["save_tag"] == baseline and config["size"] == "small"
                and config["K"] == k and config["interaction"]
                and config["local_interaction"] and config["epoch"] == 100
                and config["fine_tune"] == (method == "finetune")):
            raise ValueError(f"Unexpected source configuration: {path}")
        tag = f"belle2_exact_a_small_{method}_best_local_int_off_k{k}"
        variant = dict(config)
        variant.update(outdir=str(BASE / "small_best_k_local_off" / tag),
                       save_tag=tag, local_interaction=False, resuming=False)
        write_once(OUTPUT / f"{tag}.yaml", yaml.safe_dump(variant, sort_keys=False))
        tasks.append({"method": method, "K": k, "baseline_tag": baseline,
                      "tag": tag, "run": True,
                      "prediction_root": str(BASE / "small_best_k_local_off_evaluation")})
    write_once(OUTPUT / "selection.json", json.dumps(tasks, indent=2) + "\n")
    for task in tasks:
        print(f"{task['method']}: best K={task['K']}; "
              f"{'train local off' if task['run'] else 'reuse K=5 local off'}")


if __name__ == "__main__":
    main()
