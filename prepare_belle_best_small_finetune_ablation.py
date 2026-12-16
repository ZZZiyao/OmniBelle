#!/usr/bin/env python3
"""Select the best completed K=5 LR scan and make matched small ablations."""

import csv
import json
import math
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent
SWEEP = ROOT / "lr_sweep_configs/small_finetune_lr_sweep"
RANKING = ROOT / "lr_sweep_plots/small_finetune_lr_sweep/ranking.csv"
OUTPUT = ROOT / "lr_sweep_configs/small_finetune_best_ablation"
DATA = Path("/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact")
METRIC = "kaon_misid_at_90pct_pion_efficiency"
RUNS = (
    ("int_off_k5", {"interaction": False}),
    ("local_int_off_k5", {"local_interaction": False}),
    ("k1", {"K": 1}),
    ("k3", {"K": 3}),
    ("k8", {"K": 8}),
    ("k12", {"K": 12}),
    ("k16", {"K": 16}),
    ("k24", {"K": 24}),
)


def write_once(path: Path, contents: str) -> None:
    if path.exists() and path.read_text() != contents:
        raise FileExistsError(f"Existing file differs: {path}")
    if not path.exists():
        path.write_text(contents)


def main() -> None:
    with RANKING.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 10 or len({row["config"] for row in rows}) != 10:
        raise ValueError("Expected ten distinct evaluated LR configurations")
    for row in rows:
        value = float(row[METRIC])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid test mis-ID: {row}")
    best = min(rows, key=lambda row: float(row[METRIC]))
    tag = best["config"]
    source_path = SWEEP / f"{tag}.yaml"
    config = yaml.safe_load(source_path.read_text())
    if not (config["save_tag"] == tag and config["size"] == "small"
            and config["fine_tune"] and config["K"] == 5
            and config["interaction"] and config["local_interaction"]
            and config["epoch"] == 100 and config["iterations"] == 1000
            and config["val_iterations"] == 500):
        raise ValueError(f"Unexpected best K=5 source: {source_path}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    selection = {
        "baseline_tag": tag,
        "test_kaon_misid_at_90pct_pion_efficiency": float(best[METRIC]),
        "base_lr": float(config["lr"]),
        "factor": float(config["lr_factor"]),
        "source_config": str(source_path),
    }
    write_once(OUTPUT / "selection.json", json.dumps(selection, indent=2) + "\n")
    tags = []
    for suffix, changes in RUNS:
        ablation_tag = f"belle2_exact_a_small_finetune_best_{suffix}"
        variant = dict(config)
        variant.update(
            outdir=str(DATA / "small_finetune_best_ablation" / ablation_tag),
            save_tag=ablation_tag,
            resuming=False,
            **changes,
        )
        write_once(OUTPUT / f"{ablation_tag}.yaml",
                   yaml.safe_dump(variant, sort_keys=False))
        tags.append(ablation_tag)
    write_once(OUTPUT / "tags.txt", "\n".join(tags) + "\n")
    print(f"Selected {tag}: K mis-ID {100 * float(best[METRIC]):.2f}%")
    print(f"Generated {len(tags)} matched small ablations in {OUTPUT}")


if __name__ == "__main__":
    main()
