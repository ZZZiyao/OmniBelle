#!/usr/bin/env python3
"""Build 100-epoch LR configs and stage complete 60-epoch checkpoints."""

import argparse
import json
import shutil
from pathlib import Path

import yaml


HERE = Path(__file__).resolve().parent
CONFIGS = HERE / "lr_sweep_configs"
CONFIGS_100 = CONFIGS / "epoch100"
SCRATCH = Path("/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact")
OLD_RUNS = SCRATCH / "lr_sweep_a_lite"
NEW_RUNS = SCRATCH / "lr_sweep_a_lite_100"
EXTRA = (
    ("belle2_exact_a_lite_finetune_lr4e-5_factor7p5", 4e-5, 7.5),
    ("belle2_exact_a_lite_finetune_lr5e-5_factor6", 5e-5, 6.0),
)


def original_paths():
    paths = sorted(CONFIGS.glob("belle2_exact_a_lite_*.yaml"))
    paths = [p for p in paths if "_scratch_" in p.stem or "_finetune_" in p.stem]
    if len(paths) != 15:
        raise ValueError(f"Expected 15 completed LR sweep configurations; found {len(paths)}")
    return paths


def write_config(tag, config):
    destination = CONFIGS_100 / f"{tag}.yaml"
    contents = yaml.safe_dump(config, sort_keys=False)
    if destination.exists():
        if destination.read_text() != contents:
            raise FileExistsError(f"Existing config differs: {destination}")
    else:
        destination.write_text(contents)
    print(destination)


def build_configs():
    CONFIGS_100.mkdir(parents=True, exist_ok=True)
    for path in original_paths():
        config = yaml.safe_load(path.read_text())
        tag = path.stem
        if config["save_tag"] != tag or config["epoch"] != 60:
            raise ValueError(f"Unexpected source config: {path}")
        config.update(outdir=str(NEW_RUNS / tag), epoch=100, resuming=True)
        write_config(tag, config)
    source = yaml.safe_load(
        (CONFIGS / "belle2_exact_a_lite_finetune_lr3e-5_factor10.yaml").read_text()
    )
    for tag, lr, factor in EXTRA:
        config = dict(source)
        config.update(
            outdir=str(NEW_RUNS / tag), save_tag=tag,
            lr=lr, lr_factor=factor, epoch=100, resuming=False,
        )
        write_config(tag, config)


def stage_resume(tag):
    import torch

    if tag not in {path.stem for path in original_paths()}:
        raise ValueError(f"Unknown 60-epoch run: {tag}")
    target_config = yaml.safe_load((CONFIGS_100 / f"{tag}.yaml").read_text())
    source = OLD_RUNS / tag
    destination = NEW_RUNS / tag
    latest_name = f"best_model_{tag}_latest.pth"
    best_name = f"best_model_{tag}.pt"
    training_name = f"training_{tag}.json"
    state = torch.load(source / latest_name, map_location="cpu", weights_only=False)
    if state.get("epoch") != 60 or len(state.get("rng_by_rank", [])) != 4:
        raise ValueError(f"Expected a complete 60-epoch, four-rank checkpoint: {source}")
    previous = state.get("config", {})
    for key in ("save_tag", "lr", "lr_factor", "batch", "iterations", "seed", "fine_tune"):
        expected = target_config.get(key, 1.0 if key == "lr_factor" else None)
        if previous.get(key) != expected:
            raise ValueError(f"Checkpoint/config mismatch for {tag}: {key}")
    for key in ("model", "optimizer", "sched", "global_step"):
        if key not in state:
            raise ValueError(f"Missing {key} in {source / latest_name}")
    history = json.loads((source / training_name).read_text())
    if len(history["train_loss"]) != 60 or len(history["val_loss"]) != 60:
        raise ValueError(f"Incomplete source history: {source / training_name}")
    destination.mkdir(parents=True, exist_ok=True)
    for name in (latest_name, best_name, training_name):
        target = destination / name
        if not target.exists():
            temporary = target.with_suffix(target.suffix + ".stage")
            shutil.copy2(source / name, temporary)
            temporary.replace(target)
    print(f"Staged {tag}: epoch 60 -> 100 in {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("configs")
    sub.add_parser("stage-all")
    stage = sub.add_parser("stage")
    stage.add_argument("tag")
    args = parser.parse_args()
    if args.command == "configs":
        build_configs()
    elif args.command == "stage-all":
        for path in original_paths():
            stage_resume(path.stem)
    else:
        stage_resume(args.tag)


if __name__ == "__main__":
    main()
