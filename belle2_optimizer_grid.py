#!/usr/bin/env python3
"""Prepare the optimizer grid and score its validation predictions."""

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONFIGS = ROOT / "lr_sweep_configs"
DATA = Path("/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact")
DATASET = "omnibelle_preprocessed"
FT_TEMPLATE = (
    CONFIGS / "small_finetune_lr_sweep/belle2_exact_a_small_finetune_k5_lr2e-5_factor2.yaml"
)
SCRATCH_TEMPLATE = CONFIGS / "followup/belle2_exact_a_small_scratch_lr1e-4_epoch100.yaml"
PRIMARY_METRIC = "kaon_misid_at_90pct_pion_efficiency"
ROUTES = ("scratch", "finetune")
INTERACTION_VARIANTS = ((False, True), (True, False))
K_VARIANTS = (1, 3, 8, 12, 16)


def make_native_ranger(ranger, groups, total):
    """Keep native warmup and warmdown timing, with a floor per LR group."""
    class GroupwiseRanger21(ranger):
        def step(self, closure=None):
            self.applied_lrs = []
            result = super().step(closure)
            if len(self.applied_lrs) != len(self.param_groups):
                raise RuntimeError("Ranger21 did not apply its native scheduling to every group")
            return result

        def warm_down(self, lr, iteration):
            if iteration >= self.start_warm_down:
                steps = max(iteration + 1 - self.start_warm_down, 1)
                fraction = min(steps / (self.num_warm_down_iterations + 1), 1.0)
                # Native defaults end at 3e-5 for a 1e-3 reference LR.
                # Apply the same relative floor to both parameter groups.
                lr *= 1.0 - 0.97 * fraction
            self.applied_lrs.append(float(lr))
            self.current_lr = lr
            return lr

    return GroupwiseRanger21(groups, num_iterations=total)


def write_config(work, config):
    import yaml

    name = config["save_tag"]
    config["outdir"] = str(work / "runs" / name)
    (work / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


def prepare(work, epochs):
    import yaml

    (work / "configs").mkdir(parents=True, exist_ok=False)
    templates = {
        route: yaml.safe_load(path.read_text())
        for route, path in (("scratch", SCRATCH_TEMPLATE), ("finetune", FT_TEMPLATE))
    }
    tags = []

    def add(route, optim, sched, lr, factor=1, warmup=0):
        name = f"{route}_{optim}_{sched}_lr{lr:.0e}_f{factor}_w{warmup}"
        config = dict(templates[route], epoch=epochs, seed=42, K=5, lr=lr,
                      lr_factor=float(factor), optim=optim, sched=sched,
                      warmup_epoch=warmup, save_tag=name)
        write_config(work, config)
        tags.append(name)

    for optim, sched in (("adam", "cosine"), ("adam", "onecycle"), ("ranger", "ranger_native")):
        for lr in (5e-5, 1e-4, 3e-4):
            add("scratch", optim, sched, lr)
        for lr, factor in itertools.product((1e-5, 2e-5, 6e-5), (2, 3)):
            add("finetune", optim, sched, lr, factor)
        if optim == "adam" and sched == "onecycle":
            for warmup in (0, 5):
                add("scratch", "lion", "cosine", 1e-4, warmup=warmup)
                add("finetune", "lion", "cosine", 2e-5, factor=2, warmup=warmup)

    assert len(set(tags)) == len(tags) == 31
    (work / "tags.txt").write_text("\n".join(tags) + "\n")


def extend_scratch_adam(work, replace_index):
    import yaml

    manifest = work / "tags.txt"
    tags = manifest.read_text().splitlines()
    old_onecycle = "scratch_adam_onecycle_lr5e-05_f1_w0"
    new_onecycle = "scratch_adam_onecycle_lr6e-04_f1_w0"
    new_cosine = "scratch_adam_cosine_lr6e-04_f1_w0"
    if tags[replace_index] == new_onecycle and tags[-1] == new_cosine:
        print(len(tags) - 1)
        return
    if len(tags) != 31 or tags[replace_index] != old_onecycle:
        raise ValueError("The live grid does not match the expected AdamW scratch grid")
    if (work / "runs" / old_onecycle).exists():
        raise RuntimeError("The existing one-cycle task has already created training output")
    for original, new in (
        (old_onecycle, new_onecycle),
        ("scratch_adam_cosine_lr3e-04_f1_w0", new_cosine),
    ):
        config = yaml.safe_load((work / "configs" / f"{original}.yaml").read_text())
        if config["optim"] != "adam" or config["fine_tune"] or config["epoch"] != 100:
            raise ValueError(f"Unexpected source configuration: {original}")
        write_config(work, dict(config, lr=6e-4, save_tag=new))
    tags[replace_index] = new_onecycle
    tags.append(new_cosine)
    staged = manifest.with_suffix(".tmp")
    staged.write_text("\n".join(tags) + "\n")
    staged.replace(manifest)
    print(len(tags) - 1)


def extend_scratch_lion(work):
    import yaml

    manifest = work / "tags.txt"
    tags = manifest.read_text().splitlines()
    variants = [f"scratch_lion_cosine_lr2e-04_f1_w{warmup}" for warmup in (0, 5)]
    if tags[-2:] == variants:
        print(f"{len(tags) - 2}-{len(tags) - 1}")
        return
    if any(name in tags for name in variants):
        raise ValueError("Lion extension already appears in the grid manifest")
    for warmup, name in zip((0, 5), variants):
        source = f"scratch_lion_cosine_lr1e-04_f1_w{warmup}"
        if source not in tags:
            raise ValueError(f"Missing matched Lion baseline: {source}")
        config = yaml.safe_load((work / "configs" / f"{source}.yaml").read_text())
        if (config["optim"], config["sched"], config["size"], config["fine_tune"],
            config["K"], config["epoch"], config["warmup_epoch"]) != (
            "lion", "cosine", "small", False, 5, 100, warmup,
        ):
            raise ValueError(f"Unexpected Lion baseline: {source}")
        write_config(work, dict(config, lr=2e-4, save_tag=name))
    start = len(tags)
    staged = manifest.with_suffix(".tmp")
    staged.write_text("\n".join(tags + variants) + "\n")
    staged.replace(manifest)
    print(f"{start}-{start + 1}")


def extend_upper_lr(work, optimizer):
    import yaml

    manifest = work / "tags.txt"
    tags = manifest.read_text().splitlines()
    if optimizer == "adam":
        trials = (
            ("scratch_adam_cosine_lr6e-04_f1_w0", "scratch_adam_cosine_lr1e-03_f1_w0", 1e-3),
            ("finetune_adam_cosine_lr6e-05_f3_w0", "finetune_adam_cosine_lr1e-04_f3_w0", 1e-4),
        )
        warmup = 0
    else:
        source = "scratch_lion_cosine_lr2e-04_f1_w5"
        trials = tuple((source, f"scratch_lion_cosine_lr{lr:.0e}_f1_w5", lr)
                       for lr in (3e-4, 4e-4))
        warmup = 5
    names = [name for _, name, _ in trials]
    if any(name in tags for name in names):
        first = tags.index(names[0]) if names[0] in tags else -1
        if first >= 0 and tags[first:first + len(names)] == names:
            print(f"{first}-{first + len(names) - 1}")
            return
        raise ValueError(f"Incomplete {optimizer} extension in the grid manifest")
    for source, name, lr in trials:
        if source not in tags or not (work / "runs" / source / "validation.json").is_file():
            raise ValueError(f"Missing validated reference for {name}: {source}")
        config = yaml.safe_load((work / "configs" / f"{source}.yaml").read_text())
        if (config["optim"], config["sched"], config["size"], config["K"], config["epoch"],
            config["warmup_epoch"], config["resuming"]) != (
            optimizer, "cosine", "small", 5, 100, warmup, False,
        ):
            raise ValueError(f"Unexpected {optimizer} baseline: {source}")
        write_config(work, dict(config, lr=lr, save_tag=name))
    staged = manifest.with_suffix(".tmp")
    staged.write_text("\n".join(tags + names) + "\n")
    staged.replace(manifest)
    print(f"{len(tags)}-{len(tags) + 1}")


def score(work, name, checkpoint_path=None):
    import h5py
    import numpy as np
    import torch
    import yaml

    from belle2_lr_sweep_analysis import load_probabilities, measure

    config = yaml.safe_load((work / "configs" / f"{name}.yaml").read_text())
    with h5py.File(DATA / DATASET / "val/val.h5") as source:
        labels = source["pid"][:].astype(np.int64).reshape(-1)
    probabilities = load_probabilities(name, labels, work / "predictions")
    metrics, _ = measure(labels, probabilities[:, 0])
    checkpoint = torch.load(
        checkpoint_path or work / "runs" / name / f"best_model_{name}.pt",
        map_location="cpu",
        weights_only=False,
    )
    record = {
        "name": name,
        "route": "finetune" if config["fine_tune"] else "scratch",
        **{key: config[key] for key in ("optim", "sched", "lr", "lr_factor", "warmup_epoch")},
        **{key: config[key] for key in ("epoch", "K", "interaction", "local_interaction")},
        "interaction_type": config.get("interaction_type", "lhc"),
        "validation_events": len(labels),
        "best_loss_epoch": int(checkpoint["epoch"]),
        "best_val_loss": float(checkpoint["loss"]),
        "accuracy_argmax": float(np.mean(probabilities.argmax(axis=1) == labels)),
        **metrics,
    }
    if checkpoint_path is not None:
        record["checkpoint_path"] = str(checkpoint_path)
    print(json.dumps(record, indent=2), flush=True)
    dest = work / "runs" / name / "validation.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2) + "\n")
    temp.replace(dest)


def summarize(work):
    paths = sorted((work / "runs").glob("*/validation.json"))
    rows = [json.loads(path.read_text()) for path in paths]
    if not rows:
        raise RuntimeError("No completed validation results")
    rows.sort(key=lambda row: (row["route"], row[PRIMARY_METRIC], row["name"]))
    with (work / "validation_metrics.csv").open("w", newline="") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def eligible_grid_tags(work):
    tags = (work / "tags.txt").read_text().splitlines()
    exclusions = work / "excluded_tags.txt"
    excluded = set(exclusions.read_text().splitlines()) if exclusions.exists() else set()
    return [name for name in tags if name not in excluded]


def best_validation_run(work, names, context):
    paths = [work / "runs" / name / "validation.json" for name in names]
    missing = [path.parent.name for path in paths if not path.is_file()]
    if missing:
        print(f"Missing validation runs for {context}: {', '.join(missing)}", file=sys.stderr)
    rows = [json.loads(path.read_text()) for path in paths if path.is_file()]
    eligible = [row for row in rows if row["unique_pion_scores"] > 1]
    if not eligible:
        raise RuntimeError(f"No eligible checkpoint with nonconstant scores for {context}")
    return min(eligible, key=lambda row: (
        row[PRIMARY_METRIC], -row["auc_pion_positive"], row["name"]
    ))["name"]


def select_warmup(work, route):
    import yaml

    tags = eligible_grid_tags(work)
    names = [name for name in tags if name.startswith(f"{route}_adam_cosine_")]
    original = best_validation_run(work, names, f"{route} AdamW cosine")
    config = yaml.safe_load((work / "configs" / f"{original}.yaml").read_text())
    name = warmup_name(original)
    write_config(work, dict(config, warmup_epoch=5, save_tag=name))
    print(name)


def warmup_name(name):
    if not name.endswith("_w0"):
        raise ValueError(f"Expected a zero-warmup tag: {name}")
    return name[:-3] + "_w5"


def interaction_name(baseline, global_on, local_on):
    return f"{baseline}_global{int(global_on)}_local{int(local_on)}"


def historical_interaction_checkpoint(config):
    import yaml

    def training_settings(values):
        settings = {"lr_factor": 1.0, "warmup_epoch": 0, **values}
        return {key: value for key, value in settings.items() if key not in ("outdir", "save_tag")}

    expected = training_settings(config)
    for directory in ("interaction_ablation", "small_finetune_best_ablation", "small_best_k_local_off"):
        for path in sorted((CONFIGS / directory).glob("*.yaml")):
            historical = yaml.safe_load(path.read_text())
            if training_settings(historical) != expected:
                continue
            tag = historical["save_tag"]
            run = Path(historical["outdir"])
            history = run / f"training_{tag}.json"
            checkpoint = run / f"best_model_{tag}.pt"
            if (checkpoint.is_file() and history.is_file()
                    and len(json.loads(history.read_text())["val_loss"]) == config["epoch"]):
                print(checkpoint)
                return


def best_optimizer_run(work, route):
    tags = eligible_grid_tags(work)
    names = [name for name in tags if name.startswith(f"{route}_")]
    cosine = [name for name in names if name.startswith(f"{route}_adam_cosine_")]
    for tag in cosine:
        warmup = warmup_name(tag)
        if (work / "configs" / f"{warmup}.yaml").is_file():
            names.append(warmup)
    return best_validation_run(work, names, f"{route} optimizer grid")


def followup(work, stage, index):
    import yaml

    variants = K_VARIANTS
    if stage == "interaction":
        variants = INTERACTION_VARIANTS
    elif stage == "interaction-both":
        variants = tuple(itertools.product(("best", "k5"), INTERACTION_VARIANTS))
    if not 0 <= index < len(ROUTES) * len(variants):
        raise ValueError(f"Invalid {stage} index: {index}")
    route = ROUTES[index // len(variants)]
    variant = variants[index % len(variants)]
    baseline = best_optimizer_run(work, route)

    if stage == "kscan":
        source = baseline
        name = f"{source}_k{variant}"
        changes = {"K": variant}
    else:
        target = "best"
        if stage == "interaction-both":
            target, variant = variant
        source = baseline
        if target == "best":
            names = [baseline] + [f"{baseline}_k{k}" for k in K_VARIANTS]
            source = best_validation_run(work, names, f"{route} K scan")
            if stage == "interaction-both" and source == baseline:
                print(f"{route} selected K=5; its dedicated tasks cover K=5", file=sys.stderr)
                return
        global_on, local_on = variant
        name = interaction_name(source, global_on, local_on)
        changes = {"interaction": global_on, "local_interaction": local_on}

    config = yaml.safe_load((work / "configs" / f"{source}.yaml").read_text())
    if (stage == "kscan" and config["K"] != 5) or config["resuming"]:
        raise ValueError(f"Unexpected follow-up source: {source}")
    write_config(work, dict(config, **changes, save_tag=name))
    (work / "configs" / f"{name}.parent.txt").write_text(source + "\n")
    print(f"Selected {source} for {name}", file=sys.stderr)
    print(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=(
        "prepare", "extend-scratch-adam", "extend-scratch-lion", "extend-adam-upper",
        "extend-lion-upper", "score",
        "warmup", "interaction", "interaction-both", "historical-interaction", "kscan", "summarize",
    ))
    parser.add_argument("work", type=Path)
    parser.add_argument("name", nargs="?")
    parser.add_argument("--epochs", type=int, choices=(40, 60, 80, 100), default=40)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.work, args.epochs)
    elif args.command == "extend-scratch-adam":
        extend_scratch_adam(args.work, int(args.name))
    elif args.command == "extend-scratch-lion":
        extend_scratch_lion(args.work)
    elif args.command in ("extend-adam-upper", "extend-lion-upper"):
        extend_upper_lr(args.work, args.command.split("-")[1])
    elif args.command == "score":
        score(args.work, args.name, args.checkpoint)
    elif args.command == "warmup":
        select_warmup(args.work, args.name)
    elif args.command == "historical-interaction":
        import yaml

        historical_interaction_checkpoint(yaml.safe_load(
            (args.work / "configs" / f"{args.name}.yaml").read_text()
        ))
    elif args.command in ("interaction", "interaction-both", "kscan"):
        followup(args.work, args.command, int(args.name))
    else:
        summarize(args.work)


if __name__ == "__main__":
    main()
