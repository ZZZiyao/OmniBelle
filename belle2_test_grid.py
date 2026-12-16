#!/usr/bin/env python3
"""Evaluate saved Belle II grid checkpoints on the fixed test split."""

import argparse
import csv
import json
import sys
from pathlib import Path


METRIC = "kaon_misid_at_90pct_pion_efficiency"


def prepare(work):
    import torch

    candidates = []
    for run in sorted((work / "runs").iterdir()):
        if not run.is_dir():
            continue
        name = run.name
        default = run / f"best_model_{name}.pt"
        validation = run / "validation.json"
        if validation.is_file():
            record = json.loads(validation.read_text())
            checkpoint = Path(record.get("checkpoint_path", default))
            trained_epochs = record["epoch"]
        elif default.is_file():
            checkpoint = default
            latest = run / f"best_model_{name}_latest.pth"
            saved = torch.load(latest, map_location="cpu", weights_only=False)
            trained_epochs = saved["epoch"]
            config = saved["config"]
            record = {
                "route": "finetune" if config["fine_tune"] else "scratch",
                **{key: config[key] for key in ("optim", "sched", "epoch", "lr", "lr_factor",
                                                "warmup_epoch", "K", "interaction",
                                                "local_interaction", "interaction_type")},
            }
        else:
            continue
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        candidates.append({
            "name": name,
            "checkpoint": str(checkpoint),
            "trained_epochs": trained_epochs,
            "checkpoint_status": "complete" if trained_epochs == record["epoch"] else "partial",
            "validation": record,
        })
    if not candidates:
        raise RuntimeError(f"No saved checkpoints in {work / 'runs'}")
    candidates.sort(key=lambda entry: (entry["validation"].get(METRIC, float("inf")), entry["name"]))
    return candidates


def score(candidate, predictions):
    import numpy as np

    from belle2_lr_sweep_analysis import load_probabilities, load_test, measure

    name = candidate["name"]
    labels, top = load_test()
    probabilities = load_probabilities(name, labels, predictions)
    metrics, _ = measure(labels, probabilities[:, 0])
    top_metrics, _ = measure(labels, top)
    validation = candidate["validation"]
    result = {
        **{key: value for key, value in candidate.items() if key != "validation"},
        **{key: validation.get(key) for key in ("route", "optim", "sched", "epoch", "lr", "lr_factor",
                                                "warmup_epoch", "K", "interaction", "local_interaction",
                                                "interaction_type", "best_loss_epoch", "best_val_loss")},
        "validation_kaon_misid_at_90pct_pion_efficiency": validation.get(METRIC),
        "split": "test",
        "test_events": len(labels),
        "accuracy_argmax": float(np.mean(probabilities.argmax(axis=1) == labels)),
        "top_kaon_misid_at_90pct_pion_efficiency": top_metrics[METRIC],
        **metrics,
    }
    if result["best_loss_epoch"] is None:
        import torch

        saved = torch.load(candidate["checkpoint"], map_location="cpu", weights_only=False)
        result.update(best_loss_epoch=int(saved["epoch"]), best_val_loss=float(saved["loss"]))
    (predictions / name / "test.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{name}: K mis-ID={metrics[METRIC]:.4%}, AUC={metrics['auc_pion_positive']:.5f}")


def collect(candidates, output):
    records = []
    missing = []
    for candidate in candidates:
        name = candidate["name"]
        path = output / "predictions" / name / "test.json"
        if not path.is_file():
            missing.append(name)
            continue
        record = json.loads(path.read_text())
        if (record["name"], record["checkpoint"], record["split"], record["test_events"]) != (
            name, candidate["checkpoint"], "test", 154715
        ):
            raise ValueError(f"Invalid test result in {path}")
        records.append(record)
    if missing:
        raise RuntimeError(f"Missing {len(missing)} test evaluations: {', '.join(missing)}")
    records.sort(key=lambda row: (row["checkpoint_status"] == "partial", row[METRIC], row["name"]))
    csv_path = output / "test_metrics.csv"
    temporary = csv_path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(csv_path)
    print(f"Evaluated {len(records)} checkpoints on {records[0]['test_events']:,} test events: {csv_path}")


def main():
    if sys.argv[1:2] == ["evaluate"]:
        from omnilearned import cli, evaluate

        from belle2_xy_interaction import make_model

        evaluate.make_model = make_model
        cli.app()
        return

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.required = True
    manifest = commands.add_parser("manifest")
    manifest.add_argument("work", type=Path)
    manifest.add_argument("destination", type=Path)
    for command in ("list", "score", "collect"):
        action = commands.add_parser(command)
        action.add_argument("manifest", type=Path)
        if command != "list":
            action.add_argument("output", type=Path)
        if command == "score":
            action.add_argument("index", type=int)
    args = parser.parse_args()
    if args.command == "manifest":
        candidates = prepare(args.work)
        temporary = args.destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(candidates, indent=2) + "\n")
        temporary.replace(args.destination)
        return
    candidates = json.loads(args.manifest.read_text())
    if args.command == "list":
        for entry in candidates:
            print(entry["name"], entry["checkpoint"], sep="\t")
    elif args.command == "score":
        score(candidates[args.index], args.output)
    else:
        collect(candidates, args.output)


if __name__ == "__main__":
    main()
