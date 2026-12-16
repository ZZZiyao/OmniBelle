#!/usr/bin/env python3
"""Prepare a matched XY-distance-only entry without changing the grid ranking."""

import argparse
import sys
from pathlib import Path

import yaml

from belle2_optimizer_grid import (
    K_VARIANTS,
    ROUTES,
    best_optimizer_run,
    best_validation_run,
    write_config,
)
from belle2_xy_interaction import XY_DISTANCE


XY_SWITCHES = ((False, True), (True, False), (False, False))


def prepare(work, route, choose_best_k, switches=None):
    baseline = best_optimizer_run(work, route)
    source = baseline
    if choose_best_k:
        options = [baseline] + [f"{baseline}_k{k}" for k in K_VARIANTS]
        missing = [tag for tag in options if not (work / "runs" / tag / "validation.json").is_file()]
        if missing:
            raise RuntimeError(f"Complete the {route} K scan before choosing best K: {', '.join(missing)}")
        source = best_validation_run(work, options, f"{route} K scan")
        if source == baseline and switches is None:
            print(f"{route} best K is 5; the K=5 task already covers it", file=sys.stderr)
            return
    config = yaml.safe_load((work / "configs" / f"{source}.yaml").read_text())
    if (config["interaction_type"] != "astro" or not config["interaction"]
            or not config["local_interaction"] or config["resuming"]):
        raise ValueError(f"Expected the original global-on/local-on control: {source}")
    name = f"{source}_xy_distance"
    if switches is not None:
        if route != "scratch" or config["K"] != 3:
            raise ValueError("The XY switch ablation is matched to scratch K=3")
        global_on, local_on = switches
        name += f"_global{int(global_on)}_local{int(local_on)}"
        config.update(interaction=global_on, local_interaction=local_on)
    write_config(work, dict(config, save_tag=name, interaction_type=XY_DISTANCE))
    (work / "configs" / f"{name}.parent.txt").write_text(source + "\n")
    print(f"{route}, K={config['K']}: XY distance only, paired with {source}", file=sys.stderr)
    print(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument(
        "index", type=int, choices=range(7),
        help=("0=scratch K=5, 1=scratch best K, 2=fine-tune K=5, 3=fine-tune best K; "
              "4–6=scratch K=3 XY-only with global off, local off, both off"),
    )
    args = parser.parse_args()
    if args.index < 4:
        prepare(args.work, ROUTES[args.index // 2], choose_best_k=bool(args.index % 2))
    else:
        prepare(args.work, "scratch", choose_best_k=True, switches=XY_SWITCHES[args.index - 4])


if __name__ == "__main__":
    main()
