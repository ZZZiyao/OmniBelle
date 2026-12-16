#!/usr/bin/env python3
"""Check optimizer state alignment for one scratch and one fine-tuned resume."""

import math
from pathlib import Path

import torch
import yaml
from pytorch_optimizer import Lion

from omnilearned.runtime import make_model
from omnilearned.utils import get_param_groups


HERE = Path(__file__).resolve().parent
OLD = Path("/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/lr_sweep_a_lite")
TAGS = (
    "belle2_exact_a_lite_scratch_lr1e-4",
    "belle2_exact_a_lite_finetune_lr3e-5_factor10",
)


def check(tag):
    config = yaml.safe_load((HERE / "lr_sweep_configs/epoch100" / f"{tag}.yaml").read_text())
    state = torch.load(
        OLD / tag / f"best_model_{tag}_latest.pth", map_location="cpu", weights_only=False
    )
    model = make_model(config, False)
    model.load_state_dict(state["model"])
    groups = get_param_groups(
        model, config["wd"], config["lr"], config.get("lr_factor", 1.0),
        config["fine_tune"], config.get("freeze", False),
    )
    optimizer = Lion(groups, betas=(0.95, 0.98))
    optimizer.load_state_dict(state["optimizer"])
    checked = 0
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            moments = optimizer.state[parameter]
            if "exp_avg" in moments:
                assert moments["exp_avg"].shape == parameter.shape, tag
                checked += 1
    assert checked > 0, tag
    total = config["iterations"] * config["epoch"]
    saved_step = state["sched"]["last_epoch"]
    assert saved_step == 60 * config["iterations"] and total == 100 * config["iterations"]
    multiplier = 0.5 * (1 + math.cos(math.pi * saved_step / total))
    bases = state["sched"]["base_lrs"]
    assert len(bases) == len(optimizer.param_groups)
    print(f"{tag}: {len(bases)} LR groups; {checked} optimizer tensors aligned; "
          f"restart LRs {[base * multiplier for base in bases]}")


if __name__ == "__main__":
    for name in TAGS:
        check(name)
