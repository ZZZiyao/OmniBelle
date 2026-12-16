#!/usr/bin/env python3
"""Write matched interaction and neighborhood ablation configurations."""

from pathlib import Path

import yaml


HERE = Path(__file__).resolve().parent
CONFIG_ROOT = HERE / "lr_sweep_configs"
OUTPUT = CONFIG_ROOT / "interaction_ablation"
SCRATCH = Path("/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact")
LITE = CONFIG_ROOT / "epoch100/belle2_exact_a_lite_scratch_lr1e-4.yaml"
SMALL = CONFIG_ROOT / "followup/belle2_exact_a_small_scratch_lr1e-4_epoch100.yaml"
RUNS = (
    ("belle2_exact_a_lite_scratch_int_on_fresh100", LITE, {}),
    ("belle2_exact_a_lite_scratch_int_off_fresh100", LITE, {"interaction": False}),
    ("belle2_exact_a_small_scratch_int_off_k5", SMALL, {"interaction": False}),
    ("belle2_exact_a_small_scratch_local_int_off_k5", SMALL,
     {"local_interaction": False}),
    ("belle2_exact_a_small_scratch_k1", SMALL, {"K": 1}),
    ("belle2_exact_a_small_scratch_k3", SMALL, {"K": 3}),
    ("belle2_exact_a_small_scratch_k8", SMALL, {"K": 8}),
    ("belle2_exact_a_small_scratch_k12", SMALL, {"K": 12}),
    ("belle2_exact_a_small_scratch_k16", SMALL, {"K": 16}),
    ("belle2_exact_a_small_scratch_k24", SMALL, {"K": 24}),
)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for tag, source, changes in RUNS:
        config = yaml.safe_load(source.read_text())
        config.update(
            outdir=str(SCRATCH / "interaction_ablation" / tag),
            save_tag=tag,
            resuming=False,
            **changes,
        )
        if config["epoch"] != 100 or config["lr"] != 1e-4 or config["fine_tune"]:
            raise ValueError(f"Unexpected scratch baseline: {source}")
        path = OUTPUT / f"{tag}.yaml"
        contents = yaml.safe_dump(config, sort_keys=False)
        if path.exists() and path.read_text() != contents:
            raise FileExistsError(f"Configuration differs: {path}")
        if not path.exists():
            path.write_text(contents)
        print(path)


if __name__ == "__main__":
    main()
