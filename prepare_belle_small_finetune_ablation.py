#!/usr/bin/env python3
"""Generate matched small fine-tune configs from the best lite fine-tune."""

from pathlib import Path

import yaml


HERE = Path(__file__).resolve().parent
CONFIG_ROOT = HERE / "lr_sweep_configs"
SOURCE = CONFIG_ROOT / "epoch100/belle2_exact_a_lite_finetune_lr5e-5_factor6.yaml"
SCRATCH_BASELINE = CONFIG_ROOT / "followup/belle2_exact_a_small_scratch_lr1e-4_epoch100.yaml"
OUTPUT = CONFIG_ROOT / "small_finetune_ablation"
DATA_ROOT = Path("/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact")
PREFIX = "belle2_exact_a_small_finetune_lr5e-5_factor6"
RUNS = (
    (f"{PREFIX}_k5", {}),
    (f"{PREFIX}_int_off_k5", {"interaction": False}),
    (f"{PREFIX}_local_int_off_k5", {"local_interaction": False}),
    (f"{PREFIX}_k1", {"K": 1}),
    (f"{PREFIX}_k3", {"K": 3}),
    (f"{PREFIX}_k8", {"K": 8}),
    (f"{PREFIX}_k12", {"K": 12}),
    (f"{PREFIX}_k16", {"K": 16}),
    (f"{PREFIX}_k24", {"K": 24}),
)


def main() -> None:
    source = yaml.safe_load(SOURCE.read_text())
    scratch = yaml.safe_load(SCRATCH_BASELINE.read_text())
    shared = set(source) & set(scratch)
    allowed = {"outdir", "save_tag", "size", "fine_tune", "lr", "lr_factor"}
    for key in shared - allowed:
        if source[key] != scratch[key]:
            raise ValueError(f"Best fine-tune and small scratch disagree on {key}")
    if not (source["size"] == "lite" and source["fine_tune"]
            and source["lr"] == 5e-5 and source["lr_factor"] == 6.0
            and source["epoch"] == 100 and scratch["size"] == "small"):
        raise ValueError("Source configs differ from the reviewed experiment")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for tag, changes in RUNS:
        config = dict(source)
        config.update(
            size="small",
            outdir=str(DATA_ROOT / "small_finetune_ablation" / tag),
            save_tag=tag,
            resuming=False,
            **changes,
        )
        path = OUTPUT / f"{tag}.yaml"
        contents = yaml.safe_dump(config, sort_keys=False)
        if path.exists() and path.read_text() != contents:
            raise FileExistsError(f"Configuration differs: {path}")
        if not path.exists():
            path.write_text(contents)
        print(path)

    smoke = dict(source)
    smoke_tag = f"smoke_{PREFIX}_k5"
    smoke.update(
        size="small",
        outdir=str(DATA_ROOT / "small_finetune_smoke" / smoke_tag),
        save_tag=smoke_tag,
        resuming=False,
        epoch=1,
        iterations=1,
        val_iterations=1,
    )
    smoke_path = CONFIG_ROOT / "small_finetune_smoke" / f"{smoke_tag}.yaml"
    smoke_path.parent.mkdir(parents=True, exist_ok=True)
    contents = yaml.safe_dump(smoke, sort_keys=False)
    if smoke_path.exists() and smoke_path.read_text() != contents:
        raise FileExistsError(f"Configuration differs: {smoke_path}")
    if not smoke_path.exists():
        smoke_path.write_text(contents)
    print(smoke_path)


if __name__ == "__main__":
    main()
