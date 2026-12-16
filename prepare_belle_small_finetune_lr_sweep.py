#!/usr/bin/env python3
"""Generate a focused K=5, 100-epoch small fine-tune learning-rate scan."""

from pathlib import Path

import yaml


HERE = Path(__file__).resolve().parent
CONFIGS = HERE / "lr_sweep_configs"
SOURCE = CONFIGS / "small_finetune_ablation/belle2_exact_a_small_finetune_lr5e-5_factor6_k5.yaml"
OUTPUT = CONFIGS / "small_finetune_lr_sweep"
DATA = Path("/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact")
SETTINGS = (
    (1e-5, 1), (1e-5, 2), (1e-5, 3),
    (2e-5, 1), (2e-5, 2), (2e-5, 3),
    (5e-5, 1), (5e-5, 2), (5e-5, 3),
    (1e-4, 1),
)


def label(lr: float) -> str:
    return f"{lr:.0e}".replace("e-0", "e-")


def main() -> None:
    source = yaml.safe_load(SOURCE.read_text())
    expected = {"size": "small", "fine_tune": True, "K": 5, "epoch": 100,
                "iterations": 1000, "val_iterations": 500,
                "interaction": True, "local_interaction": True,
                "lr": 5e-5, "lr_factor": 6.0, "resuming": False}
    for key, value in expected.items():
        if source[key] != value:
            raise ValueError(f"Unexpected source {key}: {source[key]!r}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    tags = []
    for lr, factor in SETTINGS:
        tag = f"belle2_exact_a_small_finetune_k5_lr{label(lr)}_factor{factor}"
        config = dict(source)
        config.update(
            outdir=str(DATA / "small_finetune_lr_sweep" / tag),
            save_tag=tag,
            lr=lr,
            lr_factor=float(factor),
            resuming=False,
        )
        path = OUTPUT / f"{tag}.yaml"
        contents = yaml.safe_dump(config, sort_keys=False)
        if path.exists() and path.read_text() != contents:
            raise FileExistsError(f"Configuration differs: {path}")
        if not path.exists():
            path.write_text(contents)
        tags.append(tag)
        print(f"{tag}: base LR={lr:.1e}, adjusted LR={lr * factor:.1e}")

    manifest = OUTPUT / "tags.txt"
    contents = "\n".join(tags) + "\n"
    if manifest.exists() and manifest.read_text() != contents:
        raise FileExistsError(f"Manifest differs: {manifest}")
    if not manifest.exists():
        manifest.write_text(contents)


if __name__ == "__main__":
    main()
