#!/usr/bin/env python3
"""Create one-batch smoke configs from the queued Belle II experiments."""

from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent
CONFIGS = ROOT / "lr_sweep_configs"
OUTPUT = CONFIGS / "interaction_smoke"
SCRATCH = Path("/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact")
SOURCES = (
    CONFIGS / "followup/belle2_exact_a_small_scratch_lr1e-4_epoch100.yaml",
    CONFIGS / "followup/belle2_exact_a_lite_finetune_lr6e-5_factor5_epoch100.yaml",
    CONFIGS / "interaction_ablation/belle2_exact_a_lite_scratch_int_on_fresh100.yaml",
    CONFIGS / "interaction_ablation/belle2_exact_a_lite_scratch_int_off_fresh100.yaml",
    CONFIGS / "interaction_ablation/belle2_exact_a_small_scratch_int_off_k5.yaml",
    CONFIGS / "interaction_ablation/belle2_exact_a_small_scratch_local_int_off_k5.yaml",
    CONFIGS / "interaction_ablation/belle2_exact_a_small_scratch_k1.yaml",
    CONFIGS / "interaction_ablation/belle2_exact_a_small_scratch_k24.yaml",
)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for source in SOURCES:
        config = yaml.safe_load(source.read_text())
        tag = "smoke_" + source.stem
        config.update(
            outdir=str(SCRATCH / "interaction_smoke" / tag),
            save_tag=tag,
            resuming=False,
            epoch=1,
            iterations=1,
            val_iterations=1,
        )
        target = OUTPUT / f"{tag}.yaml"
        contents = yaml.safe_dump(config, sort_keys=False)
        if target.exists() and target.read_text() != contents:
            raise FileExistsError(target)
        if not target.exists():
            target.write_text(contents)
        print(target)


if __name__ == "__main__":
    main()
