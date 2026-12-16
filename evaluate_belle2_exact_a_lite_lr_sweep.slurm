#!/bin/bash
#SBATCH --job-name=belle2-lr-eval
#SBATCH --account=m5392_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:25:00
#SBATCH --array=0-11%2
#SBATCH --output=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.out
#SBATCH --error=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.err

set -euo pipefail

tags=(
  belle2_exact_a_lite_scratch_lr1e-4
  belle2_exact_a_lite_scratch_lr3e-5
  belle2_exact_a_lite_scratch_lr1e-5
  belle2_exact_a_lite_finetune_lr1e-5_factor1
  belle2_exact_a_lite_finetune_lr1e-5_factor5
  belle2_exact_a_lite_finetune_lr1e-5_factor10
  belle2_exact_a_lite_finetune_lr3e-6_factor1
  belle2_exact_a_lite_finetune_lr3e-6_factor5
  belle2_exact_a_lite_finetune_lr3e-6_factor10
  belle2_exact_a_lite_finetune_lr1e-6_factor1
  belle2_exact_a_lite_finetune_lr1e-6_factor5
  belle2_exact_a_lite_finetune_lr1e-6_factor10
)

tag=${tags[$SLURM_ARRAY_TASK_ID]}
base=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact
checkpoint=${base}/lr_sweep_a_lite/${tag}/best_model_${tag}.pt
output=${base}/lr_sweep_a_lite_evaluation/${tag}
test -f "$checkpoint"
test -f "${base}/omnibelle_preprocessed/test/test.h5"
mkdir -p "$output"

module load python
bash /global/u1/x/xziyao/OmniBelle/run_belle2_omnilearned.sh evaluate \
  /global/u1/x/xziyao/OmniBelle/lr_sweep_configs/evaluate_belle2_exact_a_lite.yaml \
  --checkpoint-path "$checkpoint" --save-tag "$tag" --output_dir "$output"
