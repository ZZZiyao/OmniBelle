#!/bin/bash
#SBATCH --job-name=belle2-lite-ft-6e5
#SBATCH --account=m5392_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:40:00
#SBATCH --output=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%j.out
#SBATCH --error=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%j.err

set -euo pipefail
config=/global/u1/x/xziyao/OmniBelle/lr_sweep_configs/followup/belle2_exact_a_lite_finetune_lr6e-5_factor5_epoch100.yaml
base=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact
test -f "$config"
test -f "${base}/omnibelle_preprocessed/train/train.h5"
test -f "${base}/omnibelle_preprocessed/val/val.h5"
test -f /pscratch/sd/x/xziyao/omnilearned_checkpoints/best_model_pretrain_s.pt
module load python
echo "Job ${SLURM_JOB_ID}: lite finetune, ${SLURM_NTASKS} ranks, ${SLURM_GPUS_PER_TASK:-unknown} GPU per rank"
bash /global/u1/x/xziyao/OmniBelle/run_belle2_omnilearned.sh train "$config"
