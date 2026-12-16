#!/bin/bash
#SBATCH --job-name=belle2-best-ft-plot
#SBATCH --account=m5392
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH --output=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%j.out
#SBATCH --error=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%j.err

set -euo pipefail
cd /global/u1/x/xziyao/OmniBelle
module load pytorch
base=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact
python -u plot_belle2_roc.py \
  --configs lr_sweep_configs/small_finetune_best_ablation \
  --predictions "$base/small_finetune_best_ablation_evaluation" \
  --output lr_sweep_plots/small_finetune_best_ablation
python -u plot_belle2_probabilities.py \
  --configs lr_sweep_configs/small_finetune_best_ablation \
  --predictions "$base/small_finetune_best_ablation_evaluation" \
  --output lr_sweep_plots/small_finetune_best_ablation
python -u plot_belle2_best_small_finetune_comparison.py
