#!/bin/bash
#SBATCH --job-name=belle2-small-ft-lr-plots
#SBATCH --account=m5392
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%j.out
#SBATCH --error=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%j.err

set -euo pipefail
cd /global/u1/x/xziyao/OmniBelle
module load pytorch
export MPLBACKEND=Agg
export OMP_NUM_THREADS=4
configs=/global/u1/x/xziyao/OmniBelle/lr_sweep_configs/small_finetune_lr_sweep
predictions=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/small_finetune_lr_sweep_evaluation
output=/global/u1/x/xziyao/OmniBelle/lr_sweep_plots/small_finetune_lr_sweep
python -u plot_belle2_roc.py --configs "$configs" --predictions "$predictions" --output "$output"
python -u plot_belle2_probabilities.py --configs "$configs" --predictions "$predictions" --output "$output"
python -u plot_belle2_small_finetune_lr_scan.py
