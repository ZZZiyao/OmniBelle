#!/bin/bash
#SBATCH --job-name=belle2-best-k-local
#SBATCH --account=m5392_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --array=0-1%2
#SBATCH --output=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.out
#SBATCH --error=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.err

set -euo pipefail
root=/global/u1/x/xziyao/OmniBelle
base=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact
module load python
read -r run tag < <(python -c 'import json,sys; t=json.load(open(sys.argv[1]))[int(sys.argv[2])]; print(int(t["run"]), t["tag"])' "$root/lr_sweep_configs/small_best_k_local_off/selection.json" "$SLURM_ARRAY_TASK_ID")
if [[ $run == 0 ]]; then
  echo "Reusing existing K=5 local-off run: $tag"
  exit 0
fi
config=$root/lr_sweep_configs/small_best_k_local_off/$tag.yaml
test -f "$config"
test -f "$base/omnibelle_preprocessed/train/train.h5"
test -f "$base/omnibelle_preprocessed/val/val.h5"
bash "$root/run_belle2_omnilearned.sh" train "$config"
