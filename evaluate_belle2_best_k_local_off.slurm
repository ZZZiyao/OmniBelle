#!/bin/bash
#SBATCH --job-name=belle2-best-k-eval
#SBATCH --account=m5392_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:25:00
#SBATCH --array=0-1%2
#SBATCH --output=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.out
#SBATCH --error=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/%x-%A_%a.err

set -euo pipefail
root=/global/u1/x/xziyao/OmniBelle
base=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact
module load python
read -r run tag < <(python -c 'import json,sys; t=json.load(open(sys.argv[1]))[int(sys.argv[2])]; print(int(t["run"]), t["tag"])' "$root/lr_sweep_configs/small_best_k_local_off/selection.json" "$SLURM_ARRAY_TASK_ID")
if [[ $run == 0 ]]; then
  echo "Reusing existing K=5 local-off evaluation: $tag"
  exit 0
fi
checkpoint=$base/small_best_k_local_off/$tag/best_model_${tag}.pt
output=$base/small_best_k_local_off_evaluation/$tag
test -f "$checkpoint"
test -f "$base/omnibelle_preprocessed/test/test.h5"
mkdir -p "$output"
bash "$root/run_belle2_omnilearned.sh" evaluate \
  "$root/lr_sweep_configs/evaluate_belle2_exact_a_lite.yaml" \
  --checkpoint-path "$checkpoint" --save-tag "$tag" --output_dir "$output"
