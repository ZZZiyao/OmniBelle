#!/bin/bash
# Run representative one-batch Belle II configs in one 4-GPU interactive allocation.
set -euo pipefail

test -n "${SLURM_JOB_ID:-}"
module load pytorch
omnilearned_root=/global/u1/x/xziyao/OmniLearned
export PYTHONPATH="$omnilearned_root/src:${PYTHONPATH:-}"
export HDF5_USE_FILE_LOCKING=FALSE
export NCCL_NET_GDR_LEVEL=PHB
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export OMP_NUM_THREADS=1
cd "$omnilearned_root"

configs=(/global/u1/x/xziyao/OmniBelle/lr_sweep_configs/interaction_smoke/smoke_*.yaml)
if (( ${#configs[@]} != 8 )); then
  echo "Expected eight smoke configs" >&2
  exit 2
fi

for i in "${!configs[@]}"; do
  config=${configs[$i]}
  export MASTER_PORT=$((29500 + i))
  echo "SMOKE $((i + 1))/8: ${config##*/}"
  srun -l -u --ntasks=4 --gpus=4 --cpus-per-task=8 --cpu-bind=cores --gpu-bind=none \
    bash -c '
      export RANK=$SLURM_PROCID
      export WORLD_RANK=$SLURM_PROCID
      export LOCAL_RANK=$SLURM_LOCALID
      export WORLD_SIZE=$SLURM_NTASKS
      exec "$@"
    ' bash omnilearned train --config "$config"
done
echo "All eight smoke configs completed"
