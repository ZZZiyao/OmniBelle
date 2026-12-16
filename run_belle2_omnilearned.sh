#!/bin/bash
# Run a Belle II train/evaluate config using the generic OmniLearned package.
set -euo pipefail

if (( $# < 2 )); then
  echo "Usage: $0 train|evaluate /absolute/path/config.yaml [OmniLearned options...]" >&2
  exit 2
fi
mode=$1
config=$2
shift 2
if [[ $mode != train && $mode != evaluate ]]; then
  echo "Mode must be train or evaluate" >&2
  exit 2
fi
test -f "$config"

omnilearned_root=/global/u1/x/xziyao/OmniLearned
test -d "$omnilearned_root/src/omnilearned"
cd "$omnilearned_root"
module load pytorch
export PYTHONPATH="$omnilearned_root/src:${PYTHONPATH:-}"
export HDF5_USE_FILE_LOCKING=FALSE
export NCCL_NET_GDR_LEVEL=PHB
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
export OMP_NUM_THREADS=1

srun -l -u --cpu-bind=cores --gpu-bind=none bash -c '
  export RANK=$SLURM_PROCID
  export WORLD_RANK=$SLURM_PROCID
  export LOCAL_RANK=$SLURM_LOCALID
  export WORLD_SIZE=$SLURM_NTASKS
  exec "$@"
' bash omnilearned "$mode" --config "$config" "$@"
