#!/bin/bash
# Launch the OmniBelle-local trainer with four Slurm ranks.
set -euo pipefail

if (( $# != 1 )); then
  echo "Usage: $0 /absolute/path/config.yaml" >&2
  exit 2
fi
config=$1
test -f "$config"

omnilearned_root=/global/u1/x/xziyao/OmniLearned
test -d "$omnilearned_root/src/omnilearned"
cd "$omnilearned_root"
module load pytorch
export PYTHONPATH="/global/u1/x/xziyao/OmniBelle:$omnilearned_root/src:${PYTHONPATH:-}"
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
' bash python -u /global/u1/x/xziyao/OmniBelle/belle2_lr100_cli.py train --config "$config"
