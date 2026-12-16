#!/bin/bash -l
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")" && pwd)
work=${1:?Pass the grid directory}
output=${2:?Pass the test output directory}
runner=$root/belle2_test_grid.py
manifest=$output/manifest.json
config=$root/lr_sweep_configs/evaluate_belle2_exact_a_lite.yaml

module load pytorch
export PYTHONPATH="$root:$work/OmniLearned/src:${PYTHONPATH:-}"
export HDF5_USE_FILE_LOCKING=FALSE NCCL_NET_GDR_LEVEL=PHB OMP_NUM_THREADS=1
export MASTER_PORT=29500

mkdir -p "$output/predictions" "$output/logs"
exec 9>"$output/evaluation.lock"
flock -n 9
if [[ ! -f $manifest ]]; then
    python "$runner" manifest "$work" "$manifest"
fi
mapfile -t entries < <(python "$runner" list "$manifest")
mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
(( ${#entries[@]} && ${#nodes[@]} ))

evaluate_one() {
    local index=$1 name checkpoint temporary
    IFS=$'\t' read -r name checkpoint <<< "${entries[index]}"
    [[ ! -s $output/predictions/$name/test.json ]] || return 0
    temporary=$(mktemp -d "$output/predictions/.$name.XXXXXX") || return
    echo "Evaluating $name on $MASTER_ADDR from $checkpoint"
    srun -l -u --exact --nodes=1 --nodelist="$MASTER_ADDR" --ntasks=4 \
        --gpus-per-task=1 --cpus-per-task=8 --kill-on-bad-exit=1 --cpu-bind=cores --gpu-bind=none \
        bash -c '
            export RANK=$SLURM_PROCID WORLD_RANK=$SLURM_PROCID
            export LOCAL_RANK=$SLURM_LOCALID WORLD_SIZE=$SLURM_NTASKS
            exec "$@"
        ' bash python -u "$runner" evaluate --config "$config" --checkpoint-path "$checkpoint" \
        --save-tag "$name" --output_dir "$temporary/$name" || return
    python "$runner" score "$manifest" "$temporary" "$index" || return
    mv -T -- "$temporary/$name" "$output/predictions/$name" || return
    rmdir -- "$temporary"
}

echo "Allocation $SLURM_JOB_ID: ${#entries[@]} checkpoints on ${#nodes[@]} nodes"
workers=()
for slot in "${!nodes[@]}"; do
    (
        export MASTER_ADDR=${nodes[slot]}
        failed=0
        for ((index=slot; index<${#entries[@]}; index+=${#nodes[@]})); do
            name=${entries[index]%%$'\t'*}
            if ! evaluate_one "$index" >>"$output/logs/$name.log" 2>&1; then
                printf 'Evaluation failed for %s on %s\n' "$name" "$MASTER_ADDR" >&2
                failed=1
            fi
        done
        exit "$failed"
    ) &
    workers+=("$!")
done
status=0
for worker in "${workers[@]}"; do
    wait "$worker" || status=1
done
python "$runner" collect "$manifest" "$output"
exit "$status"
