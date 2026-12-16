#!/bin/bash -l
set -euo pipefail
root=/global/u1/x/xziyao/OmniBelle
work=${1:?Pass the prepared grid directory}
shift

if [[ ${1:-} == --allocated ]]; then
    shift
    mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
    [[ ${#nodes[@]} -eq 4 && $# -eq 4 ]]
    mapfile -t tags < "$work/tags.txt"
    workers=()
    for node in "${nodes[@]}"; do
        index=$1
        shift
        name=${tags[index]}
        (
            export SLURM_ARRAY_TASK_ID=$index BELLE_GRID_STEP_NODE=$node
            echo "Allocation $SLURM_JOB_ID, node $node, configuration $name"
            exec bash "$root/train_belle2_optimizer_grid.slurm" "$work" grid
        ) > >(tee -a "$work/interactive/$name.log") 2>&1 &
        workers+=("$!")
    done
    status=0
    for worker in "${workers[@]}"; do
        wait "$worker" || status=1
    done
    exit "$status"
fi

[[ $# -eq 4 ]]
mapfile -t tags < "$work/tags.txt"
held_tasks=()
held_names=()
finish() {
    local slot task name
    for slot in "${!held_tasks[@]}"; do
        task=${held_tasks[slot]}
        name=${held_names[slot]}
        if [[ -s $work/runs/$name/validation.json ]]; then
            scancel "$task" || true
        else
            scontrol release "$task" || true
        fi
    done
}
trap finish EXIT
mkdir -p "$work/interactive"
for index in "$@"; do
    [[ $index =~ ^(7|8|19|20|21|31|32|33)$ ]]
    name=${tags[index]}
    case "$index" in
        31) key=adam_cosine_high ;;
        32|33) key=lion_cosine_high ;;
        *) key=grid ;;
    esac
    grid=$(sed -n "s/^${key}=//p" "$work/jobs.txt")
    [[ $grid =~ ^[0-9]+$ ]]
    task=${grid}_$index
    [[ $(squeue -h -j "$task" -o '%T') == PENDING ]]
    [[ $(squeue -h -j "$task" -o '%r') != JobHeldUser ]]
    scontrol hold "$task"
    held_tasks+=("$task")
    held_names+=("$name")
    [[ $(squeue -h -j "$task" -o '%T %r') == 'PENDING JobHeldUser' ]]
done

exec_name="belle2-i4-$1"
salloc --account=m5392_g --constraint=gpu --qos=interactive \
    --nodes=4 --gpus-per-node=4 --ntasks=16 --ntasks-per-node=4 \
    --cpus-per-task=8 --time=02:00:00 --immediate=360 --exclude=nid002305 \
    --job-name="$exec_name" \
    bash -l "$root/run_belle2_grid_interactive_nodes.sh" "$work" --allocated "$@"
