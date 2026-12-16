#!/bin/bash -l
set -euo pipefail
root=/global/u1/x/xziyao/OmniBelle
work=${1:?Pass the grid directory}
allocation=${2:?Pass the active allocation with a spare node}
node=${3:?Pass its spare node}
[[ $allocation =~ ^[0-9]+$ && $node =~ ^nid[0-9]+$ ]]
state=$work/interactive/continuation
mkdir -p "$state"
batch=$root/train_belle2_optimizer_grid.slurm
launcher=$root/continue_belle2_grid_interactive.sh

if [[ ${4:-} == --watch ]]; then
    ready_job=$5
    best_job=$6
    tasks=("${ready_job}_0" "${ready_job}_2" "${ready_job}_3" "${best_job}_1")
    first=${tasks[0]}
    exec >> "$state/xy-distance-watch.log" 2>&1
    release_xy_fallbacks() {
        local task
        for task in "${tasks[@]}"; do
            if [[ -f $state/$task.ok ]]; then
                if [[ -n $(squeue -h -j "$task" -o '%i' 2>/dev/null) ]]; then
                    scancel "$task" || true
                fi
            elif [[ $(squeue -h -j "$task" -o '%T|%r' 2>/dev/null) == PENDING\|JobHeldUser ]]; then
                scontrol release "$task" || true
            fi
        done
    }
    trap release_xy_fallbacks EXIT
    trap 'exit 1' HUP INT TERM

    (
        echo "$(date -Is) Attaching $first to allocation $allocation on $node"
        export BELLE_GRID_STEP_NODE=$node SLURM_JOB_ID=$allocation
        export SLURM_JOB_NODELIST=$node SLURM_ARRAY_TASK_ID=0 SLURM_CPUS_PER_TASK=8
        bash "$batch" "$work" xy-distance || exit 1
        touch "$state/$first.ok"
        scancel "$first" || true
    ) > "$state/$first.log" 2>&1 &
    attached=$!

    # The existing allocation owner may exit when its original workers finish.
    # Move unfinished XY training onto a fresh allocation using its checkpoint.
    while [[ -n $(squeue -h -j "$allocation" -o '%i' 2>/dev/null) ]]; do
        sleep 15
    done
    wait "$attached" || true
    while (( ${#tasks[@]} )); do
        waiting=()
        selected=()
        for task in "${tasks[@]}"; do
            [[ ! -f $state/$task.ok ]] || continue
            pending=$(squeue -h -j "$task" -o '%T|%r|%E' 2>/dev/null || true)
            if [[ $pending == 'PENDING|JobHeldUser|(null)' ]]; then
                selected+=("$task:xy-distance")
            elif [[ $pending == PENDING\|* ]]; then
                waiting+=("$task")
            fi
        done
        if (( ${#selected[@]} )); then
            count=${#selected[@]}
            echo "$(date -Is) Requesting $count nodes for ${selected[*]}"
            if ! salloc --account=m5392_g --constraint=gpu --qos=interactive \
                --nodes="$count" --gpus-per-node=4 --ntasks="$((4 * count))" \
                --ntasks-per-node=4 --cpus-per-task=8 --time=02:00:00 --immediate=360 \
                --exclude=nid002305,nid200461,nid200429 --job-name=belle2-xy-distance-i \
                bash -l "$launcher" "$work" --allocated "$state" "${selected[@]}"; then
                echo "$(date -Is) Returning unfinished selected tasks to regular"
            fi
            for item in "${selected[@]}"; do
                task=${item%%:*}
                if [[ ! -f $state/$task.ok ]]; then
                    scontrol release "$task" || true
                fi
            done
        fi
        tasks=("${waiting[@]}")
        if (( ${#tasks[@]} )); then
            sleep 15
        fi
    done
    exit 0
fi

exec 9>>"$state/xy-distance-submit.lock"
flock -n 9
jobs=$work/jobs.txt
existing=$(sed -n 's/^xy_distance_ready=//p' "$jobs")
if [[ -n $existing ]]; then
    echo "XY-distance jobs already recorded in $jobs"
    exit 0
fi
[[ $(squeue -h -j "$allocation" -o '%T') == RUNNING ]]
allocated_nodes=$(squeue -h -j "$allocation" -o '%N')
scontrol show hostnames "$allocated_nodes" | grep -Fx "$node"
scratch_scan=$(sed -n 's/^scratch_kscan=//p' "$jobs")
[[ $scratch_scan =~ ^[0-9]+$ ]]

ready_job=$(sbatch --parsable --hold --job-name=belle2-xy-distance \
    --time=02:00:00 --array=0,2,3 "$batch" "$work" xy-distance)
ready_job=${ready_job%%;*}
best_job=$(sbatch --parsable --hold --job-name=belle2-xy-distance-best \
    --time=02:00:00 --array=1 --dependency="afterany:$scratch_scan" "$batch" "$work" xy-distance) ||
    { scontrol release "$ready_job"; exit 1; }
best_job=${best_job%%;*}
printf 'xy_distance_ready=%s\nxy_distance_scratch_best=%s\n' "$ready_job" "$best_job" >> "$jobs"
if ! tmux new-session -d -s "belle2-xy-distance-$ready_job" -c "$root" \
    bash -l "$root/submit_belle2_xy_distance.sh" "$work" "$allocation" "$node" \
    --watch "$ready_job" "$best_job" 9>&-; then
    scontrol release "$ready_job" "$best_job"
    exit 1
fi
printf 'xy_ready=%s xy_scratch_best=%s attached_allocation=%s node=%s\n' \
    "$ready_job" "$best_job" "$allocation" "$node"
