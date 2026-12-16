#!/bin/bash -l
set -euo pipefail
root=/global/u1/x/xziyao/OmniBelle
work=${1:?Pass the grid directory}
previous=${2:?Pass the single-node XY-only allocation}
[[ $previous =~ ^[0-9]+$ ]]
state=$work/interactive/continuation
manifest=$work/jobs.txt
original=$(sed -n 's/^xy_distance_scratch_best=//p' "$manifest")
[[ $original =~ ^[0-9]+$ ]]
original_task=${original}_1
tag=scratch_lion_cosine_lr2e-04_f1_w5_k3_xy_distance

if [[ ${3:-} == --dispatch ]]; then
    array=$4
    [[ $array =~ ^[0-9]+$ ]]
    exec >> "$state/xy-switches-$array.log" 2>&1
    tasks=("${array}_4" "${array}_5" "${array}_6")
    release_switch_fallbacks() {
        local task
        for task in "${tasks[@]}"; do
            if [[ ! -e $state/$task.ok ]] &&
                [[ $(squeue -h -j "$task" -o '%T|%r' 2>/dev/null) == 'PENDING|JobHeldUser' ]]; then
                scontrol release "$task" || true
            fi
        done
    }
    trap release_switch_fallbacks EXIT
    trap 'exit 1' HUP INT TERM
    for task in "${tasks[@]}"; do
        [[ $(squeue -h -j "$task" -o '%T|%r') == 'PENDING|JobHeldUser' ]]
    done
    if [[ $(squeue -h -j "$previous" -o '%T|%D') == 'RUNNING|1' ]]; then
        [[ -s "$work/runs/$tag/best_model_${tag}_latest.pth" ]]
        [[ $(squeue -h -j "$original_task" -o '%T|%r') == 'PENDING|JobHeldUser' ]]
        grep -F "Allocation $previous," "$state/$original_task.log"
        echo "$(date -Is) Moving existing XY-only control from allocation $previous"
        scancel "$previous"
        # Its original supervisor releases the fallback after the allocation exits.
        for ((attempt=0; attempt<75; attempt++)); do
            old_state=$(squeue -h -j "$original_task" -o '%T|%r' 2>/dev/null || true)
            [[ $old_state == 'PENDING|JobHeldUser' ]] || break
            sleep 2
        done
        if [[ $old_state == PENDING\|* && $old_state != 'PENDING|JobHeldUser' ]] &&
            scontrol hold "$original_task"; then
            tasks+=("$original_task")
        fi
    fi
    selected=()
    for task in "${tasks[@]}"; do
        selected+=("$task:xy-distance")
    done
    count=${#selected[@]}
    echo "$(date -Is) Requesting $count nodes for ${tasks[*]}"
    salloc --account=m5392_g --constraint=gpu --qos=interactive \
        --nodes="$count" --gpus-per-node=4 --ntasks="$((4 * count))" \
        --ntasks-per-node=4 --cpus-per-task=8 --time=02:00:00 --immediate=360 \
        --exclude=nid002305,nid200461,nid200429 --job-name=belle2-xy-switches-i \
        bash -l "$root/continue_belle2_grid_interactive.sh" "$work" --allocated "$state" "${selected[@]}"
    exit 0
fi

exec 9>>"$state/xy-switches-submit.lock"
flock -n 9
existing=$(sed -n 's/^xy_distance_switches=//p' "$manifest")
if [[ -n $existing ]]; then
    printf 'xy_distance_switches=%s\n' "$existing"
    exit 0
fi
array=$(sbatch --parsable --hold --job-name=belle2-xy-switches --time=02:00:00 \
    --array=4-6 --exclude=nid002305,nid200461,nid200429 \
    "$root/train_belle2_optimizer_grid.slurm" "$work" xy-distance)
array=${array%%;*}
printf 'xy_distance_switches=%s\n' "$array" >> "$manifest"
if ! tmux new-session -d -s "belle2-xy-switches-$array" -c "$root" \
    bash -l "$root/submit_belle2_xy_switches.sh" "$work" "$previous" --dispatch "$array" 9>&-; then
    scontrol release "$array"
    exit 1
fi
printf 'xy_distance_switches=%s indices=4-6\n' "$array"
