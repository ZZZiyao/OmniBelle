#!/bin/bash -l
set -euo pipefail

root=/global/u1/x/xziyao/OmniBelle
work=${1:?Pass the grid directory}
shift
checkpoint_tag=belle2_exact_a_small_scratch_lr1e-4_epoch100
checkpoint=${work%/*}/model_size_followup/$checkpoint_tag/best_model_$checkpoint_tag.pt

if [[ ${1:-} == --start ]]; then
    shift
    state=$work/interactive/continuation
    mkdir -p "$state"
    tmux new-session -d -s "belle2-${work##*/}" -c "$root" \
        bash -l "$root/continue_belle2_grid_interactive.sh" "$work" "$@"
    exit 0
fi

if [[ ${1:-} == --allocated ]]; then
    shift
    state=$1
    shift
    mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
    [[ $# -ge 1 && $# -le ${#nodes[@]} ]]
    workers=()
    for node in "${nodes[@]}"; do
        (( $# )) || break
        IFS=: read -r task stage <<< "$1"
        shift
        (
            export SLURM_ARRAY_TASK_ID=${task#*_} BELLE_GRID_STEP_NODE=$node
            echo "Allocation $SLURM_JOB_ID, node $node, regular task $task"
            if [[ $stage == validate-grid ]]; then
                mapfile -t tags < "$work/tags.txt"
                name=${tags[SLURM_ARRAY_TASK_ID]}
                checkpoint="$work/runs/$name/best_model_$name.pt"
                stage=validate
            fi
            # Freeze the script so edits cannot affect a running job.
            batch_script=$(<"$root/train_belle2_optimizer_grid.slurm")
            bash -c "$batch_script" train-belle2 "$work" "$stage" "$checkpoint" || exit 1
            touch "$state/$task.ok"
            # Release downstream jobs even if another node or salloc hangs.
            scancel "$task" || true
        ) >> "$state/$task.log" 2>&1 &
        workers+=("$!")
    done
    status=0
    for worker in "${workers[@]}"; do
        wait "$worker" || status=1
    done
    exit "$status"
fi

if [[ ${1:-} == --after ]]; then
    shift
    previous=${1:?Pass the allocation to wait for}
    shift
    [[ $previous =~ ^[0-9]+$ && $# -ge 1 && $# -le 4 ]]
    state=$work/interactive/continuation
    mkdir -p "$state"
    exec >> "$state/after-$previous.log" 2>&1
    tasks=()
    selected=()
    release_waiting_fallbacks() {
        local task
        for task in "${tasks[@]}"; do
            if [[ ! -f $state/$task.ok && $(squeue -h -j "$task" -o '%T|%r') == PENDING\|JobHeldUser ]]; then
                scontrol release "$task" || true
            fi
        done
    }
    trap release_waiting_fallbacks EXIT
    trap 'exit 1' HUP INT TERM
    for task in "$@"; do
        [[ $task =~ ^[0-9]+_[0-9]+$ ]]
        [[ $(squeue -h -j "$task" -o '%T|%r') == PENDING\|JobHeldUser ]]
        tasks+=("$task")
        selected+=("$task:grid")
    done
    echo "$(date -Is) Waiting for allocation $previous before starting ${tasks[*]}"
    while [[ -n $(squeue -h -j "$previous" -o '%i' 2>/dev/null) ]]; do
        sleep 15
    done
    count=${#selected[@]}
    echo "$(date -Is) Requesting $count nodes for ${selected[*]}"
    salloc --account=m5392_g --constraint=gpu --qos=interactive \
        --nodes="$count" --gpus-per-node=4 --ntasks="$((4 * count))" \
        --ntasks-per-node=4 --cpus-per-task=8 --time=02:00:00 \
        --immediate=360 --exclude=nid002305,nid200461,nid200429 --job-name=belle2-lion-upper-i \
        bash -l "$root/continue_belle2_grid_interactive.sh" "$work" --allocated "$state" "${selected[@]}"
    exit 0
fi

if [[ ${1:-} == --move ]]; then
    shift
    previous=${1:?Pass the allocation to replace}
    resume_task=${2:?Pass its regular fallback task}
    resume_tag=${3:?Pass its checkpoint tag}
    shift 3
    [[ $previous =~ ^[0-9]+$ && $resume_task =~ ^[0-9]+_[0-9]+$ && $# -eq 2 ]]
    state=$work/interactive/continuation
    mkdir -p "$state"
    exec >> "$state/move-$previous.log" 2>&1
    selected=()
    release_move_fallbacks() {
        local item task
        for item in "${selected[@]}"; do
            task=${item%%:*}
            if [[ -f $state/$task.ok ]]; then
                scancel "$task" || true
            else
                scontrol release "$task" || true
            fi
        done
    }
    trap release_move_fallbacks EXIT
    trap 'exit 1' HUP INT TERM
    hold_move_fallback() {
        local task=$1 stage=$2
        if [[ $(squeue -h -j "$task" -o '%T|%r') == PENDING\|JobHeldUser ||
              $(squeue -h -j "$task" -o '%T') != PENDING ]]; then
            return 1
        fi
        scontrol hold "$task" || return 1
        selected+=("$task:$stage")
        [[ $(squeue -h -j "$task" -o '%T|%r') == PENDING\|JobHeldUser ]]
    }
    for task in "$@"; do
        [[ $task =~ ^[0-9]+_[0-9]+$ ]]
        hold_move_fallback "$task" grid
    done
    [[ -s $work/runs/$resume_tag/best_model_${resume_tag}_latest.pth ]]
    [[ $(squeue -h -j "$resume_task" -o '%T|%r') == PENDING\|JobHeldUser ]]
    [[ $(squeue -h -j "$previous" -o '%T') == RUNNING ]]
    echo "$(date -Is) Replacing $previous and resuming $resume_task from checkpoint"
    scancel "$previous"

    # The first watcher owns this hold until its old allocation exits.
    for ((attempt=0; attempt<90; attempt++)); do
        status=$(squeue -h -j "$resume_task" -o '%T|%r')
        [[ $status == PENDING\|JobHeldUser ]] || break
        sleep 2
    done
    if [[ $status == PENDING\|* && $status != PENDING\|JobHeldUser ]]; then
        hold_move_fallback "$resume_task" warmup || true
    fi
    count=${#selected[@]}
    echo "$(date -Is) Requesting $count nodes for ${selected[*]}"
    salloc --account=m5392_g --constraint=gpu --qos=interactive \
        --nodes="$count" --gpus-per-node=4 --ntasks="$((4 * count))" \
        --ntasks-per-node=4 --cpus-per-task=8 --time=02:00:00 \
        --immediate=360 --exclude=nid002305,nid200461,nid200429 --job-name=belle2-adam-upper-i \
        bash -l "$root/continue_belle2_grid_interactive.sh" "$work" --allocated "$state" "${selected[@]}"
    exit 0
fi

[[ $# -ge 2 && $1 =~ ^[0-9]+$ && $2 =~ ^[0-9]+$ ]]
previous_first=$1
previous_second=$2
shift 2
four_nodes_first=0
attempt_kind=attempted
if [[ ${1:-} == --four-nodes-first ]]; then
    four_nodes_first=1
    shift
fi
if [[ ${1:-} == --recover ]]; then
    attempt_kind=recovery-attempted
    shift
    (( $# ))
fi
state=$work/interactive/continuation
mkdir -p "$state"
watcher_lock=$state/watcher.lock
if (( $# )); then
    # The general watcher ignores pre-held tasks. Use the shared selection lock
    # to coordinate with it while taking ownership of explicit handoffs.
    watcher_lock=$state/watcher-handoff.lock
fi
if [[ $attempt_kind == recovery-attempted ]]; then
    watcher_lock=$state/watcher-recovery.lock
fi
exec 8>>"$watcher_lock"
flock -w 40 8
exec >> "$state/watcher.log" 2>&1
deadline=$((SECONDS + 36000))

declare -A stages=()
while IFS== read -r key id; do
    case "$key" in
        grid|lion_cosine_high|adam_finetune_retry) stages[$id]=grid ;;
        adam_cosine_high)
            stages[$id]=grid
            tag=scratch_adam_cosine_lr6e-04_f1_w0
            if [[ -s $work/runs/$tag/best_model_$tag.pt && -s $work/runs/$tag/training_$tag.json ]] &&
                python3 -c 'import json,sys; sys.exit(len(json.load(open(sys.argv[1]))["val_loss"]) != 100)' "$work/runs/$tag/training_$tag.json"; then
                stages[$id]=validate-grid
            fi
            ;;
        scratch_lion_reused_validation) stages[$id]=validate ;;
        scratch_warmup|finetune_warmup) stages[$id]=warmup ;;
        scratch_kscan|finetune_kscan) stages[$id]=kscan ;;
        scratch_interaction_both|finetune_interaction_both) stages[$id]=interaction-both ;;
    esac
done < "$work/jobs.txt"
[[ ${#stages[@]} -eq 11 ]]
declare -A handed_over=()
for task in "$@"; do
    [[ $task =~ ^([0-9]+)_[0-9]+$ ]]
    [[ -n ${stages[${BASH_REMATCH[1]}]:-} ]]
    handed_over[$task]=1
done

watch_lane() (
    previous=$1
    selected=()
    cleanup() {
        local item task
        for item in "${selected[@]}"; do
            task=${item%%:*}
            if [[ -f $state/$task.ok ]]; then
                scancel "$task" || true
            else
                scontrol release "$task" || true
            fi
        done
        selected=()
    }
    trap cleanup EXIT
    trap 'exit 1' HUP INT TERM
    echo "$(date -Is) waiting for interactive allocation $previous"
    while (( SECONDS < deadline )); do
        if [[ $previous != 0 && -n $(squeue -h -j "$previous" -o '%i' 2>/dev/null) ]]; then
            sleep 30
            continue
        fi
        previous=0
        exec 9>"$state/selection.lock"
        flock 9
        if ! queue=$(squeue -h -u "$USER" -r -o '%i|%T|%r|%E'); then
            flock -u 9
            sleep 30
            continue
        fi
        remaining=0
        while IFS='|' read -r task status reason dependencies; do
            [[ $task =~ ^([0-9]+)_[0-9]+$ ]] || continue
            stage=${stages[${BASH_REMATCH[1]}]:-}
            [[ -n $stage ]] || continue
            if (( ${#handed_over[@]} )) && [[ -z ${handed_over[$task]:-} ]]; then
                continue
            fi
            remaining=1
            [[ $status == PENDING && $dependencies == '(null)' ]] || continue
            case "$reason" in
                Priority|Resources|None) ;;
                JobHeldUser) [[ -n ${handed_over[$task]:-} ]] || continue ;;
                *) continue ;;
            esac
            if [[ -e $state/$task.ok ]]; then
                scancel "$task" || true
                continue
            fi
            [[ ! -e $state/$task.$stage.$attempt_kind ]] || continue
            [[ $attempt_kind == recovery-attempted || ! -e $state/$task.$stage.recovery-attempted ]] || continue
            if [[ $reason != JobHeldUser ]]; then
                scontrol hold "$task" || continue
            fi
            selected+=("$task:$stage")
            if [[ $(squeue -h -j "$task" -o '%T %r') != 'PENDING JobHeldUser' ]]; then
                scontrol release "$task" || true
                unset 'selected[-1]'
                continue
            fi
            touch "$state/$task.$stage.$attempt_kind"
            (( ${#selected[@]} < 4 )) || break
        done <<< "$queue"
        flock -u 9
        (( remaining )) || break
        if (( ${#selected[@]} == 0 )); then
            sleep 30
            continue
        fi

        count=${#selected[@]}
        if (( four_nodes_first )); then
            count=4
            four_nodes_first=0
        fi
        echo "$(date -Is) requesting $count nodes for ${selected[*]}"
        salloc --account=m5392_g --constraint=gpu --qos=interactive \
            --nodes="$count" --gpus-per-node=4 --ntasks="$((4 * count))" \
            --ntasks-per-node=4 --cpus-per-task=8 --time=02:00:00 \
            --immediate=360 --exclude=nid002305,nid200461,nid200429 --job-name="belle2-next-${selected[0]%%:*}" \
            bash -l "$root/continue_belle2_grid_interactive.sh" "$work" --allocated "$state" "${selected[@]}" \
            || echo "$(date -Is) allocation or task failed, returning unfinished tasks to regular"
        cleanup
    done
)

watch_lane "$previous_first" &
first=$!
watch_lane "$previous_second" &
second=$!
trap 'kill "$first" "$second" 2>/dev/null || true; wait || true' HUP INT TERM
wait "$first"
wait "$second"
