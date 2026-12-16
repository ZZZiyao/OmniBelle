#!/bin/bash -l
set -euo pipefail

root=/global/u1/x/xziyao/OmniBelle
work=${1:?Pass the prepared grid directory}
first=${2:?Pass the first interactive job ID}
second=${3:?Pass the second interactive job ID}
shift 3
[[ $first =~ ^[0-9]+$ && $second =~ ^[0-9]+$ && $# == 2 ]]
grid=$(sed -n 's/^grid=//p' "$work/jobs.txt")
[[ $grid =~ ^[0-9]+$ ]]
exec 9>"$work/interactive/after-$first-$second.lock"
flock -n 9
echo "Waiting for interactive allocations $first and $second before trying grid slots $*"

deadline=$((SECONDS + 10800))
while :; do
    if active=$(squeue -h -u "$(id -un)" -o '%i'); then
        if ! grep -Fxq -e "$first" -e "$second" <<< "$active"; then
            break
        fi
    fi
    if (( SECONDS >= deadline )); then
        echo "Timed out while waiting for allocations $first and $second" >&2
        exit 1
    fi
    sleep 30
done

pids=()
for index in "$@"; do
    [[ $index =~ ^[0-9]+$ ]]
    task=${grid}_$index
    state=$(squeue -h -j "$task" -o '%T' 2>/dev/null || true)
    if [[ $state == PENDING ]]; then
        echo "Starting interactive request for $task"
        bash -l "$root/run_belle2_grid_interactive.sh" "$work" "$index" 9>&- &
        pids+=("$!")
    else
        echo "Skipping $task (Slurm state: ${state:-not queued})"
    fi
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
exit "$failed"
