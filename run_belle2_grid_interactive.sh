#!/bin/bash -l
set -euo pipefail

root=/global/u1/x/xziyao/OmniBelle
work=${1:?Pass the prepared grid directory}
index=${2:?Pass the array task index}
[[ $index =~ ^[0-9]+$ ]]
mapfile -t tags < "$work/tags.txt"
name=${tags[index]}
if [[ -f $work/excluded_tags.txt ]] && grep -Fxq "$name" "$work/excluded_tags.txt"; then
    echo "Excluded grid configuration: $name" >&2
    exit 1
fi
if [[ $index -le 30 ]]; then
    grid=$(sed -n 's/^grid=//p' "$work/jobs.txt")
elif [[ $index =~ ^(32|33)$ && $name == scratch_lion_cosine_lr2e-04_f1_w[05] ]]; then
    grid=$(sed -n 's/^lion_cosine_high=//p' "$work/jobs.txt")
else
    echo "Unknown grid array for $name" >&2
    exit 1
fi
[[ $grid =~ ^[0-9]+$ ]]
task=${grid}_$index
record=$work/runs/$name/validation.json
logdir=$work/interactive
mkdir -p "$logdir"

if [[ $(squeue -h -j "$task" -o '%T') != PENDING || -e $work/runs/$name ]]; then
    echo "Task $task is not a fresh pending job" >&2
    exit 1
fi
scontrol hold "$task"
finish() {
    if [[ -s $record ]]; then
        scancel "$task"
        echo "Completed $name interactively; retired regular task $task"
    else
        scontrol release "$task"
        echo "Released regular task $task after the interactive attempt" >&2
    fi
}
trap finish EXIT
[[ $(squeue -h -j "$task" -o '%r') == JobHeldUser ]]
echo "Requesting interactive allocation for $name (regular task $task)"

salloc --account=m5392_g --constraint=gpu --qos=interactive \
    --nodes=1 --gpus=4 --ntasks=4 --ntasks-per-node=4 --cpus-per-task=8 \
    --time=02:00:00 --immediate=360 --job-name="belle2-i-$index" \
    bash -lc '
        export SLURM_ARRAY_TASK_ID=$3
        echo "Interactive allocation $SLURM_JOB_ID started for task $3"
        exec bash "$1/train_belle2_optimizer_grid.slurm" "$2" grid
    ' bash "$root" "$work" "$index" > >(tee -a "$logdir/$name.log") 2>&1
test -s "$record"
