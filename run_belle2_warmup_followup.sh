#!/bin/bash -l
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")" && pwd)
script=$root/run_belle2_warmup_followup.sh
base=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact
grid=$base/optimizer_grid100_20261212a
work=$base/optimizer_grid150_20261213a
batch=$root/train_belle2_optimizer_grid.slurm
evaluator=$root/evaluate_belle2_optimizer_grid.sh
exclude=nid002305,nid200461,nid200429

case ${1:-} in
    --prepare)
        module load pytorch
        python - "$root" "$grid" "$work" <<'PY'
import sys
from pathlib import Path

import yaml

root, grid, work = map(Path, sys.argv[1:])
k1 = root / "lr_sweep_configs/interaction_ablation/belle2_exact_a_small_scratch_k1.yaml"
k3 = grid / "configs/scratch_lion_cosine_lr2e-04_f1_w5_k3.yaml"
experiments = ((k1, 100, 5), (k1, 150, 0), (k1, 150, 5), (k3, 150, 5))
configs = work / "configs"
configs.mkdir(parents=True, exist_ok=True)
(work / "logs").mkdir(exist_ok=True)
engine = work / "OmniLearned"
if not engine.is_symlink():
    engine.symlink_to(grid / "OmniLearned", target_is_directory=True)
if engine.resolve(strict=True) != (grid / "OmniLearned").resolve(strict=True):
    raise ValueError(f"Unexpected OmniLearned source for {work}: {engine.resolve()}")

tags = []
for template, epochs, warmup in experiments:
    config = yaml.safe_load(template.read_text())
    tag = f"scratch_lion_cosine_lr{config['lr']:.0e}_f1_w{warmup}_k{config['K']}_e{epochs}"
    config.update(epoch=epochs, warmup_epoch=warmup, lr_factor=1.0, save_tag=tag,
                  outdir=str(work / "runs" / tag), resuming=False)
    path = configs / f"{tag}.yaml"
    if path.is_file() and yaml.safe_load(path.read_text()) != config:
        raise ValueError(f"Existing config differs: {path}")
    if not path.is_file():
        path.write_text(yaml.safe_dump(config, sort_keys=False))
    tags.append(tag)
manifest = work / "tags.txt"
if manifest.is_file() and manifest.read_text().splitlines() != tags:
    raise ValueError(f"Existing experiment list differs: {manifest}")
if not manifest.is_file():
    manifest.write_text("\n".join(tags) + "\n")
print("\n".join(tags))
PY
        ;;
    --allocated)
        shift
        mapfile -t tags < "$work/tags.txt"
        mapfile -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
        [[ $# -eq ${#nodes[@]} ]]
        workers=()
        for node in "${nodes[@]}"; do
            index=$1
            shift
            name=${tags[index]}
            (
                export SLURM_ARRAY_TASK_ID=$index BELLE_GRID_STEP_NODE=$node
                printf '\n%s allocation %s, %s, %s\n' "$(date -Is)" "$SLURM_JOB_ID" "$node" "$name"
                bash "$batch" "$work" grid
            ) >> "$work/logs/$name.log" 2>&1 &
            workers+=("$!")
        done
        status=0
        for worker in "${workers[@]}"; do
            wait "$worker" || status=1
        done
        exit "$status"
        ;;
    --supervise)
        exec 9> "$work/supervisor.lock"
        flock -n 9
        exec >> "$work/logs/supervisor.log" 2>&1
        mapfile -t tags < "$work/tags.txt"
        pending=()
        update_pending() {
            pending=()
            for index in "${!tags[@]}"; do
                if [[ ! -s $work/runs/${tags[index]}/validation.json ]]; then
                    pending+=("$index")
                fi
            done
        }

        for attempt in 1 2; do
            update_pending
            (( ${#pending[@]} )) || break
            count=${#pending[@]}
            printf '%s training attempt %s for indices %s\n' "$(date -Is)" "$attempt" "${pending[*]}"
            salloc --account=m5392_g --constraint=gpu --qos=interactive --nodes="$count" \
                --gpus-per-node=4 --ntasks="$((4 * count))" --ntasks-per-node=4 --cpus-per-task=8 \
                --time=02:00:00 --immediate=180 --exclude="$exclude" --job-name=belle2-warmup-i \
                bash -l "$script" --allocated "${pending[@]}" || true
        done

        update_pending
        if (( ${#pending[@]} )); then
            indices=$(IFS=,; printf '%s' "${pending[*]}")
            training=$(sbatch --parsable --array="$indices%4" --time=03:00:00 --exclude="$exclude" \
                --job-name=belle2-warmup-followup "$batch" "$work" grid)
            training=${training%%;*}
            printf '%s queued training fallback %s for indices %s\n' "$(date -Is)" "$training" "$indices"
            dependency=(--dependency="afterok:$training")
        else
            dependency=()
            if salloc --account=m5392_g --constraint=gpu --qos=interactive --nodes=1 \
                --gpus-per-node=4 --ntasks=4 --ntasks-per-node=4 --cpus-per-task=8 \
                --time=00:15:00 --immediate=120 --exclude="$exclude" --job-name=belle2-warmup-test \
                bash -l "$evaluator" "$work" "$work/test_evaluation"; then
                exit 0
            fi
        fi
        printf '%s queued test job ' "$(date -Is)"
        sbatch --parsable "${dependency[@]}" --account=m5392_g --constraint=gpu --qos=regular \
            --nodes=1 --ntasks-per-node=4 --gpus-per-task=1 --cpus-per-task=8 --time=00:25:00 \
            --exclude="$exclude" --job-name=belle2-warmup-test --output="$work/logs/test-%j.log" \
            --wrap="bash -l $evaluator $work $work/test_evaluation"
        ;;
    *)
        echo "Usage: $0 --prepare | --supervise" >&2
        exit 2
        ;;
esac
