#!/bin/bash -l
set -euo pipefail
root=/global/u1/x/xziyao/OmniBelle
source_repo=/global/u1/x/xziyao/OmniLearned
base=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact
work=${2:?Specify a new absolute grid directory under $base}
case "$work" in
    "$base"/optimizer_grid40_*) epochs=40; walltime=01:00:00 ;;
    "$base"/optimizer_grid60_*) epochs=60; walltime=01:15:00 ;;
    "$base"/optimizer_grid80_*) epochs=80; walltime=01:40:00 ;;
    "$base"/optimizer_grid100_*) epochs=100; walltime=02:00:00 ;;
    *) echo "Unexpected grid directory: $work" >&2; exit 2 ;;
esac

case ${1:-} in
    prepare)
        module load pytorch
        test -r "$base/omnibelle_preprocessed/train/train.h5"
        test -r "$base/omnibelle_preprocessed/val/val.h5"
        test -r /pscratch/sd/x/xziyao/omnilearned_checkpoints/best_model_pretrain_s.pt
        mkdir -p "$work/OmniLearned"
        git -C "$source_repo" archive c526691 src | tar -x -C "$work/OmniLearned"
        git -C "$source_repo" rev-parse c526691 > "$work/OmniLearned.commit"
        printf "version = '0+g%s'\n" "$(cut -c1-7 "$work/OmniLearned.commit")" \
            > "$work/OmniLearned/src/omnilearned/_version.py"
        export PYTHONPATH="$root:$work/OmniLearned/src${PYTHONPATH:+:$PYTHONPATH}"
        if [[ ! -s $work/tags.txt ]]; then
            python "$root/belle2_optimizer_grid.py" prepare "$work" --epochs "$epochs"
        fi
        python "$root/belle2_lr100_cli.py" train --help > "$work/train_help.txt"
        python "$root/belle2_validation_cli.py" evaluate --help > "$work/validate_help.txt"
        python - "$work" "$epochs" <<'PY'
import sys
from pathlib import Path
import numpy as np
import torch
import yaml
from pytorch_optimizer import Ranger21
from belle2_optimizer_grid import make_native_ranger

work = Path(sys.argv[1])
epochs = int(sys.argv[2])
tags = (work / "tags.txt").read_text().splitlines()
train_help = (work / "train_help.txt").read_text()
assert "hit-features" in train_help or "hit_features" in train_help
assert len(set(tags)) == len(tags) == 31
assert all(yaml.safe_load((work / "configs" / f"{tag}.yaml").read_text())["epoch"] == epochs
           for tag in tags)
a, b = (torch.nn.Parameter(torch.full((4,), float(i))) for i in (1, 2))
opt = make_native_ranger(Ranger21, [{"params": [a], "lr": 1e-5},
                                    {"params": [b], "lr": 3e-5}], 40)
rates = []
for _ in range(40):
    opt.zero_grad()
    (a.square().sum() + b.square().sum()).backward()
    opt.step()
    rates.append(opt.applied_lrs[:])
rates = np.array(rates)
np.testing.assert_allclose(rates[:, 1], 3 * rates[:, 0], rtol=1e-6)
assert rates[0, 0] < rates[:, 0].max() and 0 < rates[-1, 0] < rates[:, 0].max()
np.savetxt(work / "ranger_cpu_lr_check.csv", rates, delimiter=",",
           header="backbone_lr,new_layers_lr", comments="")
print("Validated grid, CLI imports and Ranger21 group LR behavior")
PY
        ;;
    submit)
        test -s "$work/ranger_cpu_lr_check.csv"
        jobs=$work/jobs.txt
        grid=$(sed -n 's/^grid=//p' "$jobs" 2>/dev/null || true)
        if [[ -z $grid ]]; then
            dependency=()
            if [[ -n ${3:-} ]]; then
                dependency=(--dependency="afterany:$3")
            fi
            grid=$(sbatch --parsable --job-name="belle2-opt$epochs" \
                --time="$walltime" --array=0-30%40 "${dependency[@]}" \
                "$root/train_belle2_optimizer_grid.slurm" "$work" grid)
            grid=${grid%%;*}
            printf 'grid=%s\n' "$grid" >> "$jobs"
        fi
        warmup=$(sed -n 's/^warmup=//p' "$jobs")
        if [[ -z $warmup ]]; then
            warmup=$(sbatch --parsable --job-name="belle2-opt$epochs-warmup" \
                --time="$walltime" \
                --dependency="afterany:$grid" --array=0-1%2 \
                "$root/train_belle2_optimizer_grid.slurm" "$work" warmup)
            warmup=${warmup%%;*}
            printf 'warmup=%s\n' "$warmup" >> "$jobs"
        fi
        cat "$jobs"
        ;;
    extend-scratch-adam)
        jobs=$work/jobs.txt
        grid=$(sed -n 's/^grid=//p' "$jobs")
        warmup=$(sed -n 's/^warmup=//p' "$jobs")
        [[ $epochs == 100 && $grid =~ ^[0-9]+$ && $warmup =~ ^[0-9]+$ ]]
        task=${grid}_9
        [[ $(squeue -h -j "$task" -o '%r') == JobHeldUser ]]
        module load pytorch
        index=$(python "$root/belle2_optimizer_grid.py" extend-scratch-adam "$work" 9)
        cosine=$(sed -n 's/^adam_cosine_high=//p' "$jobs")
        if [[ -z $cosine ]]; then
            cosine=$(sbatch --parsable --job-name="belle2-opt100-adam-high" \
                --time="$walltime" --array="$index" \
                "$root/train_belle2_optimizer_grid.slurm" "$work" grid)
            cosine=${cosine%%;*}
            printf 'adam_cosine_high=%s\n' "$cosine" >> "$jobs"
        fi
        scontrol update JobId="$warmup" Dependency="afterany:$grid:$cosine"
        scontrol release "$task"
        printf 'onecycle=%s\ncosine=%s\nwarmup=%s\n' "$task" "$cosine" "$warmup"
        ;;
    extend-adam-upper)
        [[ $epochs == 100 ]]
        jobs=$work/jobs.txt
        exec 9>"$work/adam-upper.lock"
        flock -x 9
        existing=$(sed -n 's/^adam_cosine_upper=//p' "$jobs")
        if [[ -n $existing ]]; then
            printf 'adam_cosine_upper=%s\n' "$existing"
            exit 0
        fi
        module load pytorch
        indices=$(python "$root/belle2_optimizer_grid.py" extend-adam-upper "$work")
        job=$(sbatch --parsable --job-name=belle2-adam-upper \
            --time="$walltime" --array="$indices" --exclude=nid002305,nid200461,nid200429 \
            "$root/train_belle2_optimizer_grid.slurm" "$work" grid)
        job=${job%%;*}
        printf 'adam_cosine_upper=%s\n' "$job" >> "$jobs"
        printf 'adam_cosine_upper=%s indices=%s\n' "$job" "$indices"
        ;;
    extend-lion-upper)
        [[ $epochs == 100 && ${3:-} =~ ^[0-9]+$ ]]
        jobs=$work/jobs.txt
        exec 9>"$work/lion-upper.lock"
        flock -x 9
        existing=$(sed -n 's/^lion_cosine_upper=//p' "$jobs")
        if [[ -n $existing ]]; then
            printf 'lion_cosine_upper=%s\n' "$existing"
            exit 0
        fi
        module load pytorch
        indices=$(python "$root/belle2_optimizer_grid.py" extend-lion-upper "$work")
        [[ $indices =~ ^[0-9]+-[0-9]+$ ]]
        job=$(sbatch --parsable --hold --job-name=belle2-lion-upper \
            --time="$walltime" --array="$indices" --exclude=nid002305,nid200461,nid200429 \
            "$root/train_belle2_optimizer_grid.slurm" "$work" grid)
        job=${job%%;*}
        printf 'lion_cosine_upper=%s\n' "$job" >> "$jobs"
        if ! tmux new-session -d -s "belle2-lion-upper-$job" -c "$root" \
            bash -l "$root/continue_belle2_grid_interactive.sh" "$work" --after "$3" \
            "${job}_${indices%-*}" "${job}_${indices#*-}" 9>&-; then
            scontrol release "$job"
            exit 1
        fi
        printf 'lion_cosine_upper=%s indices=%s after_allocation=%s\n' "$job" "$indices" "$3"
        ;;
    extend-scratch-lion)
        jobs=$work/jobs.txt
        grid=$(sed -n 's/^grid=//p' "$jobs")
        warmup=$(sed -n 's/^warmup=//p' "$jobs")
        kscan=$(sed -n 's/^kscan_reduced=//p' "$jobs")
        [[ $epochs == 100 && $grid =~ ^[0-9]+$ && $warmup =~ ^[0-9]+$ && $kscan =~ ^[0-9]+$ ]]
        module load pytorch
        indices=$(python "$root/belle2_optimizer_grid.py" extend-scratch-lion "$work")
        lion=$(sed -n 's/^lion_cosine_high=//p' "$jobs")
        if [[ -z $lion ]]; then
            lion=$(sbatch --parsable --job-name="belle2-opt100-lion-high" \
                --time="$walltime" --array="$indices" \
                "$root/train_belle2_optimizer_grid.slurm" "$work" grid)
            lion=${lion%%;*}
            printf 'lion_cosine_high=%s\n' "$lion" >> "$jobs"
        fi
        scontrol update JobId="$kscan" Dependency="afterany:$grid:$warmup:$lion"
        printf 'lion=%s\nkscan=%s\n' "$lion" "$kscan"
        ;;
    reuse-lion-scratch)
        jobs=$work/jobs.txt
        grid=$(sed -n 's/^grid=//p' "$jobs")
        kscan=$(sed -n 's/^scratch_kscan=//p' "$jobs")
        [[ $epochs == 100 && $grid =~ ^[0-9]+$ && $kscan =~ ^[0-9]+$ ]]
        old=${grid}_18
        name=$(sed -n '19p' "$work/tags.txt")
        [[ $name == scratch_lion_cosine_lr1e-04_f1_w0 ]]
        historical=belle2_exact_a_small_scratch_lr1e-4_epoch100
        checkpoint="$base/model_size_followup/$historical/best_model_$historical.pt"
        test -r "$checkpoint"
        eval_job=$(sed -n 's/^scratch_lion_reused_validation=//p' "$jobs")
        if [[ -z $eval_job ]]; then
            [[ $(squeue -h -j "$old" -o '%T') == PENDING ]]
            scontrol hold "$old"
            trap 'scontrol release "$old" || true' EXIT
            [[ $(squeue -h -j "$old" -o '%r') == JobHeldUser ]]
            eval_job=$(sbatch --parsable --job-name=belle2-lion-scratch-val \
                --time=00:20:00 --array=18 \
                "$root/train_belle2_optimizer_grid.slurm" "$work" validate "$checkpoint")
            eval_job=${eval_job%%;*}
            printf 'scratch_lion_reused_validation=%s\n' "$eval_job" >> "$jobs"
        fi
        dependency=$(squeue -h -j "$kscan" -o '%E')
        dependency=${dependency//\(unfulfilled\)/}
        if [[ $dependency == '(null)' || -z $dependency ]]; then
            dependency=afterany:$eval_job
        elif [[ $dependency != *"$eval_job"* ]]; then
            dependency="$dependency,afterany:$eval_job"
        fi
        scontrol update JobId="$kscan" Dependency="$dependency"
        scancel "$old"
        trap - EXIT
        printf 'scratch_lion_validation=%s\nscratch_kscan=%s\n' "$eval_job" "$kscan"
        ;;
    drop-onecycle)
        grid=$(sed -n 's/^grid=//p' "$work/jobs.txt")
        [[ $grid =~ ^[0-9]+$ ]]
        mapfile -t tags < "$work/tags.txt"
        tasks=()
        exclude="$work/excluded_tags.txt"
        staged="$exclude.tmp"
        {
            if [[ -f $exclude ]]; then
                cat "$exclude"
            fi
            for index in "${!tags[@]}"; do
                [[ ${tags[index]} == *_adam_onecycle_* ]] || continue
                tasks+=("${grid}_$index")
                printf '%s\n' "${tags[index]}"
            done
        } > "$staged"
        [[ ${#tasks[@]} == 9 ]]
        sort -u "$staged" -o "$staged"
        mv "$staged" "$exclude"
        scancel "${tasks[@]}"
        printf 'Cancelled one-cycle task %s\n' "${tasks[@]}"
        ;;
    retry-adam-node-failure)
        jobs=$work/jobs.txt
        warmup=$(sed -n 's/^finetune_warmup=//p' "$jobs")
        [[ $epochs == 100 && $warmup =~ ^[0-9]+$ ]]
        [[ $(squeue -h -j "$warmup" -o '%T') == PENDING ]]
        retry=$(sed -n 's/^adam_finetune_retry=//p' "$jobs")
        if [[ -z $retry ]]; then
            retry=$(sbatch --parsable --job-name=belle2-adam-ft-retry \
                --time=02:00:00 --exclude=nid002305 --array=5 \
                "$root/train_belle2_optimizer_grid.slurm" "$work" grid)
            retry=${retry%%;*}
            printf 'adam_finetune_retry=%s\n' "$retry" >> "$jobs"
        fi
        dependency=$(squeue -h -j "$warmup" -o '%E')
        dependency=${dependency//\(unfulfilled\)/}
        if [[ $dependency == '(null)' || -z $dependency ]]; then
            dependency=afterany:$retry
        elif [[ :$dependency: != *":$retry:"* && $dependency != *"$retry"* ]]; then
            dependency="$dependency,afterany:$retry"
        fi
        scontrol update JobId="$warmup" Dependency="$dependency"
        printf 'adam_finetune_retry=%s\nfinetune_warmup=%s\n' "$retry" "$warmup"
        ;;
    followups)
        jobs=$work/jobs.txt
        grid=$(sed -n 's/^grid=//p' "$jobs")
        warmup=$(sed -n 's/^warmup=//p' "$jobs")
        [[ $grid =~ ^[0-9]+$ && $warmup =~ ^[0-9]+$ ]]
        kscan=$(sed -n 's/^kscan_reduced=//p' "$jobs")
        if [[ -z $kscan ]]; then
            predecessors=$grid:$warmup
            if [[ -n ${3:-} ]]; then
                predecessors=$predecessors:$3
            fi
            kscan=$(sbatch --parsable --job-name="belle2-opt$epochs-kscan" \
                --time="$walltime" --dependency="afterany:$predecessors" --array=0-9 \
                "$root/train_belle2_optimizer_grid.slurm" "$work" kscan)
            kscan=${kscan%%;*}
            printf 'kscan_reduced=%s\n' "$kscan" >> "$jobs"
        fi
        interaction=$(sed -n 's/^interaction_reduced=//p' "$jobs")
        if [[ -z $interaction ]]; then
            interaction=$(sbatch --parsable --job-name="belle2-opt$epochs-interaction" \
                --time="$walltime" --dependency="afterany:$kscan" --array=0-3 \
                "$root/train_belle2_optimizer_grid.slurm" "$work" interaction)
            interaction=${interaction%%;*}
            printf 'interaction_reduced=%s\n' "$interaction" >> "$jobs"
        fi
        cat "$jobs"
        ;;
    split-followups)
        jobs=$work/jobs.txt
        read_job() {
            sed -n "s/^$1=//p" "$jobs"
        }
        grid=$(read_job grid)
        adam_high=$(read_job adam_cosine_high)
        lion_high=$(read_job lion_cosine_high)
        old_warmup=$(read_job warmup)
        old_kscan=$(read_job kscan_reduced)
        old_interaction=$(read_job interaction_reduced)
        for id in "$grid" "$adam_high" "$lion_high" "$old_warmup" "$old_kscan" "$old_interaction"; do
            [[ $id =~ ^[0-9]+$ ]]
        done
        mapfile -t tags < "$work/tags.txt"
        [[ ${#tags[@]} == 34 ]]
        [[ ${tags[31]} == scratch_adam_cosine_* && ${tags[32]} == scratch_lion_cosine_* && ${tags[33]} == scratch_lion_cosine_* ]]

        submit_stage() {
            local route=$1 stage=$2 indices=$3 predecessors=$4 key id
            key=${route}_${stage}
            id=$(read_job "$key")
            if [[ -z $id ]]; then
                id=$(sbatch --parsable --job-name="belle2-$route-$stage" \
                    --time="$walltime" --dependency="afterany:$predecessors" --array="$indices" \
                    "$root/train_belle2_optimizer_grid.slurm" "$work" "$stage")
                id=${id%%;*}
                printf '%s=%s\n' "$key" "$id" >> "$jobs"
            fi
            printf '%s\n' "$id"
        }

        routes=(scratch finetune)
        for lane in 0 1; do
            route=${routes[lane]}
            # An old warmup dependency prevents duplicate work while replacing
            # the queued common arrays. Completed validation records need no wait.
            warmup_refs=$old_warmup
            kscan_refs=$old_kscan:$old_interaction
            for index in "${!tags[@]}"; do
                name=${tags[index]}
                [[ $name == "${route}_"* ]] || continue
                [[ ! -s $work/runs/$name/validation.json ]] || continue
                if (( index < 31 )); then
                    ref=${grid}_$index
                elif (( index == 31 )); then
                    ref=${adam_high}_$index
                else
                    ref=${lion_high}_$index
                fi
                kscan_refs=$kscan_refs:$ref
                if [[ $name == "${route}_adam_cosine_"* ]]; then
                    warmup_refs=$warmup_refs:$ref
                fi
            done
            krange="$((lane * 5))-$((lane * 5 + 4))"
            irange="$((lane * 2))-$((lane * 2 + 1))"
            if [[ ${3:-} == plan ]]; then
                printf '%s warmup [%s] waits for %s; K [%s] waits for %s plus its own warmup; interaction [%s] waits for its own K\n' \
                    "$route" "$lane" "$warmup_refs" "$krange" "$kscan_refs" "$irange"
                continue
            fi
            new_warmup=$(submit_stage "$route" warmup "$lane" "$warmup_refs")
            new_kscan=$(submit_stage "$route" kscan "$krange" "$kscan_refs:$new_warmup")
            new_interaction=$(submit_stage "$route" interaction "$irange" "$new_kscan")
            printf '%s warmup=%s kscan=%s interaction=%s\n' \
                "$route" "$new_warmup" "$new_kscan" "$new_interaction"
        done
        ;;
    interaction-both)
        jobs=$work/jobs.txt
        old_jobs=()
        new_jobs=()
        rollback() {
            if (( ${#new_jobs[@]} )); then
                scancel "${new_jobs[@]}" || true
            fi
        }
        trap rollback EXIT
        for route in scratch finetune; do
            old=$(sed -n "s/^${route}_interaction=//p" "$jobs")
            kscan=$(sed -n "s/^${route}_kscan=//p" "$jobs")
            [[ $old =~ ^[0-9]+$ && $kscan =~ ^[0-9]+$ ]]
            [[ $(squeue -h -j "$old" -o '%T') == PENDING ]]
            old_jobs+=("$old")
            indices=0-3
            if [[ $route == finetune ]]; then
                indices=4-7
            fi
            replacement=$(sbatch --parsable --hold --job-name="belle2-$route-interaction-both" \
                --time="$walltime" --dependency="afterany:$kscan" --array="$indices" \
                "$root/train_belle2_optimizer_grid.slurm" "$work" interaction-both)
            new_jobs+=("${replacement%%;*}")
        done
        scancel "${old_jobs[@]}"
        trap - EXIT
        printf 'scratch_interaction_both=%s\nfinetune_interaction_both=%s\n' "${new_jobs[@]}" >> "$jobs"
        for replacement in "${new_jobs[@]}"; do
            scontrol release "$replacement"
        done
        printf 'Interaction arrays %s\n' "${new_jobs[@]}"
        ;;
    parallel-k5-interaction)
        jobs=$work/jobs.txt
        for route in scratch finetune; do
            interaction=$(sed -n "s/^${route}_interaction_both=//p" "$jobs")
            kscan=$(sed -n "s/^${route}_kscan=//p" "$jobs")
            [[ $interaction =~ ^[0-9]+$ && $kscan =~ ^[0-9]+$ ]]
            first=0
            if [[ $route == finetune ]]; then
                first=5
            fi
            dependency=$(squeue -h -j "${kscan}_$first" -o '%E')
            if [[ $dependency == '(null)' ]]; then
                dependency=
            else
                dependency=${dependency//\(unfulfilled\)/}
                [[ $dependency == afterany:* ]]
            fi
            if [[ $route == finetune ]]; then
                first=4
            fi
            for index in "$((first + 2))" "$((first + 3))"; do
                task=${interaction}_$index
                [[ $(squeue -h -j "$task" -o '%T') == PENDING ]]
                scontrol update JobId="$task" Dependency="$dependency"
            done
        done
        ;;
    *)
        echo "Usage: bash -l $0 prepare|submit|extend-scratch-adam|extend-adam-upper|extend-lion-upper|extend-scratch-lion|drop-onecycle|retry-adam-node-failure|followups|split-followups|interaction-both|parallel-k5-interaction <work-directory>" >&2
        exit 2
        ;;
esac
