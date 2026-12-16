#!/bin/bash
#SBATCH --job-name=belle2-omni-norm
#SBATCH --account=m5392
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/omnibelle-%j.out
#SBATCH --error=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/omnibelle-%j.err
set -euo pipefail

module load python
export PYTHONPATH=/global/u1/x/xziyao/OmniBelle/.local_deps/belle2_top_part_5_70_exact/python_deps:${PYTHONPATH:-}
export OMP_NUM_THREADS=8

BASE=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact
OUT=${BASE}/omnibelle_preprocessed
COMMON=(
  --source-manifest "${BASE}/dataset/file_manifest.json"
  --time-min 5 --time-max 70 --min-hits 17 --max-hits 41
  --max-part 41 --match-pdg-to-filename --chunk-size 2048
  --global-stats "${OUT}/global_standardization.json"
)

for split in train val test; do
  python -u /global/u1/x/xziyao/OmniBelle/preprocess.py "${COMMON[@]}" --split "${split}" \
    -o "${OUT}/${split}/${split}.h5"
done
