#!/bin/bash
#SBATCH --job-name=belle2-top-5-70
#SBATCH --account=m5392
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/preprocess-%j.out
#SBATCH --error=/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/preprocess-%j.err
set -euo pipefail

module load python
export PYTHONPATH=/global/u1/x/xziyao/OmniBelle/.local_deps/belle2_top_part_5_70_exact/python_deps:${PYTHONPATH:-}
export OMP_NUM_THREADS=8
python -u /global/u1/x/xziyao/OmniBelle/preprocess_top_part_exact.py \
  --source-root /global/cfs/cdirs/m5392/belle2 \
  --output /pscratch/sd/x/xziyao/belle2_top_part_5_70_exact/dataset
