#!/bin/bash
# Ch1: null_curves.py over the CGE space x bin width x bin range grid (main_env, CPU, ~3 min per task).
# Grid: space {raw, full, pca95} x bin {2.5, 5 mm} x range {p99 (Ch1 shared bins), max distance (generate_null_spins)}.
# Default array = the 7 cells not cached yet; pass --array=0-11 to redo all. Then: null_curve_check.py (login, seconds).
#   sbatch notebooks/NI_talk/01_distance_trends/scripts/null_curves.sbatch
#SBATCH --account=torch_pr_59_tandon_advanced
#SBATCH --partition=cs
#SBATCH --job-name=ch1_null_curves
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --array=2,3,6,7,8,10,11
#SBATCH --requeue
#SBATCH --output=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%A_%a.out
#SBATCH --error=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%A_%a.err

set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_DIR"
module purge
#        0                 1                 2               3
CELLS=("raw 2.5 p99"     "raw 5 max"       "raw 5 p99"     "raw 2.5 max"
       "full 2.5 p99"    "full 5 max"      "full 5 p99"    "full 2.5 max"
       "pca95 5 max"     "pca95 2.5 p99"   "pca95 5 p99"   "pca95 2.5 max")
read -r SPACE BIN RANGE <<< "${CELLS[${SLURM_ARRAY_TASK_ID:-0}]}"
ARGS="--space ${SPACE} --bin-mm ${BIN}"
[ "${RANGE}" = max ] && ARGS="${ARGS} --archive-bins"
echo "null_curves.py ${ARGS}"
singularity exec --overlay /scratch/asr655/envs/main_env/overlay-50G-10M.ext3:ro \
  /share/apps/images/cuda12.3.2-cudnn9.0.0-ubuntu-22.04.4.sif \
  bash -c "source /ext3/env.sh && export PYTHONNOUSERSITE=1 MPLBACKEND=Agg && python notebooks/NI_talk/01_distance_trends/scripts/null_curves.py ${ARGS}"
