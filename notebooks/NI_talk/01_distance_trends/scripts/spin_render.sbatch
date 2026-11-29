#!/bin/bash
# Ch1: full-quality spin-null animations (spin_render.py, vformer_env, PyVista off-screen, CPU only).
# One array task per spin row: rows 0-9 are the ten selected nulls (seeds 1-9, 42), 9999 the worst spin.
# Task 0 also writes the stills for every row. Submit from the repo root:
#   sbatch notebooks/NI_talk/01_distance_trends/scripts/spin_render.sbatch
#   sbatch --export=ALL,EXTRA="--start inflated" ... (any spin_render.py flags)
# Resources: ~400 frames at 1400 x 1100 (~2 GB held in memory), ~0.5 s per frame on 4 cores.
#SBATCH --account=torch_pr_59_tandon_advanced
#SBATCH --partition=cs
#SBATCH --job-name=ch1_spin_render
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --array=0-10
#SBATCH --requeue
#SBATCH --output=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%A_%a.out
#SBATCH --error=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%A_%a.err

set -euo pipefail
REPO_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO_DIR"
module purge
ROWS=(0 1 2 3 4 5 6 7 8 9 9999)
i=${SLURM_ARRAY_TASK_ID:-0}
ARGS="--anim ${ROWS[$i]} ${EXTRA:-}"
[ "$i" -eq 0 ] && ARGS="--stills --rows ${ROWS[*]} $ARGS"
echo "task $i: spin_render.py $ARGS"
bash notebooks/NI_talk/01_distance_trends/scripts/spin_render.sh $ARGS
