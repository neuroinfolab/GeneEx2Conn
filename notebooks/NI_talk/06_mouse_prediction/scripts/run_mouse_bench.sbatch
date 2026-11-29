#!/bin/bash
# Ch6 production benchmark launcher (submitted by mouse_bench.py; resources and array set there).
# Env: MB_ARGS = run_mouse_bench.py arguments (config + sim_run flags, without --use_folds);
#      FOLDS = space-separated outer folds. Array job: task k runs FOLDS[k]; no array: all FOLDS in one run.
#SBATCH --account=torch_pr_59_tandon_advanced
#SBATCH --job-name=ch6_mouse
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --requeue
#SBATCH --output=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%A_%a.out
#SBATCH --error=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%A_%a.err

set -euo pipefail
source /scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/sbatch/_torch_env.sh
[ -n "${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}" ] && start_gpu_log
read -r -a F <<< "${FOLDS}"
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then USE="${F[$SLURM_ARRAY_TASK_ID]}"; else USE="${FOLDS}"; fi
echo "folds: ${USE}"
run_main_env "python notebooks/NI_talk/06_mouse_prediction/scripts/run_mouse_bench.py ${MB_ARGS} --use_folds ${USE}"
echo "Job complete"
