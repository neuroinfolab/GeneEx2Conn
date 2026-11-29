#!/bin/bash
#SBATCH --account=torch_pr_59_tandon_advanced
#SBATCH --job-name=ch7_transfer
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH --export=ALL,PYTHONUNBUFFERED=1
#SBATCH --output=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%j.out
#SBATCH --error=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%j.err
# Ch7 checkpoint 2b/2c: one transfer / null / ceiling SMT fit (train_transfer.py; submitted by its `submit` mode).
# Env: TT_ARGS = train_transfer.py arguments after the script path (e.g. "fit --src human --tgt mouse --loss mse").
# Submit from the repo root. Each fit is <= 50k ordered pairs x 70 epochs (well under the Ch6 single-fold profile).

set -euo pipefail
source /scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/sbatch/_torch_env.sh
start_gpu_log
echo "train_transfer.py ${TT_ARGS}"
run_main_env "python notebooks/NI_talk/07_cross_species/scripts/train_transfer.py ${TT_ARGS}"
echo "Job complete"
