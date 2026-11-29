#!/bin/bash
# Ch6: pull Allen ISH unionized at the 81 Gozzi ROIs for the mouse orthologs of the human 0.2 genes (network-bound, CPU).
# Resumable: --requeue reruns skip genes already cached.
# Submit from the repo root:  sbatch notebooks/NI_talk/07_cross_species/scripts/pull_mouse_ish.sbatch
#SBATCH --account=torch_pr_59_tandon_advanced
#SBATCH --job-name=ch6_pull_ish
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%j.out
#SBATCH --error=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%j.err

set -euo pipefail
source /scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/sbatch/_torch_env.sh
run_main_env "python notebooks/NI_talk/07_cross_species/scripts/pull_mouse_ish.py --workers 6"
echo "Job complete"
