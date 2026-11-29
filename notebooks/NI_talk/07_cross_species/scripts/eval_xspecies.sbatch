#!/bin/bash
# Ch7: zero-shot mouse FC from the human-trained SMTs (+ mouse-fit baselines, noise ceiling). GPU needed for flash-attn;
# inference only (77 x 76 mouse pairs, 456 x 455 human pairs per model), a few minutes.
# Submit from the repo root after train_xspecies_smt.sbatch:  sbatch notebooks/NI_talk/07_cross_species/scripts/eval_xspecies.sbatch
#SBATCH --account=torch_pr_59_tandon_advanced
#SBATCH --job-name=ch7_xspecies_eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --requeue
#SBATCH --output=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%j.out
#SBATCH --error=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%j.err

set -euo pipefail
source /scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/sbatch/_torch_env.sh
run_main_env "python notebooks/NI_talk/07_cross_species/scripts/eval_xspecies.py"
echo "Job complete"
