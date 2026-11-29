#!/bin/bash
# Ch7: pretrain the cross-species SMTs on human FC with the mouse-ortholog gene list (D7.5). Array index ->
#   0 HCP true, 1 HCP spin-null, 2 UKBB true, 3 UKBB spin-null   (null = spun human transcriptome, seed 42)
# Needs data/enigma/gene_lists/mouse_orth_r0.2_gozzi77.txt (written by build_xspecies.py).
# GENE_NORM=srs renormalises the human X per gene across parcels (D7.6) -> checkpoints *_srs[_spin].pt:
#   sbatch --export=ALL,GENE_NORM=srs notebooks/NI_talk/07_cross_species/scripts/train_xspecies_smt.sbatch
# Submit from the repo root:  sbatch notebooks/NI_talk/07_cross_species/scripts/train_xspecies_smt.sbatch
# Resources: gpu_smt_fold profile (SMT skip_cv final <= 20 min, RSS 22-24 GB) with headroom for the 99% train split.
#SBATCH --account=torch_pr_59_tandon_advanced
#SBATCH --job-name=ch7_xspecies_smt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --array=0-3
#SBATCH --requeue
#SBATCH --output=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%A_%a.out
#SBATCH --error=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%A_%a.err

set -euo pipefail
source /scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/sbatch/_torch_env.sh
start_gpu_log

DATASETS=(HCP HCP UKBB UKBB)
NULLS=(none spin none spin)
i=${SLURM_ARRAY_TASK_ID:-0}
DS=${DATASETS[$i]}; NULL=${NULLS[$i]}
S=notebooks/NI_talk/07_cross_species/scripts
GENE_NORM=${GENE_NORM:-none}
SUFFIX=$([ "$GENE_NORM" = none ] && echo "" || echo "_${GENE_NORM}")$([ "$NULL" = none ] && echo "" || echo "_${NULL}")
CKPT=notebooks/NI_talk/07_cross_species/cache/models/${DS}_smt_mouseorth${SUFFIX}.pt
test -s data/enigma/gene_lists/mouse_orth_r0.2_gozzi77.txt || { echo "gene list missing: run build_xspecies.py"; exit 1; }
echo "${DS}, null_model=${NULL}, gene_norm=${GENE_NORM} -> ${CKPT}"
run_main_env "python -m sim.sim_run ${GX2C_REPO}/${S}/xspecies_smt_${DS}.yml --null_model ${NULL} --gene_norm ${GENE_NORM} --save_model ${CKPT} --wandb_tags gene_norm_${GENE_NORM}"
echo "Job complete"
