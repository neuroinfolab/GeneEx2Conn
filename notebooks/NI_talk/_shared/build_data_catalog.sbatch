#!/bin/bash
# NI talk: every step that writes derived data into the data catalog GeneEx2Conn_data/ (one array task each, CPU).
# The agent cannot write there (project deny on GeneEx2Conn_data/**), so the user submits this, from the repo root:
#   sbatch notebooks/NI_talk/_shared/build_data_catalog.sbatch            # all tasks
#   sbatch --array=0,1 notebooks/NI_talk/_shared/build_data_catalog.sbatch  # a subset
# task  chapter  writes                                                         script
#   0   Ch5      HCP1200/HCP1200_DTI/npy_qsirecon/S456/sift_radius2_count/        data/build_hcp_sc_qsirecon.py   (SC_QSI)
#   1   Ch5      HCP1200/HCP1200_DTI/npy_qsirecon/S456/sift_invnodevol_.../       data/build_hcp_sc_qsirecon.py   (SC_QSI_INVVOL)
#   2   Ch6      mouse/refgenome/, mouse/homology/                              06_.../build_gene_tables.py
#   3   Ch6      mouse/atlas/, mouse/connectome/, mouse/transcriptome/          06_.../build_region_tables.py
#   4   Ch6/7    mouse/raw/hansen_synaptome_v1.0/ (awake mouse FC; GitHub raw)  06_.../fetch_mouse_data.sh (idempotent:
#                                                                               files already present are skipped)
# Every builder writes only new files/folders plus a provenance README; none deletes or edits existing raw data.
#SBATCH --account=torch_pr_59_tandon_advanced
#SBATCH --job-name=ni_build_catalog
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --array=0-4
#SBATCH --requeue
#SBATCH --output=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%A_%a.out
#SBATCH --error=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%A_%a.err

set -euo pipefail
source /scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/sbatch/_torch_env.sh
S6=notebooks/NI_talk/06_mouse_sc_prediction/scripts
case "${SLURM_ARRAY_TASK_ID:-0}" in
  0) run_main_env "python data/build_hcp_sc_qsirecon.py --metric sift_radius2_count" ;;
  1) run_main_env "python data/build_hcp_sc_qsirecon.py --metric sift_invnodevol_radius2_count" ;;
  2) run_main_env "python ${S6}/build_gene_tables.py" ;;
  3) run_main_env "python ${S6}/build_region_tables.py" ;;
  4) bash "${S6}/fetch_mouse_data.sh" ;;
  *) echo "unknown task ${SLURM_ARRAY_TASK_ID}"; exit 1 ;;
esac
echo "Job complete (task ${SLURM_ARRAY_TASK_ID:-0})"
