#!/bin/bash
# Ch5 SC pilot: one sim_run fit per row of sc_pilot_grid.tsv in the chosen PHASE (array index = row within the phase).
#   sbatch --export=ALL,PHASE=smoke --array=0 --job-name=ch5_smoke <script>
#   sbatch --export=ALL,PHASE=tune  --array=0-7 --job-name=ch5_tune <script>                     (GPU, header resources)
#   sbatch --export=ALL,PHASE=base  --array=0-7 --gres=gpu:0 --cpus-per-task=8 --mem=64G --time=0:45:00 \
#          --job-name=ch5_base <script>                                                           (CPU)
#   TARGET=SC_QSI | SC_QSI_INVVOL (QSIRecon population mean; default SC = DSI template) writes to cache/pilot/<TARGET>/
#   sbatch --export=ALL,PHASE=qtune,TARGET=SC_QSI --array=0-3 --job-name=ch5_qtune <script>
# Writes cache/pilot/[<TARGET>/]<name>_<cv>_f<fold>.npz (train/test predictions, targets, pairs; save_preds) and logs to W&B
# gx2conn with tags NI_talk, ch5_sc_pilot, ch5_<name>. Resources: gpu_smt_fold profile (submit_sim.py).
#SBATCH --account=torch_pr_59_tandon_advanced
#SBATCH --job-name=ch5_sc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:50:00
#SBATCH --requeue
#SBATCH --output=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%A_%a.out
#SBATCH --error=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%A_%a.err

set -euo pipefail
source /scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/sbatch/_torch_env.sh
[ -n "${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}" ] && start_gpu_log
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

S=notebooks/NI_talk/05_sc_prediction/scripts
i=${SLURM_ARRAY_TASK_ID:-0}
ROW=$(grep -v '^#' "${S}/sc_pilot_grid.tsv" | awk -F'\t' -v p="${PHASE:?set PHASE}" '$2 == p' | sed -n "$(( i + 1 ))p")
[ -n "${ROW}" ] || { echo "no row ${i} in phase ${PHASE}"; exit 1; }
IFS=$'\t' read -r NAME _ MODEL FEATS CV FOLD OVR <<< "${ROW}"
T=${TARGET:-SC}
SUB=""; [ "${T}" != SC ] && SUB="${T}/"
OUT=notebooks/NI_talk/05_sc_prediction/cache/pilot/${SUB}${NAME}_${CV}_f${FOLD}.npz
echo "Row ${i} (${PHASE}, target ${T}): ${NAME} ${MODEL} [${FEATS}] ${CV} fold ${FOLD} overrides ${OVR} -> ${OUT}"
run_main_env "python -m sim.sim_run ${GX2C_REPO}/${S}/sc_pilot.yml --model_type ${MODEL} --feature_type ${FEATS} \
  --connectome_target ${T} --cv_type ${CV} --use_folds ${FOLD} --model_overrides '${OVR}' --wandb_tags ch5_${NAME} ch5_${T} \
  --save_preds ${OUT}"
echo "Job complete"
