#!/bin/bash
# Ch4 jobs (NI_seminar.md §4c). Submit from the repo root with STEP; the header fits the CPU steps. Caches are reused,
# so reruns only redo what changed. Runs, splits and paths: runs.py (python3 .../runs.py list).
#   STEP=train   --array=<runs.py index>  train + cache one model (sweep on the split's validation fold -> refit ->
#                 cache/models/<FC|SC>/<smt|blr>_<true|null>_<split>.pt + _preds.npz)
#                 SMT (0-7): --gres=gpu:1 --cpus-per-task=4 --mem=64G --time=1:50:00
#                 BLR (8-15): --gres=gpu:1 --cpus-per-task=4 --mem=48G --time=0:50:00
#   STEP=edges   TAG=<FC|SC>_<split> [FORCE=1]  per-edge predictions of all four models, region embeddings, SMT IG
#                 -> cache/edges/<TAG>.npz   --gres=gpu:1 --cpus-per-task=4 --mem=64G --time=0:50:00
#                 Extra seeds 1 / 5 / 9 (48-95, FC, fixed config, ~12 min): --array=48-95 --time=0:45:00
#                 Seeds 2-4, 6-8 (2026-11-27, fixed config): HCP --array=160-255, UKBB --array=256-351 (same flags)
#   STEP=fold    --array=0-11  full-seed fold tag (runs.py foldtag): SMT-only edge cache (edge_features --preds-only)
#                 (extra seeds: --array=12-35, submit with --dependency=afterany:<train job>)
#                 (seeds 2-4, 6-8: HCP --array=68-115, UKBB --array=116-163)
#                 + edge attributes   --gres=gpu:1 --cpus-per-task=4 --mem=64G --time=0:40:00
#   STEP=spaces  TAG [STAGE=all|knn|embed] [FORCE=1]  kNN readout + UMAP / PHATE caches, all + cortex (CPU)
#   STEP=attrs   TAG                         per-edge attributes incl. population variability (CPU)
#   STEP=story   [ARGS="--scopes single"]  H1 story statistics -> cache/h1/ bundles (h1_story_stats.py; CPU, ~3 min per
#                 bundle; figures then draw on login in seconds: h1_story.py)  --cpus-per-task=8 --mem=32G --time=1:30:00
#   STEP=herit   [ARGS="--stage bundles"]  edge heritability (Raghav ACEE/ADEE, twins + day 1 / day 2 FC) and the error vs
#                 heritability bundles -> cache/heritability/ (heritability_stats.py; CPU)  --cpus-per-task=8 --mem=48G --time=1:00:00
#   STEP=figures                              every figure, table and the viewer from the caches (CPU; plot_edges per tag,
#                 h1_variability, h1_smt_figures (+ render_brain.sh), h2_joint, export_viewer)
# Example:
#   S=notebooks/NI_talk/04_connection_embeddings/scripts
#   sbatch --export=ALL,STEP=train --array=8-15 --job-name=ch4_blr --gres=gpu:1 --cpus-per-task=4 --mem=48G --time=0:50:00 $S/ch4.sbatch
#SBATCH --account=torch_pr_59_tandon_advanced
#SBATCH --job-name=ch4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%A_%a.out
#SBATCH --error=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%A_%a.err

set -euo pipefail
source /scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/sbatch/_torch_env.sh
[ -n "${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}" ] && start_gpu_log
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

S=notebooks/NI_talk/04_connection_embeddings/scripts
F=${FORCE:+--force}
case "${STEP:?STEP=train|edges|fold|spaces|attrs|story|herit|figures}" in
  train)  i=${SLURM_ARRAY_TASK_ID:?--array=<runs.py index>}
          P=$(python3 "${GX2C_REPO}/${S}/runs.py" predspath "${i}")
          if [ -f "${P}" ] && [ -z "${FORCE:-}" ]; then echo "run ${i}: preds exist, skipping (${P})"; echo "Job complete"; exit 0; fi
          ARGS=$(python3 "${GX2C_REPO}/${S}/runs.py" simargs "${i}")
          echo "run ${i}: ${ARGS}"
          run_main_env "python -m sim.sim_run ${GX2C_REPO}/${S}/models.yml ${ARGS}" ;;
  edges)  run_main_env "python ${S}/edge_features.py --tag ${TAG:?TAG} ${F}" ;;
  fold)   T=$(python3 "${GX2C_REPO}/${S}/runs.py" foldtag "${SLURM_ARRAY_TASK_ID:?--array=0-11}")
          echo "fold tag ${T}"
          run_main_env "python ${S}/edge_features.py --tag ${T} --preds-only ${F} && python ${S}/edge_attributes.py --tag ${T}" ;;
  spaces) run_main_env "python ${S}/edge_spaces.py --tag ${TAG:?TAG} --stage ${STAGE:-all} ${F}" ;;
  attrs)  run_main_env "python ${S}/edge_attributes.py --tag ${TAG:?TAG}" ;;
  story)  run_main_env "python ${S}/h1_story_stats.py ${ARGS:-}" ;;
  herit)  run_main_env "python ${S}/heritability_stats.py ${ARGS:-} ${F}" ;;
  figures) for t in FC_r42f0 FC_s42f3 SC_r42f0 SC_s42f3; do run_main_env "python ${S}/plot_edges.py --tag ${t}"; done
          run_main_env "python ${S}/h1_variability.py && python ${S}/h1_smt_figures.py --maps-only"
          bash ${S}/render_brain.sh   # 3D brain views (vformer_env)
          run_main_env "python ${S}/h1_smt_figures.py && python ${S}/h2_joint.py && python ${S}/export_viewer.py" ;;
  *) echo "unknown STEP ${STEP}"; exit 1 ;;
esac
echo "Job complete"
