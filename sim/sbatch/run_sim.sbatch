#!/bin/bash
# Generic Torch launcher for sim.sim_run (replaces the per-model Greene scripts in sim/sbatch/*.sh).
# Submit through sim/sbatch/submit_sim.py, which sets resources, --array and --job-name from its measured profiles:
#   python sim/sbatch/submit_sim.py <config.yml> --presets smt_cls_noCV cge [--dry-run]
# Direct use (from the repo root):
#   sbatch --array=0-9 [resources] sim/sbatch/run_sim.sbatch <config.yml> <axis> <sim_run args...>
# axis: seed      array index -> SEEDS[i] (default "1 2 3 4 5 6 7 8 9 42"), folds as given in the args
#       fold      array index -> --use_folds i (seed from the config, or --random_seed in the args)
#       seed_fold array index -> (SEEDS[i / nF], FOLDS[i % nF]) with FOLDS (default "0 1 2 3"): one task per
#                 seed x fold, so each GPU task stays well under Torch's 2 h low-utilisation window and backfills fast
#       seed_par  as seed, but the folds in PAR_FOLDS (default "0 1 2 3") run concurrently on the one GPU
#                 (small models: keeps GPU use above Torch's 50% cut-off and shortens wall time)
#SBATCH --account=torch_pr_59_tandon_advanced
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --requeue
#SBATCH --output=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%A_%a.out
#SBATCH --error=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%A_%a.err

set -euo pipefail
CONFIG="${1:?config yml (name in sim/experiment_configs/ or absolute path)}"
AXIS="${2:?axis: seed | seed_fold | seed_par | fold}"
shift 2
ARGS="$*"

source /scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/sbatch/_torch_env.sh
[ -n "${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}" ] && start_gpu_log

# Match BLAS/torch threads to the allocation (unset, numpy/torch would spawn one thread per node core)
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

read -r -a SEED_LIST <<< "${SEEDS:-1 2 3 4 5 6 7 8 9 42}"
i="${SLURM_ARRAY_TASK_ID:-0}"
case "${AXIS}" in
  seed)
    run_main_env "python -m sim.sim_run ${CONFIG} ${ARGS} --random_seed ${SEED_LIST[$i]}" ;;
  fold)
    run_main_env "python -m sim.sim_run ${CONFIG} ${ARGS} --use_folds ${i}" ;;
  seed_fold)
    read -r -a FOLD_LIST <<< "${FOLDS:-0 1 2 3}"
    nf=${#FOLD_LIST[@]}
    run_main_env "python -m sim.sim_run ${CONFIG} ${ARGS} --random_seed ${SEED_LIST[$(( i / nf ))]} --use_folds ${FOLD_LIST[$(( i % nf ))]}" ;;
  seed_par)
    read -r -a FOLDS <<< "${PAR_FOLDS:-0 1 2 3}"
    per=$(( ${SLURM_CPUS_PER_TASK:-4} / ${#FOLDS[@]} )); [ "${per}" -lt 1 ] && per=1
    export OMP_NUM_THREADS="${per}" MKL_NUM_THREADS="${per}"
    pids=()
    for f in "${FOLDS[@]}"; do
      run_main_env "python -m sim.sim_run ${CONFIG} ${ARGS} --random_seed ${SEED_LIST[$i]} --use_folds ${f}" &
      pids+=($!)
    done
    rc=0; for p in "${pids[@]}"; do wait "${p}" || rc=1; done
    [ "${rc}" -eq 0 ] || { echo "a fold failed"; exit 1; } ;;
  *) echo "unknown axis ${AXIS} (seed | seed_fold | seed_par | fold)"; exit 1 ;;
esac
echo "Job complete (${AXIS} ${i})"
