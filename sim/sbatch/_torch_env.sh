# Sourced by GeneEx2Conn sbatch scripts on Torch (not submitted on its own).
#   source "${GX2C_REPO:-/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn}/sim/sbatch/_torch_env.sh"
#   start_gpu_log            # optional: nvidia-smi samples every 30 s, mean printed on exit
#   run_main_env "python -m sim.sim_run <config.yml> ..."
# Torch facts: account torch_pr_59_tandon_advanced; jobs averaging < 50% GPU use for > 2 h are cancelled.
# Required #SBATCH lines in the calling script (directives cannot be sourced):
#   --account=torch_pr_59_tandon_advanced  --requeue  --output/--error with absolute paths under sim/logs/

GX2C_REPO="${GX2C_REPO:-/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn}"
GX2C_IMAGE="/share/apps/images/cuda12.3.2-cudnn9.0.0-ubuntu-22.04.4.sif"
GX2C_OVERLAY="/scratch/asr655/envs/main_env/overlay-50G-10M.ext3"
GX2C_LOG_DIR="${GX2C_REPO}/sim/logs"
mkdir -p "${GX2C_LOG_DIR}"

# Keep caches off the home quota
export WANDB_CACHE_DIR="/scratch/${USER}/.cache/wandb"
export XDG_CACHE_HOME="/scratch/${USER}/.cache"

module purge 2>/dev/null || true
cd "${GX2C_REPO}"
echo "Job ${SLURM_JOB_ID:-local} (task ${SLURM_ARRAY_TASK_ID:-0}) on $(hostname) at $(date)"

# Run a command inside main_env (read-only overlay, so several jobs can share it).
# --nv binds the host's glvnd GL libraries (built for glibc 2.39) ahead of the container's (glibc 2.35); vtk, imported
# via env/imports.py -> enigmatoolbox, then fails with "GLIBC_ABI_DT_RELR not found". Preload the container's own GL
# frontends; CUDA (libcuda from the host bind) is unaffected, and no GL context is ever created.
GX2C_GL_PRELOAD="/usr/lib/x86_64-linux-gnu/libGLdispatch.so.0:/usr/lib/x86_64-linux-gnu/libGLX.so.0:/usr/lib/x86_64-linux-gnu/libGL.so.1:/usr/lib/x86_64-linux-gnu/libOpenGL.so.0:/usr/lib/x86_64-linux-gnu/libEGL.so.1"
# Add-on packages that main_env's overlay lacks (e.g. phate, pycirclize) live in a scratch-side pylibs directory,
# prepended to PYTHONPATH when present (same convention as envs/activate_env.sh). Install there with
# pip install --no-deps --target; the shared overlay is never written.
GX2C_PYLIBS="/scratch/asr655/envs/main_env/pylibs"
run_main_env() {
  local nv="" pylibs=""
  [ -n "${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}" ] && nv="--nv"
  [ -d "${GX2C_PYLIBS}" ] && pylibs="export PYTHONPATH=${GX2C_PYLIBS}:\${PYTHONPATH:-} && "
  singularity exec ${nv} --overlay "${GX2C_OVERLAY}:ro" "${GX2C_IMAGE}" /bin/bash -c \
    "source /ext3/env.sh && ${pylibs}export PYTHONNOUSERSITE=1 MPLBACKEND=Agg LD_PRELOAD=${GX2C_GL_PRELOAD} && cd '${GX2C_REPO}' && $*"
}

# GPU utilisation log next to the job logs; the mean is printed when the job exits
start_gpu_log() {
  GX2C_GPU_LOG="${GX2C_LOG_DIR}/${SLURM_JOB_NAME:-job}_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}_${SLURM_ARRAY_TASK_ID:-0}.gpu.csv"
  GX2C_GPU_PID=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 30 > "${GX2C_GPU_LOG}" 2>/dev/null &
    GX2C_GPU_PID=$!
  fi
  trap _gx2c_gpu_summary EXIT
}
_gx2c_gpu_summary() {
  if [ -n "${GX2C_GPU_PID:-}" ]; then kill "${GX2C_GPU_PID}" 2>/dev/null || true; fi
  if [ -s "${GX2C_GPU_LOG:-}" ]; then
    awk -F', *' '{s += $2; n++} END {if (n) printf "GPU util: mean %.1f%% over %d samples (30 s)\n", s / n, n}' "${GX2C_GPU_LOG}"
  fi
}
