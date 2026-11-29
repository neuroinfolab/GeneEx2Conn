#!/bin/bash
# spin_render.py in vformer_env (PyVista off-screen, CPU). Run from the repo root. Stills: login node is fine;
# batches of animations: sbatch (see spin_render.sbatch).
singularity exec --overlay /scratch/asr655/envs/vformer_env/overlay-25GB-500K.ext3:ro \
  /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
  bash -c "source /ext3/env.sh && export PYTHONNOUSERSITE=1 && python notebooks/NI_talk/01_distance_trends/scripts/spin_render.py $*" 2>&1 \
  | grep -v 'bad X server'
