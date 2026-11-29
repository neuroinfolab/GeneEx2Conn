#!/bin/bash
# true_views.py in vformer_env (PyVista + matplotlib, CPU, ~20 s; login node is fine). Run from the repo root.
singularity exec --overlay /scratch/asr655/envs/vformer_env/overlay-25GB-500K.ext3:ro \
  /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
  bash -c "source /ext3/env.sh && export PYTHONNOUSERSITE=1 && python notebooks/NI_talk/01_distance_trends/scripts/true_views.py $*" 2>&1 \
  | grep -v 'bad X server'
