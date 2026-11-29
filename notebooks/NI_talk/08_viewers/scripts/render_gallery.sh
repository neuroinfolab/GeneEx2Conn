#!/bin/bash
# render_gallery.py in vformer_env (yabplot + PyVista off-screen; CPU, ~1-2 s per render). Run from the repo root.
singularity exec --overlay /scratch/asr655/envs/vformer_env/overlay-25GB-500K.ext3:ro \
  /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
  bash -c "source /ext3/env.sh && export PYTHONNOUSERSITE=1 && python notebooks/NI_talk/08_viewers/scripts/render_gallery.py $*" 2>&1 \
  | grep -v 'bad X server'
