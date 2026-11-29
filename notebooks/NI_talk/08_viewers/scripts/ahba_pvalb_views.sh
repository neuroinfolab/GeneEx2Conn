#!/bin/bash
# ahba_pvalb_views.py in vformer_env (PyVista off-screen + yabplot; CPU). Run from the repo root, ideally in a job:
#   sbatch --account=torch_pr_59_tandon_advanced -c4 --mem=16G -t 30 --wrap "bash notebooks/NI_talk/08_viewers/scripts/ahba_pvalb_views.sh"
singularity exec --overlay /scratch/asr655/envs/vformer_env/overlay-25GB-500K.ext3:ro \
  /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
  bash -c "source /ext3/env.sh && export PYTHONNOUSERSITE=1 && python notebooks/NI_talk/08_viewers/scripts/ahba_pvalb_views.py $*" 2>&1 \
  | grep -v 'bad X server'
