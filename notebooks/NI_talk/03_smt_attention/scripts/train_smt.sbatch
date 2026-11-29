#!/bin/bash
# Ch3: train an SMT variant, then write its per-region attention / embedding / IG cache (extract_attention.py).
# Submit from the repo root with VARIANT (and resources for full / neurips; the header fits the SMT-mini runs):
#   VARIANT        array index ->                   config                       cache tag                  group
#   linear         0-2: FC, FC_FOCAL_DECAY, _RES    smt_mini.yml                 <target>                   mini
#   deep_linear    0-2: as above                    smt_mini_deep_linear.yml     dl_<target>                mini
#   deep_register  0-2: as above                    smt_mini_deep_register.yml   dr_<target>                mini
#   full           0-7: see FULL below              smt_full.yml                 full_<ds>_<target>[_rep]   full
#   neurips        0-3: NeurIPS checkpoints, extract only (HCP s1, s3; UKBB s1, s2)  neurips_<dataset>_s<n> full
#   check          (no array) GPU checks of the attention paths (check_attn_paths.py)
# EXTRACT_ONLY=1 re-extracts from the saved checkpoint without training.
#   sbatch --export=ALL,VARIANT=deep_linear notebooks/NI_talk/03_smt_attention/scripts/train_smt.sbatch
#   sbatch --export=ALL,VARIANT=full --array=0-7 --mem=64G --time=1:15:00 --job-name=ch3_full <script>
#   sbatch --export=ALL,VARIANT=neurips --array=0-3 --mem=48G --time=0:30:00 --job-name=ch3_neurips <script>
#   sbatch --export=ALL,VARIANT=check --array=0 --time=0:15:00 --job-name=ch3_check <script>
# Resources (measured): SMT-mini 9.3 GB peak RSS, 9-12 min per task; full SMT RSS 22-24 GB, ~18 min training (W&B).
#SBATCH --account=torch_pr_59_tandon_advanced
#SBATCH --job-name=ch3_smt
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH --array=0-2
#SBATCH --requeue
#SBATCH --output=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%A_%a.out
#SBATCH --error=/scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/logs/%x_%A_%a.err

set -euo pipefail
source /scratch/asr655/neuroinformatics/GeneEx2ConnWorkspace/GeneEx2Conn/sim/sbatch/_torch_env.sh
start_gpu_log

CH=notebooks/NI_talk/03_smt_attention
S=${CH}/scripts
i=${SLURM_ARRAY_TASK_ID:-0}
TARGETS=(FC FC_FOCAL_DECAY FC_FOCAL_RES)
T=FC; DATASET=""; GROUP=mini; EXTRA=""; SEED_ARG=""
case "${VARIANT:-linear}" in
  linear)        T=${TARGETS[$i]}; CFG=smt_mini.yml;               NAME=smt_mini_${T};               TAG=${T} ;;
  deep_linear)   T=${TARGETS[$i]}; CFG=smt_mini_deep_linear.yml;   NAME=smt_mini_deep_linear_${T};   TAG=dl_${T} ;;
  deep_register) T=${TARGETS[$i]}; CFG=smt_mini_deep_register.yml; NAME=smt_mini_deep_register_${T}; TAG=dr_${T} ;;
  full)
    # dataset:target:init_seed:split. init_seed empty = the split seed; split empty = random seed 42 fold 0 (the Ch3
    # split, shared test set). Ch4 models (both splits, FC and SC) are trained by 04_connection_embeddings/scripts/ch4.sbatch.
    FULL=(HCP:FC:: UKBB:FC:: HCP:FC_FOCAL_DECAY:: HCP:FC_FOCAL_RES:: HCP:FC:1: UKBB:FC:1: HCP:FC_FOCAL_DECAY:1: HCP:FC_FOCAL_RES:1:)
    IFS=: read -r DATASET T SEED SPLIT <<< "${FULL[$i]}"
    REP=${SEED:+_rep}; SFX=${SPLIT:+_${SPLIT}}; CFG=smt_full.yml
    NAME=smt_full_${DATASET}_${T}${REP}${SFX}; TAG=full_${DATASET}_${T}${REP}${SFX}
    GROUP=full; EXTRA="--ig-partners 64"; SEED_ARG=${SEED:+--init_seed ${SEED}}
    case "${SPLIT}" in
      "")       ;;
      *) echo "unknown split ${SPLIT}"; exit 1 ;;
    esac ;;
  neurips)
    CKPTS=(HCP_smt_full1 HCP_smt_full3 UKBB_smt_full1 UKBB_smt_full2); C=${CKPTS[$i]}
    DATASET=${C%%_*}; CFG=smt_full.yml; TAG=neurips_${DATASET}_s${C: -1}; GROUP=full
    EXTRA="--ig-partners 64 --no-overrides" ;;
  check)
    run_main_env "python ${S}/check_attn_paths.py"; echo "Job complete"; exit 0 ;;
  *) echo "unknown VARIANT ${VARIANT}"; exit 1 ;;
esac
if [ "${VARIANT}" = neurips ]; then
  CKPT=models/saved_models/${C}.pt   # trained on all regions; the split labels below are nominal
else
  CKPT=${CH}/${GROUP}/cache/models/${NAME}.pt
fi
DS_ARG=${DATASET:+--dataset ${DATASET}}
echo "Variant ${VARIANT:-linear}: target ${T} ${DATASET} -> ${CKPT} (tag ${TAG})"

if [ "${VARIANT}" != neurips ] && [ "${EXTRACT_ONLY:-0}" != 1 ]; then
  run_main_env "python -m sim.sim_run ${GX2C_REPO}/${S}/${CFG} --connectome_target ${T} ${DS_ARG} ${SEED_ARG} --save_model ${CKPT}"
fi
run_main_env "python ${S}/extract_attention.py --group ${GROUP} --target ${T} ${DS_ARG} --ckpt ${CKPT} --config ${GX2C_REPO}/${S}/${CFG} --tag ${TAG} ${EXTRA}"
echo "Job complete"
