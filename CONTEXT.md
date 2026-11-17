# GeneEx2Conn — agent context

## Purpose
Predict region-to-region functional connectivity from regional gene expression (AHBA) + spatial info. Models are encoder–decoder: `Y_ij = decode(enc(x_i), enc(x_j))`. Flagship model: Spatiomolecular Transformer (SMT), NeurIPS 2025.

## Entrypoints
- `sim/sim.py` — `Simulation` class: features, targets, CV, W&B tracking
- `sim/sim_run.py` — `single_sim_run(...)` CLI / notebook entry
- `sim/sbatch/` — SLURM launchers
- `models/train_val.py` — shared train/val loop
- `models/configs/*_sweep_config.yml` — per-model hyperparameter sweeps

## Key modules
- `data/data_load.py` — dataset loaders (BHA2, HCP, UKBB, AHBA)
- `data/data_utils.py` — `RegionPairDataset`, target augmentation
- `data/cv_split.py` — random / spatial / community / schaefer splits
- `models/` — baselines (`rules_based`, `bilinear`, `pls`, `dynamic_mlp`), SMT (`smt.py`, `smt_advanced.py`, `smt_cross.py`)
- `models/metrics/eval.py` — evaluation metrics
- `sim/null.py` — spin-test nulls

## Paths / environment
- Data: `/scratch/asr655/neuroinformatics/GeneEx2Conn_data` (absolute, hardcoded in `data/` and `sim/null.py`).
- Repo root is derived from `__file__` in Python. `sim/sbatch/*.sh` must be submitted from the repo root (`cd "$SLURM_SUBMIT_DIR"`, relative log paths).
- Notebooks must run from repo root.
- Env: `main_env` Singularity overlay (Torch):
  `singularity exec --nv --overlay /scratch/asr655/envs/main_env/overlay-50G-10M.ext3:ro /share/apps/images/cuda12.3.2-cudnn9.0.0-ubuntu-22.04.4.sif /bin/bash -c "source /ext3/env.sh && export PYTHONNOUSERSITE=1 && python ..."`
  Use `/ext3/env.sh`, not `envs/activate_env.sh` (that assumes miniforge3; main_env is miniconda3). Spec: `env/GeneEx2Conn.yml`.
- Cluster is now **Torch**; `sim/sbatch/*.sh` and README HPC notes are still Greene-style (old account `pr_125_...`, `/scratch/work/public/singularity` images, old overlay path). Use Conn2Conn's launchers as the Torch reference.
- Default SMT input (S456): `GeneEx2Conn_data/Penn_UKBB_data/AHBA_population_MH/AHBA_schaefer456_mean_<impute_strategy>.csv` (default `mirror_interpolate`), 456 x ~7.4k genes with `gene_list='0.2'`.
- `aug_style='constant_feature_side'` needs `GeneEx2Conn_data/human_samples_files/AHBA_srs_samples.csv` (missing; sample-level abagen srs table). `data_utils._get_gene_stds()` loads it lazily and raises if absent.

## Avoid
`wandb/`, `alexander-ratzan-new-york-university/`, `archive/`, `models/saved_models/`, `sim/logs/`, `.git_corrupted/`, notebooks unless pointed to.

Last updated at: 2026-11-17
