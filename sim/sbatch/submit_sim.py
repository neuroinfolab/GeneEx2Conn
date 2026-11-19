"""Submit sim.sim_run fits on Torch with measured resources (replaces the per-model Greene scripts sim/sbatch/*.sh).

Each preset is one old script: model, features and sim_run flags are unchanged; resources come from PROFILES, which
were sized from measured usage (see PROFILE_NOTES). Every task runs sim/sbatch/run_sim.sbatch.

  python sim/sbatch/submit_sim.py <config.yml> --presets smt_cls_noCV cge [--dry-run]
  python sim/sbatch/submit_sim.py <config.yml> --group baselines            # = old run_baseline_models.sh
  python sim/sbatch/submit_sim.py experiment_sbatch_schaefer_config.yml --group smt --axis fold
  python sim/sbatch/submit_sim.py --list
Axes: seed (array over SEEDS, default 1-9 + 42; folds in sequence), seed_fold (one task per seed x config fold),
      seed_par (per seed, folds run concurrently on one GPU), fold (array over the config's use_folds; seed from the
      config). --axis fold replaces each preset's axis and drops its --use_folds (the Schaefer / lobe scripts).
Overrides: --seeds "1 2 42", --time, --mem, --cpus, --gpu/--no-gpu, --extra "<sim_run args>".
Run from the repo root.
"""
import argparse
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
LAUNCHER = REPO / 'sim' / 'sbatch' / 'run_sim.sbatch'
DEFAULT_SEEDS = '1 2 3 4 5 6 7 8 9 42'

# Resources per task, sized from measured usage (PROFILE_NOTES) with ~1.5x headroom on memory and wall time.
# GPU type is left open (any of L40s 48 GB, A100/H100 80 GB, H200, B200) except where peak GPU memory needs 80 GB.
BIG_GPU = 'a100|h100|h200|b200'
PROFILES = {
    # name:              gpu cpus mem     time       constraint   used by
    'cpu_tiny':         (0, 4, '48G',  '0:20:00', None),     # cge, gaussian_kernel (closed form, seconds per fold)
    'cpu_sweep':        (0, 4, '48G',  '0:40:00', None),     # exponential_decay with a 5-trial sweep
    'cpu_lin':          (0, 8, '64G',  '0:45:00', None),     # bilinear_CM, pls_bilineardecoder (closed form; 0-6% GPU use measured)
    'gpu_xgb':          (1, 4, '80G',  '1:15:00', None),     # xgboost, 4 folds in sequence (RSS 50 GB, ~10 min/fold)
    'gpu_par':          (1, 8, '128G', '1:00:00', None),     # 4 concurrent folds: bilinear_lowrank (~33 min, 22 GB each), pls_mlpdecoder
    'gpu_par_short':    (1, 8, '128G', '0:30:00', None),     # 4 concurrent folds: dynamic_mlp skip_cv (~5 min, 23 GB each)
    'gpu_small_seq':    (1, 4, '32G',  '0:30:00', None),     # coords-only MLP, 4 folds in sequence
    'gpu_fold_45m':     (1, 4, '48G',  '0:45:00', None),     # one fold: dynamic_mlp 3-trial sweep (~20 min)
    'gpu_fold_1h':      (1, 4, '48G',  '1:00:00', None),     # one fold: bilinear_lowrank 5-trial sweep (~33 min)
    'gpu_genevec_fold': (1, 4, '24G',  '0:45:00', None),     # one fold: self_attention_genevec 5-trial sweep (24-29 min, RSS 6 GB)
    'gpu_genevec_seq':  (1, 4, '24G',  '1:00:00', None),     # cross/mixed genevec skip_cv, 4 folds in sequence (~8 min/fold)
    'gpu_smt_fold':     (1, 4, '64G',  '0:45:00', None),     # one fold, SMT skip_cv (final <= 20 min, RSS 22-24 GB, GPU <= 9 GB)
    'gpu_smt_fold_80':  (1, 4, '80G',  '0:45:00', None),     # one fold, SMT pool / cls_pool / pls (RSS 35-51 GB)
    'gpu_smt_cv_fold':  (1, 4, '64G',  '2:00:00', None),     # one fold, SMT 5-trial sweep + final (82 min measured)
    'gpu_smt_pca_fold': (1, 4, '64G',  '1:30:00', None),     # one fold, SMT-PCA 4-trial sweep (~11 min/fit)
    'gpu_smt_ae_fold':  (1, 4, '128G', '0:45:00', None),     # one fold, SMT-AE on gene_list 1 (~15k genes: ~75 GB expansion peak)
    'gpu_gf_fold':      (1, 4, '48G',  '1:15:00', None),     # one fold, geneformer tokens (GPU 35 GB, 95% use, <= 49 min)
    'gpu_g2v_fold':     (1, 4, '32G',  '5:00:00', BIG_GPU),  # one fold, gene2vec 4-trial sweep (GPU <= 45 GB, 210 min measured)
    'gpu_ct_fold':      (1, 4, '96G',  '2:45:00', BIG_GPU),  # one fold, celltype tokens (GPU 44-76 GB, <= 108 min, RSS 61 GB)
}

PROFILE_NOTES = """Measured inputs for PROFILES (2026-11-18).
W&B gx2conn final_eval runs (3 most recent per model; Greene A100/H100/RTX8000), per fold: final-fit minutes,
sweep span (first sweep trial -> end of final fit), peak process RSS, peak GPU memory, mean GPU utilisation:
  cge / gaussian / decay            0.05-0.12 min                       (too short for system samples)
  bilinear_CM / pls_bilinear        0.13-0.23 min, RSS 22-35 GB, GPU 1-9 GB, 0-6% util -> CPU
  pls_mlpdecoder                    4-6 min (6-trial span 14 min), RSS 11 GB, 6-7% util
  xgboost                           2.4-3.3 min (span 10 min), RSS 43-50 GB, 22-47% util
  bilinear_lowrank                  8-12 min (5-trial span 33 min), RSS 22 GB, 9-11% util
  dynamic_mlp                       2.5-5.4 min, RSS 7 (100_var) - 23 GB, 11-16% util
  shared_transformer(_cls)          12-19 min (5-trial span 82 min), RSS 22-24 GB, GPU 3-7 GB, 30-64% util
  smt pool / cls_pool / pls / pca   1-15 min, RSS 17-51 GB, GPU 2-9 GB, 6-50% util
  smt_conv / smt_ae                 13-20 min, RSS 22-30 GB, GPU 2-7 GB
  smt_geneformer                    34-49 min, RSS 6 GB, GPU 34-35 GB, 95-98% util
  smt_gene2vec (gene_list brain)    58-76 min (4-trial span 210 min), GPU 26-45 GB, 94-98% util
  smt_celltype                      50-108 min, RSS 22-61 GB, GPU 44-76 GB, 89-97% util
  self/cross/mixed genevec (100_var) 2-10 min (5-trial span 24-29 min), RSS 5-11 GB, GPU 2-6 GB, 24-54% util
Torch sacct, ch3_check_pilot (self_attention_genevec, 100_var, data load + 3 checkpoints + inference): MaxRSS 9.3 GB.
W&B samples RSS after data loading; RegionPairDataset's expand_X_symmetric peaks at ~3x the float32 pair matrix
(2G x 207k pairs: 12 GB for gene_list 0.2), so the 0.2-gene profiles keep >= 48-64 GB.
Greene requested 96-512 GB, 1-9 h and a100|h100 for the same work."""

# name: (model_type, feature_type list, sim_run flags, axis, profile, old Greene script). Flags are the old scripts';
# seed_fold presets drop their --use_folds in favour of one task per fold (results are identical: splits depend only on
# the seed, and folds are fitted independently).
F4 = '--use_folds 0 1 2 3'
PRESETS = {
    # Feature / rules-based models (CPU)
    'cge':              ('cge', ['transcriptome_PCA'], '--skip_cv true', 'seed', 'cpu_tiny', 'run_sim_parallel_cge_array.sh'),
    'gaussian':         ('gaussian_kernel', ['euclidean'], '--skip_cv true', 'seed', 'cpu_tiny', 'run_sim_parallel_gaussian_array.sh'),
    'decay':            ('exponential_decay', ['euclidean'], '--n_cvs 5', 'seed', 'cpu_sweep', 'run_sim_parallel_decay_array.sh'),
    # Closed-form linear / PLS (CPU)
    'bilinear_cm':      ('bilinear_CM', ['transcriptome'], f'--skip_cv true {F4}', 'seed', 'cpu_lin', 'run_sim_parallel_bilinearCM_array.sh'),
    'bilinear_cm_pca':  ('bilinear_CM', ['transcriptome_PCA'], '--n_cvs 4', 'seed', 'cpu_lin', 'run_sim_parallel_bilinearCMpca_array.sh'),
    'pls_bilinear':     ('pls_bilineardecoder', ['transcriptome'], '--n_cvs 4', 'seed', 'cpu_lin', 'run_sim_parallel_plsbilinearCM_array.sh'),
    # Trained baselines (GPU)
    'pls_mlp':          ('pls_mlpdecoder', ['transcriptome'], '--n_cvs 4', 'seed_par', 'gpu_par', 'run_sim_parallel_plsmlp_array.sh'),
    'xgboost':          ('xgboost', ['transcriptome'], f'--n_cvs 4 {F4}', 'seed', 'gpu_xgb', 'run_sim_parallel_xgboost_array.sh'),
    'bilinear_lowrank': ('bilinear_lowrank', ['transcriptome'], '--n_cvs 5', 'seed_par', 'gpu_par', 'run_sim_parallel_bilinear_array.sh'),
    'bilinear_lowrank_seq': ('bilinear_lowrank', ['transcriptome'], '--n_cvs 5', 'seed_fold', 'gpu_fold_1h', 'run_sim_parallel_bilinear_seq_array.sh'),
    'mlp':              ('dynamic_mlp', ['transcriptome'], '--skip_cv true', 'seed_par', 'gpu_par_short', 'run_sim_parallel_mlp_array.sh'),
    'mlp_coords':       ('dynamic_mlp', ['transcriptome', 'euclidean'], '--skip_cv true', 'seed_par', 'gpu_par_short', 'run_sim_parallel_mlp_coords_array.sh'),
    'mlp_coords_cv':    ('dynamic_mlp', ['transcriptome', 'euclidean'], '--n_cvs 3', 'seed_fold', 'gpu_fold_45m', 'run_sim_parallel_mlp_cls_seq_array.sh'),
    'coords_only':      ('dynamic_mlp', ['euclidean'], f'--skip_cv true {F4}', 'seed', 'gpu_small_seq', 'run_sim_parallel_mlp_coords_seq_array.sh'),
    # SMT family (one task per seed x fold)
    'smt_noCV':         ('shared_transformer', ['transcriptome'], '--skip_cv true', 'seed_fold', 'gpu_smt_fold', 'run_sim_parallel_smt_seq_noCV_array.sh'),
    'smt_CV':           ('shared_transformer', ['transcriptome'], '--n_cvs 5', 'seed_fold', 'gpu_smt_cv_fold', 'run_sim_parallel_smt_seq_CV_array.sh'),
    'smt_cls_noCV':     ('shared_transformer_cls', ['transcriptome'], '--skip_cv true', 'seed_fold', 'gpu_smt_fold', 'run_sim_parallel_smt_cls_seq_noCV_array.sh'),
    'smt_cls_CV':       ('shared_transformer_cls', ['transcriptome'], '--n_cvs 5', 'seed_fold', 'gpu_smt_cv_fold', 'run_sim_parallel_smt_cls_seq_CV_array.sh'),
    'smt_pool':         ('shared_transformer_pool', ['transcriptome'], '--skip_cv true', 'seed_fold', 'gpu_smt_fold_80', 'run_sim_parallel_smt_pool_seq_array.sh'),
    'smt_cls_pool':     ('shared_transformer_cls_pool', ['transcriptome'], '--skip_cv true', 'seed_fold', 'gpu_smt_fold_80', 'run_sim_parallel_smt_cls_pool_seq_array.sh'),
    'smt_pca':          ('shared_transformer_pca', ['transcriptome'], '--n_cvs 4', 'seed_fold', 'gpu_smt_pca_fold', 'run_sim_parallel_smt_pca_seq_array.sh'),
    'smt_pls':          ('shared_transformer_pls', ['transcriptome'], '--skip_cv true', 'seed_fold', 'gpu_smt_fold_80', 'run_sim_parallel_smt_pls_seq_array.sh'),
    'smt_ae':           ('shared_transformer_ae', ['transcriptome'], '--skip_cv true', 'seed_fold', 'gpu_smt_ae_fold', 'run_sim_parallel_smt_ae_seq_array.sh'),
    'smt_conv':         ('shared_transformer_conv', ['transcriptome'], '--skip_cv true', 'seed_fold', 'gpu_smt_fold', 'run_sim_parallel_smt_conv_seq_array.sh'),
    'smt_gene2vec':     ('shared_transformer_gene2vec', ['transcriptome'], '--n_cvs 4', 'seed_fold', 'gpu_g2v_fold', 'run_sim_parallel_smt_gene2vec_seq_array.sh'),
    'smt_geneformer':   ('shared_transformer_geneformer', ['transcriptome'], '--skip_cv true', 'seed_fold', 'gpu_gf_fold', 'run_sim_parallel_smt_geneformer_seq_array.sh'),
    'smt_celltype':     ('shared_transformer_celltype', ['transcriptome'], '--skip_cv true', 'seed_fold', 'gpu_ct_fold', 'run_sim_parallel_smt_celltype_seq_array.sh'),
    # Gene-token attention models (smt_cross.py)
    'smt_self':         ('self_attention_genevec', ['transcriptome'], '--n_cvs 5', 'seed_fold', 'gpu_genevec_fold', 'run_sim_parallel_smt_self_seq_array.sh'),
    'smt_cross':        ('cross_attention_genevec', ['transcriptome'], f'--skip_cv true {F4}', 'seed', 'gpu_genevec_seq', 'run_sim_parallel_smt_cross_seq_array.sh'),
    'smt_mixed':        ('mixed_attention_genevec', ['transcriptome'], f'--skip_cv true {F4}', 'seed', 'gpu_genevec_seq', 'run_sim_parallel_smt_mixed_seq_array.sh'),
}
# Not ported: run_sim_parallel_mlp_celltype_array.sh (Jorstad/LakeDFC/LakeVIS features are commented out in sim.py).

GROUPS = {  # old wrapper scripts
    'features':  ['cge', 'gaussian', 'decay'],
    'baselines': ['bilinear_cm', 'bilinear_cm_pca', 'pls_bilinear', 'bilinear_lowrank', 'mlp', 'mlp_coords'],
    'smt':       ['smt_noCV', 'smt_cls_noCV'],
    'neurips':   ['cge', 'gaussian', 'decay', 'bilinear_cm', 'pls_bilinear', 'bilinear_lowrank', 'mlp', 'mlp_coords',
                  'smt_noCV', 'smt_cls_noCV'],
}


def config_folds(config):
    path = Path(config) if os.path.isabs(config) else REPO / 'sim' / 'experiment_configs' / config
    return list(yaml.safe_load(open(path)).get('use_folds', [0, 1, 2, 3])), path


def build(name, config, args):
    model, feats, flags, axis, profile, _ = PRESETS[name]
    gpu, cpus, mem, time, constraint = PROFILES[profile]
    axis = args.axis or axis
    n_seeds = len(args.seeds.split())
    folds, _ = config_folds(config)
    env = [f'SEEDS={args.seeds}']
    if axis in ('fold', 'seed_fold'):
        flags = re.sub(r'--use_folds(\s+\d+)+', '', flags).strip()
    if axis == 'fold':
        array = ','.join(str(f) for f in folds)
    elif axis == 'seed_fold':
        env.append(f"FOLDS={' '.join(str(f) for f in folds)}")
        array = f'0-{n_seeds * len(folds) - 1}'
    else:
        array = f'0-{n_seeds - 1}'
    gpu = {True: 1, False: 0}.get(args.gpu, gpu)
    res = ['--job-name', f'gx2c_{name}', '--array', array,
           '--cpus-per-task', str(args.cpus or cpus), '--mem', args.mem or mem, '--time', args.time or time]
    if gpu:
        res += ['--gres', 'gpu:1']
        if constraint:
            res += ['--constraint', constraint]
    sim_args = f"--model_type {model} --feature_type {' '.join(feats)} {flags} {args.extra}".strip()
    cmd = ['sbatch', '--export=ALL,' + ','.join(env), *res, str(LAUNCHER), config, axis, *shlex.split(sim_args)]
    return cmd, profile


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('config', nargs='?', help='experiment yml (name in sim/experiment_configs/ or absolute path)')
    p.add_argument('--presets', nargs='+', default=[])
    p.add_argument('--group', choices=sorted(GROUPS))
    p.add_argument('--axis', choices=['seed', 'seed_fold', 'seed_par', 'fold'])
    p.add_argument('--seeds', default=DEFAULT_SEEDS)
    p.add_argument('--time'); p.add_argument('--mem'); p.add_argument('--cpus', type=int)
    p.add_argument('--gpu', dest='gpu', action='store_true', default=None)
    p.add_argument('--no-gpu', dest='gpu', action='store_false')
    p.add_argument('--extra', default='', help='extra sim_run args appended to every preset')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--list', action='store_true')
    args = p.parse_args()

    if args.list:
        for n, (m, f, fl, ax, pr, old) in PRESETS.items():
            g, c, mem, t, con = PROFILES[pr]
            dev = ('gpu' + (f'[{con}]' if con else '')) if g else 'cpu'
            print(f"{n:21s} {m:30s} {'+'.join(f):34s} {ax:9s} {dev:24s} {c}c {mem:>5s} {t:>8s}  <- {old}")
        print('\ngroups: ' + '; '.join(f'{k}: {" ".join(v)}' for k, v in GROUPS.items()))
        return
    if not args.config:
        p.error('config is required')
    names = args.presets + (GROUPS[args.group] if args.group else [])
    unknown = [n for n in names if n not in PRESETS]
    if unknown or not names:
        p.error(f'unknown or no presets: {unknown}; see --list')
    config_folds(args.config)  # fail early if the config does not exist
    os.chdir(REPO)
    for n in names:
        cmd, profile = build(n, args.config, args)
        print(f'[{profile}] ' + ' '.join(shlex.quote(c) for c in cmd))
        if not args.dry_run:
            out = subprocess.run(cmd, capture_output=True, text=True)
            print('   ', (out.stdout or out.stderr).strip())


if __name__ == '__main__':
    sys.exit(main())
