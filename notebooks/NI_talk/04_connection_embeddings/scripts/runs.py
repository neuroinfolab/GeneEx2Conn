"""Ch4 phase 2 run registry (NI_seminar.md §4c): splits, targets, the 16 cached models and their paths.

Splits (D4.6; representative NeurIPS UKBB folds): r42f0 = random seed 42 fold 0, s42f3 = spatial seed 42 fold 3.
Models: {FC, SC} x {r42f0, s42f3} x {smt, blr} x {true, null (spin; the seed 42 brain; trained on the true run's train /
test regions, split_from_true)}, HCP, tuned per run on the
split's inner validation fold with the embedding dims fixed (sweep_*.yml). Array index -> run: SMT runs 0-7, BLR 8-15.
Init control (16-23): each true model retrained with init_seed 1 at its own tuned hyperparameters (TUNED, from the sweep
logs; no re-tuning), same split: variant 'rep'. Same-target divergence between true and rep = training noise.
Full seed (24-47): SMT true + spin null on the other three folds of each seed-42 split (r42f1-3, s42f0-2; FOLD_SPLITS),
tuned and cached exactly like 0-7, so H1 can pool all four folds (every region held out once): SMT only, no BLR / rep.
Extra seeds (48+): FC SMT true + spin null, all 4 folds of random and spatial seeds EXTRA_SEEDS (each seed's null = its own
spin), no re-tuning: one fixed config per split type / variant (FIXED, the seed-42 sweep's majority choice), so H1 can pool
one error per edge over seeds. EXTRA_SEEDS (1, 5, 9) is frozen: the UKBB blocks below are built from it too.
UKBB (96-159): the same SMT true + null on UKBB FC, seed 42 tuned per fold (96-111), seeds 1 / 5 / 9 fixed (112-159).
All 10 seeds (160-351, 2026-11-27): seeds EXTRA_SEEDS_2 (2, 3, 4, 6, 7, 8), fixed config, HCP 160-255 then UKBB 256-351;
fold tags HCP 68-115, UKBB 116-163. To add seeds, append a new block at the end of RUNS / FOLD_TAGS.

  python notebooks/NI_talk/04_connection_embeddings/scripts/runs.py list
  python .../runs.py simargs <index>      # sim_run arguments for train_models.sbatch
  python .../runs.py foldtag <index>      # full-seed fold tag for ch4.sbatch STEP=fold
"""
import itertools
import json
import sys
from pathlib import Path

CH4 = Path(__file__).resolve().parents[1]
REL = 'notebooks/NI_talk/04_connection_embeddings'
SPLITS = {'r42f0': ('random', 42, 0), 's42f3': ('spatial', 42, 3)}
TARGETS = {'FC': 'FC', 'SC': 'SC_QSI_INVVOL_MEDLOG'}
NULLS = {'true': 'none', 'null': 'spin'}
MODELS = {'smt': dict(model_type='shared_transformer', sweep={'FC': 'sweep_smt_fc.yml', 'SC': 'sweep_smt_sc.yml'}, n_cvs={'FC': 4, 'SC': 3}),
          'blr': dict(model_type='bilinear_lowrank', sweep={'FC': 'sweep_blr.yml', 'SC': 'sweep_blr.yml'}, n_cvs={'FC': 3, 'SC': 3})}
RUNS = [dict(model=m, target=t, split=s, null=n) for m, t, s, n in itertools.product(MODELS, TARGETS, SPLITS, NULLS)]
RUNS += [dict(r, null='rep', source=i) for i, r in enumerate(RUNS) if r['null'] == 'true']
FOLD_SPLITS = {f'r42f{k}': ('random', 42, k) for k in (1, 2, 3)} | {f's42f{k}': ('spatial', 42, k) for k in (0, 1, 2)}
RUNS += [dict(model='smt', target=t, split=s, null=n) for t, s, n in itertools.product(TARGETS, FOLD_SPLITS, NULLS)]
ALL_SPLITS = SPLITS | FOLD_SPLITS  # lookups; SPLITS stays the two representative splits iterated by figure scripts
SEED_SPLITS = {'r42': ['r42f0', 'r42f1', 'r42f2', 'r42f3'], 's42': ['s42f0', 's42f1', 's42f2', 's42f3']}  # pooled H1 tags
EXTRA_SEEDS = [1, 5, 9]  # 2026-11-25: 4 seeds incl. 42 for now; extend toward 10 by appending
EXTRA_SPLITS = {f'{c[0]}{sd}f{k}': (c, sd, k) for sd in EXTRA_SEEDS for c in ('random', 'spatial') for k in range(4)}
RUNS += [dict(model='smt', target='FC', split=s, null=n, fixed=True) for s in EXTRA_SPLITS for n in NULLS]
ALL_SPLITS |= EXTRA_SPLITS
SEED_SPLITS |= {f'{c[0]}{sd}': [f'{c[0]}{sd}f{k}' for k in range(4)] for sd in EXTRA_SEEDS for c in ('random', 'spatial')}
# extra-seed configs (seed-42 FC sweeps: true runs chose lr 3e-4 in 3 / 4 spatial and 2 / 4 random folds (tie -> the
# representative r42f0's), aug 0 in 8 / 8; null runs lr 1e-4 in 7 / 8, aug 0 in 5 / 8)
FIXED = {'true': {'learning_rate': 0.0003, 'aug_prob': 0.0}, 'null': {'learning_rate': 0.0001, 'aug_prob': 0.0}}
# UKBB replication (target key 'UKBB' = UKBB FC; same splits, region set and spin nulls as HCP): SMT true + spin null,
# seed 42 tuned per fold like HCP (96-111), then the extra seeds with UKBB's own seed-42 majority config (112-159;
# FIXED_TARGET['UKBB'] = UKBB's seed-42 majority config).
EXTRA_TARGETS = {'UKBB': ('FC', 'UKBB')}  # target key -> (connectome measure, dataset); HCP targets are TARGETS
for _m in MODELS.values():
    _m['sweep']['UKBB'], _m['n_cvs']['UKBB'] = _m['sweep']['FC'], _m['n_cvs']['FC']
RUNS += [dict(model='smt', target='UKBB', split=s, null=n) for s in SEED_SPLITS['r42'] + SEED_SPLITS['s42'] for n in NULLS]
RUNS += [dict(model='smt', target='UKBB', split=s, null=n, fixed=True) for s in EXTRA_SPLITS for n in NULLS]
# UKBB seed-42 sweeps (2026-11-25): true lr 3e-4 in 5/8, null lr 1e-4 in 7/8, aug 0 in 15/16 -> same as HCP
FIXED_TARGET = {'UKBB': FIXED}
FOLD_TAGS_UKBB = [f'UKBB_{s}' for s in SEED_SPLITS['r42'] + SEED_SPLITS['s42']] + [f'UKBB_{s}' for s in EXTRA_SPLITS]
# 2026-11-27 top-up to all 10 seeds (1-9, 42): seeds 2, 3, 4, 6, 7, 8 exactly like EXTRA_SEEDS, appended at the end so no
# earlier index moves (EXTRA_SEEDS / EXTRA_SPLITS stay frozen: the HCP 48-95 and UKBB 96-159 blocks are built from them).
# HCP 160-255, UKBB 256-351; fold tags HCP 68-115, UKBB 116-163.
EXTRA_SEEDS_2 = [2, 3, 4, 6, 7, 8]
EXTRA_SPLITS_2 = {f'{c[0]}{sd}f{k}': (c, sd, k) for sd in EXTRA_SEEDS_2 for c in ('random', 'spatial') for k in range(4)}
RUNS += [dict(model='smt', target=t, split=s, null=n, fixed=True) for t in ('FC', 'UKBB') for s in EXTRA_SPLITS_2 for n in NULLS]
ALL_SPLITS |= EXTRA_SPLITS_2
SEED_SPLITS |= {f'{c[0]}{sd}': [f'{c[0]}{sd}f{k}' for k in range(4)] for sd in EXTRA_SEEDS_2 for c in ('random', 'spatial')}


def measure(target):
    return TARGETS[target] if target in TARGETS else EXTRA_TARGETS[target][0]


def dataset(target):
    return EXTRA_TARGETS[target][1] if target in EXTRA_TARGETS else 'HCP'


def fixed_config(target, null):
    if target in FIXED_TARGET:
        if FIXED_TARGET[target] is None:
            raise SystemExit(f'{target}: fixed config not set yet (read its seed-42 sweeps first)')
        return FIXED_TARGET[target][null]
    return FIXED[null]
INIT_SEED = 1
# hyperparameters the validation sweep chose for each true run (BEST CONFIG in sim/logs/ch4_{smt,blr}_*.out)
TUNED = {0: {'learning_rate': 0.0003, 'aug_prob': 0.0}, 2: {'learning_rate': 0.0003, 'aug_prob': 0.0},
         4: {'learning_rate': 0.0003, 'aug_prob': 0.3, 'lambda_exist': 0.03}, 6: {'learning_rate': 0.0003, 'aug_prob': 0.3, 'lambda_exist': 0.1},
         8: {'lambda_reg': 0.0001}, 10: {'lambda_reg': 0.0001}, 12: {'lambda_reg': 0.0001}, 14: {'lambda_reg': 0.0001}}


def tag(target, split):
    return f'{target}_{split}'


FOLD_TAGS = [f'{t}_{s}' for t in TARGETS for s in FOLD_SPLITS]  # ch4.sbatch STEP=fold --array=0-11
FOLD_TAGS += [f'FC_{s}' for s in EXTRA_SPLITS]                    # extra seeds: --array=12-35 (1, 5, 9)
FOLD_TAGS += FOLD_TAGS_UKBB                                         # UKBB: seed 42 --array=36-43, extra seeds 44-67
FOLD_TAGS += [f'{t}_{s}' for t in ('FC', 'UKBB') for s in EXTRA_SPLITS_2]  # seeds 2-4, 6-8: HCP 68-115, UKBB 116-163


def model_path(model, target, split, null, rel=False):
    return f"{REL if rel else CH4}/cache/models/{target}/{model}_{null}_{split}.pt"


def preds_path(model, target, split, null, rel=False):
    return f"{REL if rel else CH4}/cache/models/{target}/{model}_{null}_{split}_preds.npz"


def simargs(i):
    r = RUNS[i]
    m, (cv, seed, fold) = MODELS[r['model']], ALL_SPLITS[r['split']]
    ds = '' if dataset(r['target']) == 'HCP' else f" --dataset {dataset(r['target'])}"
    if r.get('fixed'):  # extra seeds: fixed config, no sweep; null runs on the true run's train / test regions
        return (f"--model_type {m['model_type']} --connectome_target {measure(r['target'])}{ds} --cv_type {cv} --random_seed {seed} "
                f"--use_folds {fold} --null_model {NULLS[r['null']]} --skip_cv true "
                f"--sweep_config {CH4}/scripts/{m['sweep'][r['target']]} --model_overrides '{json.dumps(fixed_config(r['target'], r['null']))}' "
                f"--save_model {model_path(r['model'], r['target'], r['split'], r['null'], rel=True)} "
                f"--save_preds {preds_path(r['model'], r['target'], r['split'], r['null'], rel=True)} "
                f"--wandb_tags ch4_models ch4_{r['split']} ch4_smt_{r['null']} ch4_extra_seeds"
                + (' --split_from_true' if r['null'] == 'null' else ''))
    if r['null'] == 'rep':  # fixed tuned config, new init; the split keeps random_seed
        return (f"--model_type {m['model_type']} --connectome_target {measure(r['target'])}{ds} --cv_type {cv} --random_seed {seed} "
                f"--use_folds {fold} --null_model none --skip_cv true --init_seed {INIT_SEED} "
                f"--sweep_config {CH4}/scripts/{m['sweep'][r['target']]} --model_overrides '{json.dumps(TUNED[r['source']])}' "
                f"--save_model {model_path(r['model'], r['target'], r['split'], 'rep', rel=True)} "
                f"--save_preds {preds_path(r['model'], r['target'], r['split'], 'rep', rel=True)} "
                f"--wandb_tags ch4_models ch4_{r['split']} ch4_{r['model']}_rep")
    return (f"--model_type {m['model_type']} --connectome_target {measure(r['target'])}{ds} --cv_type {cv} --random_seed {seed} "
            f"--use_folds {fold} --null_model {NULLS[r['null']]} --n_cvs {m['n_cvs'][r['target']]} "
            f"--skip_cv false --sweep_config {CH4}/scripts/{m['sweep'][r['target']]} "
            f"--save_model {model_path(r['model'], r['target'], r['split'], r['null'], rel=True)} "
            f"--save_preds {preds_path(r['model'], r['target'], r['split'], r['null'], rel=True)} "
            f"--wandb_tags ch4_models ch4_{r['split']} ch4_{r['model']}_{r['null']}"
            + (' --split_from_true' if r['null'] == 'null' else ''))  # null runs: same train / test regions as the true run


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'list'
    if cmd == 'simargs':
        print(simargs(int(sys.argv[2])))
    elif cmd == 'predspath':  # ch4.sbatch STEP=train skips runs whose preds exist
        r = RUNS[int(sys.argv[2])]
        print(preds_path(r['model'], r['target'], r['split'], r['null']))
    elif cmd == 'foldtag':
        print(FOLD_TAGS[int(sys.argv[2])])
    else:
        for i, r in enumerate(RUNS):
            p = Path(preds_path(r['model'], r['target'], r['split'], r['null']))  # written after the refit
            print(i, r['model'], r['target'], r['split'], r['null'], 'done' if p.exists() else '-')
