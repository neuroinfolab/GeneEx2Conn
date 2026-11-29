"""Ch9 SC benchmark orchestration: plan, submit, status, backfill (NI_seminar.md §9; runbook in ../README.md).

Every fit runs through sim/sbatch/run_sim.sbatch (the tested Torch launcher) and saves its predictions with save_preds:
  09_full_bench/cache/SC_QSI_INVVOL_MEDLOG/<null>/<model>_<split>_s<seed>_f<fold>.npz
The cache is the source of truth: a run is done when its npz exists. Every submission is appended to
cache/submissions.tsv, so status can tell in-flight from missing and cap retries.

Protocol B: tuned models (SMT, low-rank) run their validation sweep in every run, true and null alike; the null brain
is the spin selected by the seed (seeds 1-9, 42 -> the 10 best spins), shared with FC by construction (D9.1-D9.2).

Modes (per model): 'pack' (several folds share one GPU via run_sim's seed_par axis: SMT 2 folds, low-rank / MLP 4),
'single' (one fold per job, seed_fold axis: the fallback), 'seq' (CPU models: all folds in one job, seed axis).

  python notebooks/NI_talk/09_full_bench/scripts/bench.py plan
  python .../bench.py submit --models smt --seeds 42 --splits random --nulls none --folds 0 1 [--mode single] [--dry-run]
  python .../bench.py status [--seeds 1 2 3 4 42]
  python .../bench.py backfill [--max-attempts 3] [--dry-run]       # resubmit missing, not-in-flight runs (single mode)
Run from the repo root.
"""
import argparse
import csv
import itertools
import os
import re
import shlex
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
S9 = 'notebooks/NI_talk/09_full_bench'
CFG = f'{REPO}/{S9}/scripts/sc_bench.yml'
LAUNCHER = f'{REPO}/sim/sbatch/run_sim.sbatch'
TARGET = os.environ.get('CH9_TARGET', 'SC_QSI_INVVOL_MEDLOG')  # CH9_TARGET=FC: HCP FC at the Ch4 splits (qualitative)
SFT = os.environ.get('CH9_SPLIT_FROM_TRUE') == '1'  # SC side runs (qualitative): spin nulls on the true run's regions
CACHE_NAME = TARGET + ('_sft' if SFT and TARGET == 'SC_QSI_INVVOL_MEDLOG' else '')
CACHE = REPO / S9 / 'cache' / CACHE_NAME
SUBMISSIONS = REPO / S9 / 'cache' / ('submissions.tsv' if CACHE_NAME == 'SC_QSI_INVVOL_MEDLOG' else f'submissions_{CACHE_NAME}.tsv')
SPLIT_FROM_TRUE = CACHE_NAME != 'SC_QSI_INVVOL_MEDLOG'  # side runs: spin nulls on the true run's regions (Ch4 D4.7)
SEEDS_DEV, SEEDS_ALL = [1, 2, 3, 4, 42], [1, 2, 3, 4, 5, 6, 7, 8, 9, 42]
SPLITS, NULLS, FOLDS = ['random', 'spatial'], ['none', 'spin'], [0, 1, 2, 3]
GPU_ACCOUNTS = os.environ.get('CH9_GPU_ACCOUNTS', 'torch_pr_59_tandon_advanced torch_pr_59_general').split()  # env override pins accounts
CPU_ACCOUNT = 'torch_pr_59_tandon_advanced'
SMT_SWEEP = f'{REPO}/{S9}/scripts/smt_sc_sweep.yml'
LOWRANK_SWEEP = f'{REPO}/notebooks/NI_talk/05_sc_prediction/scripts/bilinear_lowrank_sc_sweep.yml'

# name: model_type, features, sim_run flags, GPU?, pack size (folds per GPU; 0 = CPU seq), (cpus, mem, time) packed /
# single. Ordered top-down (most complex first): the smoke stage tests in this order. Times from the Ch5 runs.
MODELS = {
    'smt':     dict(model_type='shared_transformer', feats='transcriptome', gpu=True, pack=2,
                    flags=f'--skip_cv false --n_cvs 3 --sweep_config {SMT_SWEEP}',
                    res_pack=(8, '112G', '1:50:00'), res_single=(4, '64G', '1:15:00')),     # ~35 min alone
    'lowrank': dict(model_type='bilinear_lowrank', feats='transcriptome', gpu=True, pack=2,
                    flags=f'--skip_cv false --n_cvs 8 --sweep_config {LOWRANK_SWEEP}',
                    res_pack=(8, '128G', '1:50:00'), res_single=(4, '64G', '1:15:00')),     # ~30 min alone; ~35-40 GB/proc (4/GPU OOMed at 134 GB)
    'mlp':     dict(model_type='dynamic_mlp', feats='transcriptome', gpu=True, pack=2, flags='--skip_cv true',
                    res_pack=(8, '128G', '0:50:00'), res_single=(4, '64G', '0:30:00')),     # ~9 min alone; 4/GPU OOMed at 128G
    'cm':      dict(model_type='bilinear_CM', feats='transcriptome', gpu=False, pack=0, flags='--skip_cv true',
                    res_pack=(8, '64G', '1:00:00'), res_single=(8, '64G', '0:30:00')),      # ~4 min per fold
    'decay':   dict(model_type='exponential_decay', feats='euclidean', gpu=False, pack=0, flags='--skip_cv true',
                    res_pack=(4, '48G', '0:40:00'), res_single=(4, '48G', '0:20:00')),
    'cge':     dict(model_type='cge', feats='transcriptome_PCA_95var', gpu=False, pack=0, flags='--skip_cv true',  # Simulation's PCA key
                    res_pack=(4, '48G', '0:40:00'), res_single=(4, '48G', '0:20:00')),
}
RUN_RE = re.compile(r'(?P<model>[a-z]+)_(?P<cv>random|spatial)_s(?P<seed>\d+)_f(?P<fold>\d)$')
_acct = itertools.count()
LOCK = REPO / S9 / 'cache' / 'DRIVER.lock'


def check_driver(driver):
    """submit / backfill only for the session named in cache/DRIVER.lock (one driver; status stays open)."""
    owner = LOCK.read_text().split()[0] if LOCK.exists() else None
    if owner is None or driver != owner:
        sys.exit(f'refused: {LOCK} names driver {owner!r}; pass --driver <that name> (only the driving session submits)')


def out_path(model, null):
    return f'{S9}/cache/{CACHE_NAME}/{null}/{model}_{{cv}}_s{{seed}}_f{{fold}}.npz'


def sim_args(model, cv, null):
    m = MODELS[model]
    return (f"--model_type {m['model_type']} --feature_type {m['feats']} {m['flags']} --cv_type {cv} "
            f"--null_model {null} --connectome_target {TARGET} --wandb_tags ch9_{model} null_{null} "
            f"--save_preds {out_path(model, null)}" + (' --split_from_true' if SPLIT_FROM_TRUE and null != 'none' else ''))


def sbatch(name, model, cv, null, seeds, folds, mode, axis, env, array, account, res, gpu, dry, extra=''):
    cpus, mem, wall = res
    cmd = ['sbatch', '--parsable', f'--account={account}', f'--job-name=ch9_{model}', f'--array={array}',
           f'--cpus-per-task={cpus}', f'--mem={mem}', f'--time={wall}',
           '--export=ALL,PYTHONUNBUFFERED=1,' + ','.join(f'{k}={v}' for k, v in env.items())]
    if gpu:
        cmd.append('--gres=gpu:1')
    cmd += [LAUNCHER, CFG, axis, *shlex.split(sim_args(model, cv, null) + extra)]
    print(f'[{model} {cv} {null} seeds={seeds} folds={folds} {mode} @{account.split("_")[-1]}] ' +
          ' '.join(shlex.quote(c) for c in cmd[:9]) + ' ...')
    if dry:
        return None
    out = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if out.returncode:
        print('   sbatch failed:', out.stderr.strip())
        return None
    job = out.stdout.strip().split(';')[0]
    SUBMISSIONS.parent.mkdir(parents=True, exist_ok=True)
    new = not SUBMISSIONS.exists()
    with open(SUBMISSIONS, 'a', newline='') as fh:
        w = csv.writer(fh, delimiter='\t')
        if new:
            w.writerow(['job', 'time', 'model', 'cv', 'null', 'seeds', 'folds', 'mode', 'account'])
        w.writerow([job, time.strftime('%Y-%m-%d %H:%M'), model, cv, null, ' '.join(map(str, seeds)),
                    ' '.join(map(str, folds)), mode, account])
    print('   job', job)
    return job


def todo_groups(model, cv, null, seeds, folds, skip):
    """{folds tuple: [seeds]} still needed (skip: finished or in-flight runs)."""
    groups = defaultdict(list)
    for sd in seeds:
        need = tuple(f for f in folds if (model, cv, null, sd, f) not in skip)
        if need:
            groups[need].append(sd)
    return groups


def submit(models, splits, nulls, seeds, folds, mode=None, dry=False, skip_done=False):
    skip = (done_runs() | in_flight_and_attempts()[0]) if skip_done else set()
    for model in models:
        m = MODELS[model]
        mode_m = mode or ('seq' if not m['gpu'] else 'pack')
        for cv, null in itertools.product(splits, nulls):
            account = GPU_ACCOUNTS[next(_acct) % len(GPU_ACCOUNTS)] if m['gpu'] else CPU_ACCOUNT
            if skip_done and mode_m in ('pack', 'seq'):  # split into groups that need the same folds
                for need, sds in todo_groups(model, cv, null, seeds, folds, skip).items():
                    submit([model], [cv], [null], sds, list(need), mode_m, dry, skip_done=False)
                continue
            seeds_s = ' '.join(map(str, seeds))
            if mode_m == 'pack':     # seed_par: array over seeds, PAR_FOLDS concurrently on one GPU
                for chunk in [folds[i:i + m['pack']] for i in range(0, len(folds), m['pack'])]:
                    sbatch('', model, cv, null, seeds, chunk, 'pack', 'seed_par',
                           dict(SEEDS=seeds_s, PAR_FOLDS=' '.join(map(str, chunk))), f'0-{len(seeds) - 1}',
                           account, m['res_pack'], m['gpu'], dry)
                    account = GPU_ACCOUNTS[next(_acct) % len(GPU_ACCOUNTS)]
            elif mode_m == 'single':  # seed_fold: one fold per task (fallback / backfill)
                sbatch('', model, cv, null, seeds, folds, 'single', 'seed_fold',
                       dict(SEEDS=seeds_s, FOLDS=' '.join(map(str, folds))), f'0-{len(seeds) * len(folds) - 1}',
                       account, m['res_single'], m['gpu'], dry)
            else:                    # seq (CPU): one job per seed, folds in sequence
                sbatch('', model, cv, null, seeds, folds, 'seq', 'seed', dict(SEEDS=seeds_s),
                       f'0-{len(seeds) - 1}', account, m['res_pack'], m['gpu'], dry,
                       extra=' --use_folds ' + ' '.join(map(str, folds)))


def expected(models, seeds):
    return {(mo, cv, nu, s, f) for mo in models for cv in SPLITS for nu in NULLS for s in seeds for f in FOLDS}


def done_runs():
    out = set()
    for nu in NULLS:
        for p in (CACHE / nu).glob('*.npz'):
            m = RUN_RE.match(p.stem)
            if m:
                out.add((m['model'], m['cv'], nu, int(m['seed']), int(m['fold'])))
    return out


def submissions():
    if not SUBMISSIONS.exists():
        return []
    with open(SUBMISSIONS) as fh:
        return list(csv.DictReader(fh, delimiter='\t'))


def in_flight_and_attempts():
    live = set(subprocess.run(['squeue', '-h', '-u', subprocess.run(['whoami'], capture_output=True, text=True)
                               .stdout.strip(), '-o', '%F'], capture_output=True, text=True).stdout.split())
    flight, attempts = set(), Counter()
    for r in submissions():
        runs = {(r['model'], r['cv'], r['null'], int(s), int(f)) for s in r['seeds'].split() for f in r['folds'].split()}
        for run in runs:
            attempts[run] += 1
        if r['job'] in live:
            flight |= runs
    return flight, attempts


def status(models, seeds, quiet=False):
    exp, done = expected(models, seeds), done_runs()
    flight, attempts = in_flight_and_attempts()
    missing = exp - done
    if not quiet:
        print(f'{len(exp & done)}/{len(exp)} runs done; {len(missing & flight)} in flight; '
              f'{len(missing - flight)} missing and not in flight')
        rows = defaultdict(lambda: [0, 0, 0])
        for run in exp:
            k = run[:3]
            rows[k][0] += run in done
            rows[k][1] += run in (missing & flight)
            rows[k][2] += 1
        print(f"{'model':8s} {'split':8s} {'null':5s}  done/total  in-flight")
        for k in sorted(rows, key=lambda k: (list(MODELS).index(k[0]), k[1], k[2])):
            d, fl, tot = rows[k]
            print(f'{k[0]:8s} {k[1]:8s} {k[2]:5s}  {d:3d}/{tot:<3d}      {fl}')
    return missing - flight, attempts


def backfill(models, seeds, max_attempts, dry):
    todo, attempts = status(models, seeds, quiet=True)
    give_up = {r for r in todo if attempts[r] >= max_attempts}
    if give_up:
        print(f'{len(give_up)} runs reached {max_attempts} attempts, not resubmitted (check their logs):')
        for r in sorted(give_up):
            print('   ', r)
    groups = defaultdict(list)  # one single-mode submission per (model, split, null, seed)
    for mo, cv, nu, s, f in sorted(todo - give_up):
        groups[(mo, cv, nu, s)].append(f)
    if not groups:
        print('nothing to backfill')
    for (mo, cv, nu, s), fl in groups.items():
        submit([mo], [cv], [nu], [s], fl, mode='single', dry=dry)


def plan(seeds):
    n = len(seeds) * len(SPLITS) * len(NULLS) * len(FOLDS)
    print(f'target {TARGET}; seeds {seeds}; {len(SPLITS)} splits x {len(NULLS)} nulls x {len(FOLDS)} folds '
          f'= {n} runs per model, {n * len(MODELS)} in total')
    for name, m in MODELS.items():
        kind = f"GPU, {m['pack']} folds per job" if m['gpu'] else 'CPU, folds in sequence'
        jobs = n // (m['pack'] or len(FOLDS))
        print(f"  {name:8s} {m['model_type']:20s} [{m['feats']}] {kind}: {jobs} jobs; {m['flags'][:60]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=['plan', 'submit', 'status', 'backfill', 'lock'])
    ap.add_argument('--models', nargs='+', default=list(MODELS), choices=list(MODELS))
    ap.add_argument('--seeds', nargs='+', type=int, default=SEEDS_DEV)
    ap.add_argument('--splits', nargs='+', default=SPLITS, choices=SPLITS)
    ap.add_argument('--nulls', nargs='+', default=NULLS, choices=NULLS)
    ap.add_argument('--folds', nargs='+', type=int, default=FOLDS)
    ap.add_argument('--mode', choices=['pack', 'single', 'seq'])
    ap.add_argument('--max-attempts', type=int, default=3)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--driver', help='session name holding cache/DRIVER.lock (required for submit / backfill)')
    ap.add_argument('--skip-done', action='store_true', help='submit only runs not finished and not in flight')
    a = ap.parse_args()
    if a.action == 'plan':
        plan(a.seeds)
    elif a.action == 'lock':  # claim the driver role (refuses if another name holds it)
        if LOCK.exists() and LOCK.read_text().split()[0] != a.driver:
            sys.exit(f'{LOCK} is held by {LOCK.read_text().split()[0]}; remove it by hand to transfer')
        LOCK.write_text(f'{a.driver} {time.strftime("%Y-%m-%d %H:%M")}\n')
        print(f'driver lock: {a.driver}')
    elif a.action == 'submit':
        if not a.dry_run:
            check_driver(a.driver)
        submit(a.models, a.splits, a.nulls, a.seeds, a.folds, a.mode, a.dry_run, a.skip_done)
    elif a.action == 'status':
        status(a.models, a.seeds)
    else:
        if not a.dry_run:
            check_driver(a.driver)
        backfill(a.models, a.seeds, a.max_attempts, a.dry_run)


if __name__ == '__main__':
    sys.exit(main())
