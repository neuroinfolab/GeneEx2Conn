"""Ch6 production benchmark orchestration (NI_seminar.md §6, 6-run plan): submit and status.

Runs MouseSimulation (run_mouse_bench.py) through run_mouse_bench.sbatch; every fit saves its predictions:
  06_mouse_prediction/cache/bench/runs/<target>/<model>_<cv>_s<seed>_f<fold>.npz
A run is done when its npz exists; submissions are appended to cache/bench/submissions.tsv.
Targets: FC_MOUSE (7-fold), SC_MOUSE (10-fold, main), SC_MOUSE_COMM (10-fold). Seed 42; random CV (production) and
spatial CV (--cv spatial; repo SpatialCVSplit blocks, same fold counts) for the final SC bench.
Models: smt (plain MSE SMT) and smt_eh (SMT-EH = SMT with an existence head, D6.9: two_part_smt.TwoPartSMT form 'all'; both GPU, one fold
per array task; smt 4-trial lr x depth sweep, smt_eh 12-trial lr x depth x lambda_exist), lowrank (GPU, sweep), cm (full bilinear CM, CPU, closed form), decay and
cge_pc / cge_srs (CPU, all folds in one job; closed form, skip_cv).
The final bench mirrors the human Ch9 bars (cge, decay, cm, lowrank, smt; no MLP), with smt_eh (SMT-EH) as the SMT.
--nice N lowers priority (used while Ch9 ran); GPU array folds are dealt across the two GPU accounts.
--qual: 5-fold CV runs for the qualitative held-out views (cache/bench/qual5/), in the Ch9 qual style.
Only the Ch6 driver submits (cache/bench/DRIVER.lock; --driver <session name>).
  python notebooks/NI_talk/06_mouse_prediction/scripts/mouse_bench.py submit --targets SC_MOUSE --models smt --folds 0
  python .../mouse_bench.py status
Run from the repo root.
"""
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
S6 = 'notebooks/NI_talk/06_mouse_prediction'
SCRIPTS = f'{REPO}/{S6}/scripts'
CFG = f'{SCRIPTS}/mouse_bench.yml'
LAUNCHER = f'{SCRIPTS}/run_mouse_bench.sbatch'
RUNS = REPO / S6 / 'cache/bench/runs'
SUBMISSIONS = REPO / S6 / 'cache/bench/submissions.tsv'
SEED = 42
ACCOUNTS = ['torch_pr_59_tandon_advanced', 'torch_pr_59_general']
LOCK = REPO / S6 / 'cache/bench/DRIVER.lock'
N_FOLDS = {'FC_MOUSE': 7, 'SC_MOUSE': 10, 'SC_MOUSE_COMM': 10}
DECAY = {  # mouse-scale curve_fit start values / bounds (lambda in mm; human starts are 10-20 mm)
    'FC': {'fit_p0': [0.0, 2.0], 'fit_bounds': [[-1, 0.05], [1, 50]]},
    'SC': {'fit_p0': [0.0, 2.0, 1.0], 'fit_bounds': [[0, 0.05, 0], [1, 50, 5]]},
}
MODELS = {  # name: model_type, features, flags(target), GPU, per-fold array, (cpus, mem, time)
    'smt': dict(model_type='shared_transformer', feats='transcriptome', gpu=True, array=True, res=(4, '48G', '1:30:00'),
                flags=lambda t: f'--skip_cv false --n_cvs 4 --sweep_config {SCRIPTS}/smt_mouse_sweep.yml'),
    'smt_eh': dict(model_type='shared_transformer_two_part', feats='transcriptome', gpu=True, array=True,
                  res=(4, '48G', '4:00:00'),  # 12 trials + final fit, ~1 h; 4 h wall for slow nodes
                  flags=lambda t: f'--skip_cv false --n_cvs 12 --sweep_config {SCRIPTS}/smt_two_head_mouse_sweep.yml'),
    'cm': dict(model_type='bilinear_CM', feats='transcriptome', gpu=False, array=False, res=(8, '64G', '2:00:00'),
               flags=lambda t: '--skip_cv true'),
    'lowrank': dict(model_type='bilinear_lowrank', feats='transcriptome', gpu=True, array=True, res=(4, '48G', '1:30:00'),
                    flags=lambda t: ('--skip_cv false --n_cvs 6' if t.startswith('FC') else
                                     f'--skip_cv false --n_cvs 8 --sweep_config {SCRIPTS}/lowrank_mouse_sc_sweep.yml')),  # directed: rank x lambda
    'decay': dict(model_type='exponential_decay', feats='euclidean', gpu=False, array=False, res=(4, '16G', '0:30:00'),
                  flags=lambda t: "--skip_cv true --model_overrides '" + json.dumps(DECAY[t[:2]]) + "'"),
    'cge_pc': dict(model_type='cge', feats='transcriptome_PCA_95var', gpu=False, array=False, res=(4, '16G', '0:30:00'),
                   flags=lambda t: '--skip_cv true'),
    'cge_srs': dict(model_type='cge', feats='transcriptome', gpu=False, array=False, res=(4, '16G', '0:30:00'),
                    flags=lambda t: '--skip_cv true'),
}


QUAL_FOLDS = 5  # qualitative runs (--qual): 5-fold CV, ~42 held-out regions per block; saved under cache/bench/qual5/
QUAL = REPO / S6 / 'cache/bench/qual5'


def out_path(target, model, qual=False):
    return f"{S6}/cache/bench/{'qual5' if qual else 'runs'}/{target}/{model}_{{cv}}_s{{seed}}_f{{fold}}.npz"


def mb_args(target, model, cv, qual=False):
    m = MODELS[model]
    return (f"{CFG} --connectome_target {target} --model_type {m['model_type']} --feature_type {m['feats']} "
            f"{m['flags'](target)} --cv_type {cv} --random_seed {SEED} "
            f"--wandb_tags ch6_{model} ch6_{target}{' ch6_qual5' if qual else ''} --save_preds {out_path(target, model, qual)}")


def check_driver(driver):
    owner = LOCK.read_text().split()[0] if LOCK.exists() else None
    if owner is None or driver != owner:
        raise SystemExit(f'submit is for the Ch6 driver only ({LOCK}: {owner}); pass --driver <your session name>')


def done(target, model, cv, f, qual=False):
    return ((QUAL if qual else RUNS) / target / f'{model}_{cv}_s{SEED}_f{f}.npz').exists()


def submit(targets, models, folds, dry, tag='', cv='random', skip_done=True, qual=False, nice=0):
    k = 0
    for target in targets:
        for model in models:
            m = MODELS[model]
            nf = QUAL_FOLDS if qual else N_FOLDS[target]
            fl = [f for f in (folds or range(nf)) if f < nf]
            if skip_done:
                fl = [f for f in fl if not done(target, model, cv, f, qual)]
            if not fl:
                print(f'[{target} {model} {cv}] done')
                continue
            cpus, mem, wall = m['res']
            # GPU arrays: folds dealt across the GPU accounts (one array per account); CPU: one job
            groups = [fl[i::len(ACCOUNTS)] for i in range(len(ACCOUNTS))] if (m['gpu'] and m['array']) else [fl]
            for gi, fg in enumerate(g for g in groups if g):
                cmd = ['sbatch', '--parsable', f'--job-name=ch6_{model}{tag}', f'--cpus-per-task={cpus}', f'--mem={mem}',
                     f'--time={wall}', f'--nice={nice}', '--export=ALL,PYTHONUNBUFFERED=1']
                env = dict(MB_ARGS=mb_args(target, model, cv, qual), FOLDS=' '.join(map(str, fg)))
                if qual:
                  env['MOUSE_N_FOLDS'] = str(QUAL_FOLDS)
                if m['gpu']:
                  cmd += ['--gres=gpu:1', f'--account={ACCOUNTS[(k + gi) % len(ACCOUNTS)]}']
                if m['array']:
                  cmd.append(f'--array=0-{len(fg) - 1}')
                cmd.append(LAUNCHER)
                print(f'[{target} {model} {cv} folds={fg}]')
                if dry:
                  print('  ', ' '.join(cmd), '\n   MB_ARGS=', env['MB_ARGS'])
                  continue
                import os
                out = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env={**os.environ, **env})
                if out.returncode:
                  print('   sbatch failed:', out.stderr.strip())
                  continue
                job = out.stdout.strip().split(';')[0]
                log(job, target, model, cv, qual, fg)
            k += 1


def log(job, target, model, cv, qual, fl):
    SUBMISSIONS.parent.mkdir(parents=True, exist_ok=True)
    new = not SUBMISSIONS.exists()
    with open(SUBMISSIONS, 'a', newline='') as fh:
        w = csv.writer(fh, delimiter='\t')
        if new:
            w.writerow(['job', 'time', 'target', 'model', 'folds'])
        name = f'{model}:{cv}' + (':qual5' if qual else '') if (cv != 'random' or qual) else model
        w.writerow([job, time.strftime('%Y-%m-%d %H:%M'), target, name, ' '.join(map(str, fl))])
    print('   job', job)


def status():
    for cv in ('random', 'spatial'):
        for target, nf in N_FOLDS.items():
            row = [f'{model} {sum(done(target, model, cv, f) for f in range(nf))}/{nf}' for model in MODELS]
            print(f'{cv:8s}{target:14s}', ' | '.join(row))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['submit', 'status'])
    ap.add_argument('--targets', nargs='+', default=list(N_FOLDS))
    ap.add_argument('--models', nargs='+', default=list(MODELS))
    ap.add_argument('--folds', nargs='+', type=int)
    ap.add_argument('--tag', default='')
    ap.add_argument('--cv', choices=['random', 'spatial'], default='random')
    ap.add_argument('--driver', help='session name; must match cache/bench/DRIVER.lock to submit')
    ap.add_argument('--nice', type=int, default=0, help='sbatch --nice (1000 while another chapter has priority)')
    ap.add_argument('--qual', action='store_true', help='5-fold qualitative runs (cache/bench/qual5/)')
    ap.add_argument('--no-skip-done', action='store_true', help='resubmit folds whose npz already exists')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    if a.mode == 'submit':
        if not a.dry_run:
            check_driver(a.driver)
        submit(a.targets, a.models, a.folds, a.dry_run, a.tag, a.cv, not a.no_skip_done, a.qual, a.nice)
    else:
        status()
