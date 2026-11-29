"""Ch6 two-part SMT test on SC_MOUSE (directed W p < 0.05), all 10 random-CV test folds, pooled.
(Started as a fold-1-only test; fold 1 has 21 test regions = 420 pairs with only 14 edges, too few to choose a model,
so every config now runs all folds; one job per config runs its missing folds in sequence.)

All runs share the plain SMT's fixed architecture / optimiser (4 layers x 4 heads, lr 3e-4, 70 epochs, no augmentation;
--skip_cv true), so only the loss differs:
  mse                plain SMT, MSE on all pairs (control under the identical fixed config)
  twohead_l0.1       repo two-head form: MSE on all pairs + 0.1 BCE (Ch5 D5.6), existence labels from the target
  twopart_l{λ}_pw{w} two-part: MSE on existing edges + λ BCE(pos_weight w); prediction = p(edge) x strength
                     λ in {0.1, 1}, w in {1, 4, 14} (14 ~ non-edge / edge ratio)
Predictions: cache/bench/two_part/<name>_random_s42_f<k>.npz (the strength head as {split}_strength, p(edge) as
{split}_exist_prob). Report: tables/ch6_two_part_test.csv, metrics on the test pairs pooled over the folds present:
  pearson / r2           of the prediction (p x s for two-part) over all pairs
  auroc / auprc          edge existence, scored by p(edge) where a head exists, else the prediction
  recall_at_density      fraction of true edges among the top-k scores, k = number of true edges (= precision at k)
  pearson_pos            r on existing edges, of the prediction; pearson_pos_strength: of the strength head
  mean_pred_pos / mean_true_pos   level of the prediction on existing edges vs the truth (shrinkage check)
  *_fold_sd              SD over the folds of AUROC / AUPRC / strength-head r on edges (noise scale for comparisons)
The tuned plain SMT from the benchmark (runs/SC_MOUSE/smt_random_s42_f<k>.npz) is added as 'smt_bench'.
Jobs are submitted with --nice so the Ch9 queue goes first.

  python notebooks/NI_talk/06_mouse_prediction/scripts/two_part_test.py submit [--dry-run]
  python .../two_part_test.py report
Run from the repo root.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
S6 = 'notebooks/NI_talk/06_mouse_prediction'
SCRIPTS = f'{REPO}/{S6}/scripts'
OUT = REPO / S6 / 'cache/bench/two_part'
FOLDS = tuple(range(10))
TARGET = 'SC_MOUSE'


def configs():
    out = {'mse': ('shared_transformer', 'smt_mouse_sweep.yml', {}),
           'twohead_l0.1': ('shared_transformer_two_part', 'smt_two_part_mouse.yml',
                            dict(two_part_form='all', lambda_exist=0.1, pos_weight=1.0))}
    for lam in (0.1, 1.0):
        for w in (1.0, 4.0, 14.0):
            out[f'twopart_l{lam:g}_pw{w:g}'] = ('shared_transformer_two_part', 'smt_two_part_mouse.yml',
                                                dict(two_part_form='pos', lambda_exist=lam, pos_weight=w))
    return out


def submit(dry):
    for name, (mtype, cfg, ov) in configs().items():
        todo = [k for k in FOLDS if not (OUT / f'{name}_random_s42_f{k}.npz').exists()]
        if not todo:
            print(f'[{name}] done, skipped')
            continue
        args = (f"{SCRIPTS}/mouse_bench.yml --connectome_target {TARGET} --model_type {mtype} --feature_type transcriptome "
                f"--skip_cv true --sweep_config {SCRIPTS}/{cfg} --cv_type random --random_seed 42 "
                f"--wandb_tags ch6_two_part ch6_{name} --save_preds {S6}/cache/bench/two_part/{name}_{{cv}}_s{{seed}}_f{{fold}}.npz")
        if ov:
            args += " --model_overrides '" + json.dumps(ov) + "'"
        cmd = ['sbatch', '--parsable', f'--job-name=ch6_2p_{name}', '--cpus-per-task=4', '--mem=48G',
               f'--time={max(1, round(0.25 * len(todo) + 0.6))}:00:00', '--nice=1000', '--gres=gpu:1', '--export=ALL,PYTHONUNBUFFERED=1', f'{SCRIPTS}/run_mouse_bench.sbatch']
        print(f'[{name}] {mtype} {ov} folds {todo}')
        if dry:
            print('   MB_ARGS=', args)
            continue
        r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env={**os.environ, 'MB_ARGS': args, 'FOLDS': ' '.join(map(str, todo))})
        if r.returncode:
            print('   sbatch failed:', r.stderr.strip())
            continue
        job = r.stdout.strip().split(';')[0]
        sub = REPO / S6 / 'cache/bench/submissions.tsv'
        with open(sub, 'a', newline='') as fh:
            csv.writer(fh, delimiter='\t').writerow([job, time.strftime('%Y-%m-%d %H:%M'), TARGET, f'two_part:{name}', ' '.join(map(str, todo))])
        print('   job', job)


def report():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import numpy as np
    import pandas as pd
    from scipy import stats
    from _shared import paths
    from _shared.sc_metrics import auprc, auroc

    ch = paths.chapter_dir(6)
    runs = {n: [OUT / f'{n}_random_s42_f{k}.npz' for k in FOLDS] for n in configs()}
    runs['smt_bench'] = [ch / f'cache/bench/runs/{TARGET}/smt_random_s42_f{k}.npz' for k in FOLDS]
    rows = []
    for name, ps in runs.items():
        zs = [np.load(p, allow_pickle=True) for p in ps if p.exists()]
        if not zs:
            rows.append(dict(model=name, status='missing'))
            continue
        cat = lambda key: np.concatenate([z[key] for z in zs])  # noqa: E731
        y, pred = cat('test_true'), cat('test_pred')
        e = y > 0
        score = cat('test_exist_prob') if 'test_exist_prob' in zs[0] else pred
        k = int(e.sum())
        top = np.argsort(-score, kind='stable')[:k]
        r = dict(model=name, status='done', n_folds=len(zs), n_pairs=len(y), n_edges=k, pearson=stats.pearsonr(y, pred)[0],
                 r2=1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2), auroc=auroc(e, score), auprc=auprc(e, score),
                 recall_at_density=e[top].mean(), pearson_pos=stats.pearsonr(y[e], pred[e])[0],
                 mean_pred_pos=pred[e].mean(), mean_true_pos=y[e].mean(), mean_pred_neg=pred[~e].mean())
        if 'test_strength' in zs[0]:
            r['pearson_pos_strength'] = stats.pearsonr(y[e], cat('test_strength')[e])[0]
        per = []  # fold-to-fold spread (each fold has ~14-40 edges, so per-fold values are noisy; SD only)
        for z in zs:
            yf = z['test_true']
            ef = yf > 0
            sf = z['test_exist_prob'] if 'test_exist_prob' in z else z['test_pred']
            d = dict(auroc=auroc(ef, sf), auprc=auprc(ef, sf))
            if 'test_strength' in z and ef.sum() > 2:
                d['pearson_pos_strength'] = stats.pearsonr(yf[ef], z['test_strength'][ef])[0]
            per.append(d)
        r.update({f'{c}_fold_sd': v for c, v in pd.DataFrame(per).std().items()})
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_csv(ch / 'tables/ch6_two_part_test.csv', index=False, float_format='%.4f')
    print(f'{TARGET} test folds pooled')
    print(tab.round(3).to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['submit', 'report'])
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    submit(a.dry_run) if a.mode == 'submit' else report()
