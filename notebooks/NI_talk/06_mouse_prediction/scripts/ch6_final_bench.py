"""Ch6 within-mouse SC benchmark (D6.9): bars per metric, table and held-out reconstructions, in the Ch9 style.

Target SC_MOUSE: directed W at p < 0.05, scaled log; 211 Oh regions; edge exists = W > 0 (6.7% of pairs).
Models (Ch9 order and family colours, 09_full_bench/scripts/ch9_report.py; no MLP):
  CGE (SRS: Pearson r of the SRS-normalised expression) | Exp. Decay | CM (full bilinear) | CM (Low-rank) |
  SMT-EH = SMT with an existence head (run name smt_eh; strength MSE on all pairs + lambda BCE, D6.9)
SMT-EH's AUROC / AUPRC come from its existence head, its r / positive r from the prediction head (as the human
two-head SMT, Ch9 / D5.6; same loss form). Every other model uses its single output for all four metrics.
Metrics (D6.9): Pearson r (all test pairs), positive r (Pearson r over test pairs that are true edges), AUROC, AUPRC.
Splits: random and spatial CV at 10 and 5 folds (both reported; 5-fold = ~4x the held-out edges per fold) (MouseSimulation; spatial = repo SpatialCVSplit, 10 blocks of 21-22 regions),
seed 42; bars = mean over folds, error bars = SD over folds (n = 10). AUPRC chance = test-pair edge density, drawn as
a dotted line (random ~0.07; spatial blocks are local, ~0.16). No null overlay yet (no mouse null run).
Hyperparameters: tuned models choose their setting per outer fold on one inner validation fold (repo default, as the
human Ch9 runs): SMT-EH lr {1e-4, 3e-4} x layers {2, 4} x lambda_exist {0.03, 0.1, 0.3} (12); CM low-rank rank x lambda_reg x shared weights (16).
CGE, decay and CM are closed form.

Inputs (mouse_bench.py): cache/bench/runs/SC_MOUSE/<model>_<cv>_s42_f<k>.npz (10-fold bench) and
cache/bench/qual5/SC_MOUSE/<model>_<cv>_s42_f<k>.npz (5-fold runs for the held-out views, ~42 regions per block).
Outputs:
  tables/ch6_bench_sc_runs.csv     one row per run and fold (bench and qual5), the four metrics + n pairs / edges +
                                   asymmetry (mean |p_ij - p_ji| / mean |p|; 0 = symmetric; CM low-rank is forced directed)
  tables/ch6_bench_sc_table.csv    mean ± SD over folds per fold count x split x model, the four metrics
  figures/bench/ch6_bench_sc_k<10|5>_<split>_<metric>.png   one bar chart per fold count x split x metric (16);
      AUPRC bars also print AUPRC / chance (test edge density), so random and spatial are comparable
  figures/qual/ch6_qual_sc_<split>.png   held-out block (test x test regions, region order) per model + target, at
      one fold of the 5-fold split: random f0; spatial = the block whose edge density is closest to the whole matrix

  python notebooks/NI_talk/06_mouse_prediction/scripts/ch6_final_bench.py
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '09_full_bench/scripts'))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from scipy import stats  # noqa: E402

from _shared import paths, style  # noqa: E402
from _shared.sc_metrics import auprc, auroc  # noqa: E402
import ch9_report as rep  # noqa: E402  (read-only reuse: Ch9 order, names, family colours)

CH = paths.chapter_dir(6)
TARGET = 'SC_MOUSE'
SRC = {'bench': CH / 'cache/bench/runs' / TARGET, 'qual5': CH / 'cache/bench/qual5' / TARGET}
RUN_RE = re.compile(r'(?P<model>.+)_(?P<cv>random|spatial)_s(?P<seed>\d+)_f(?P<fold>\d+)$')
RUNS = {'cge_srs': 'cge', 'decay': 'decay', 'cm': 'cm', 'lowrank': 'lowrank', 'smt_eh': 'smt'}  # run name -> Ch9 name
ORDER = [m for m in rep.ORDER if m != 'mlp']
NAME = {**rep.NAME, 'cge': 'CGE (SRS)', 'smt': 'SMT-EH'}
METRICS = [('pearson', 'Pearson r', (0.0, 0.6)), ('pearson_pos', 'positive r (true edges)', (-0.2, 0.6)),
           ('auroc', 'AUROC (edge exists)', (0.5, 1.0)), ('auprc', 'AUPRC (edge exists)', (0.0, 0.6))]
SPLIT = {'random': 'random CV', 'spatial': 'spatial CV'}
KFOLD = {'bench': 10, 'qual5': 5}  # saved-run sets: 10-fold bench and the 5-fold runs (bench + held-out views)


def four(y, p, score):
    e = y > 0
    return dict(pearson=stats.pearsonr(y, p)[0], pearson_pos=stats.pearsonr(y[e], p[e])[0],
                auroc=auroc(e, score), auprc=auprc(e, score), n_pairs=len(y), n_edges=int(e.sum()))


def load_runs():
    rows = []
    for src, d in SRC.items():
        for f in sorted(d.glob('*.npz')):
            m = RUN_RE.match(f.stem)
            if not m or m['model'] not in RUNS:
                continue
            z = np.load(f, allow_pickle=True)
            y, p = z['test_true'], z['test_pred']
            score = z['test_exist_prob'] if 'test_exist_prob' in z.files else p  # SMT-EH: existence head
            D = {(int(i), int(j)): v for (i, j), v in zip(z['test_pairs'], p)}  # directedness check
            asym = np.nanmean([abs(v - D.get((j, i), np.nan)) for (i, j), v in D.items()]) / np.mean(np.abs(p))
            rows.append(dict(src=src, run=m['model'], model=RUNS[m['model']], cv=m['cv'], fold=int(m['fold']),
                             **four(y, p, score), asymmetry=asym))
    return pd.DataFrame(rows)


def table(df):
    b = df.assign(k=df.src.map(KFOLD))
    g = b.groupby(['k', 'cv', 'model'])
    cols = [m for m, _, _ in METRICS]
    t = g[cols].agg(['mean', 'std'])
    out = pd.DataFrame({c: [f'{a:.3f} ± {s:.3f}' for a, s in zip(t[(c, 'mean')], t[(c, 'std')])] for c in cols},
                       index=t.index)
    out['n_folds'] = g.size()
    out = out.reset_index()
    out['order'] = out.model.map({m: i for i, m in enumerate(ORDER)})
    out = out.sort_values(['k', 'cv', 'order']).drop(columns='order')
    out['model'] = out.model.map(NAME)
    return out


def fig_bar(df, src, cv, metric, label, lim, colors):
    d = df[(df.src == src) & (df.cv == cv)]
    fig, ax = plt.subplots(figsize=(8, 7.5))
    stat = [(m, d[d.model == m][metric]) for m in ORDER]
    for i, (m, v) in enumerate(stat):
        if not len(v):
            ax.text(i, lim[0] + 0.02 * (lim[1] - lim[0]), 'pending', ha='center', va='bottom', rotation=90,
                    color='0.5', fontsize='small')
            continue
        ax.bar(i, v.mean(), width=0.6, color=colors[rep.GROUP_OF[m]], edgecolor='black', zorder=1)
        ax.errorbar(i, v.mean(), yerr=v.std(), fmt='none', ecolor='black', capsize=2, lw=1, zorder=2)
    means = {m: v.mean() for m, v in stat if len(v)}
    if means:
        best = max(means, key=means.get)
        ib = ORDER.index(best)
        ax.text(ib, means[best] + d[d.model == best][metric].std() + 0.01, f'{means[best]:.3f}', ha='center',
                va='bottom', fontsize='small')
    n = {m: len(v) for m, v in stat}
    full = max(n.values()) if n else 0
    ax.set_xticks(range(len(ORDER)), [NAME[m] + ('' if n[m] in (0, full) else f'\n(n={n[m]})') for m in ORDER],
                  rotation=45, ha='right')
    ax.tick_params(axis='x', length=0)
    ax.set_ylim(*lim)
    ax.set_ylabel(label)
    if metric == 'auroc':
        ax.axhline(0.5, color='k', ls=':', lw=1)
    elif metric == 'auprc' and len(d):
        chance = (d.n_edges / d.n_pairs).mean()
        ax.axhline(chance, color='k', ls=':', lw=1)
        ax.text(-0.45, chance + 0.005, f'chance {chance:.2f}', ha='left', va='bottom', fontsize='x-small')
        for i, m in enumerate(ORDER):  # AUPRC as a multiple of chance (comparable across splits)
            v = d[d.model == m]
            if len(v):
                ax.text(i, lim[0] + 0.01, f'{(v.auprc / (v.n_edges / v.n_pairs)).mean():.1f}×', ha='center',
                        va='bottom', fontsize='x-small', color='white', fontweight='bold')
    elif lim[0] < 0:
        ax.axhline(0, color='k', lw=0.8)
    ax.set_title(f'Mouse SC, {KFOLD[src]}-fold {SPLIT[cv]}', fontweight='bold')
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, ec='black') for c in colors.values()]
    fig.legend(handles, list(colors), loc='upper center', bbox_to_anchor=(0.55, 0.0), ncol=len(handles),
               fontsize='small')
    fig.tight_layout()
    return fig


def block(z):
    """Held-out test x test matrices (true, predicted; existence prob for SMT-EH) in region order."""
    pairs = z['test_pairs']
    regs = np.unique(pairs)
    pos = {r: i for i, r in enumerate(regs)}
    n = len(regs)
    T, P, Pe = (np.full((n, n), np.nan) for _ in range(3))
    ii = np.array([pos[a] for a in pairs[:, 0]])
    jj = np.array([pos[b] for b in pairs[:, 1]])
    T[ii, jj], P[ii, jj] = z['test_true'], z['test_pred']
    if 'test_exist_prob' in z.files:
        Pe[ii, jj] = z['test_exist_prob']
    return T, P, Pe


def pick_fold(cv):
    """random: f0; spatial: the block whose test-pair edge density is closest to the whole matrix's."""
    if cv == 'random':
        return 0
    dens = {}
    for f in sorted(SRC['qual5'].glob(f'*_{cv}_s42_f*.npz')):
        k = int(RUN_RE.match(f.stem)['fold'])
        if k not in dens:
            z = np.load(f, allow_pickle=True)
            Y = z['Y']
            dens[k] = abs((z['test_true'] > 0).mean() - (Y[~np.eye(len(Y), dtype=bool)] > 0).mean())
    return min(dens, key=dens.get) if dens else 0


def fig_qual(cv, colors):
    fold = pick_fold(cv)
    runs = {m: SRC['qual5'] / f'{r}_{cv}_s42_f{fold}.npz' for r, m in RUNS.items()}
    n = len(ORDER)
    fig = plt.figure(figsize=(3.4 * (n + 1) + 1.6, 4.6))
    gs = fig.add_gridspec(1, n + 4, width_ratios=[1] * n + [0.06, 0.07, 0.42, 1], wspace=0.08)
    norm, cmap = Normalize(0, 1), 'viridis'
    T_ref, n_reg = None, 0
    for j, m in enumerate(ORDER):
        ax = fig.add_subplot(gs[0, j])
        c = colors[rep.GROUP_OF[m]]
        if not runs[m].exists():
            ax.imshow(np.full((10, 10), np.nan), cmap=cmap, norm=norm)
            ax.text(0.5, 0.5, 'pending', ha='center', va='center', transform=ax.transAxes, color='0.5')
            ax.set_title(NAME[m], fontsize='medium', color=c)
        else:
            T, P, Pe = block(np.load(runs[m], allow_pickle=True))
            T_ref, n_reg = T, len(T)
            ok = np.isfinite(T) & np.isfinite(P)
            s = Pe[ok] if np.isfinite(Pe).any() else P[ok]
            ax.imshow(P, cmap=cmap, norm=norm, interpolation='nearest')
            ax.set_title(NAME[m], fontsize='medium', color=c)
            e = T[ok] > 0
            ax.set_xlabel(f'r {np.corrcoef(T[ok], P[ok])[0, 1]:.2f}   AUROC {auroc(e, s):.2f}\n'
                          f'AUPRC {auprc(e, s):.2f}', fontsize='small', labelpad=6)
        _frame(ax)
    ax = fig.add_subplot(gs[0, n + 3])
    im = ax.imshow(T_ref if T_ref is not None else np.full((10, 10), np.nan), cmap=cmap, norm=norm,
                   interpolation='nearest')
    ax.set_title('target', fontsize='medium')
    _frame(ax)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[0, n + 1]))
    cb.set_label('SC (scaled log W)', fontsize='small')
    cb.ax.tick_params(labelsize='small')
    fig.suptitle(f'Mouse SC reconstruction, held-out regions, {cv} split (5-fold, fold {fold}; {n_reg} regions)',
                 fontweight='bold', y=1.06)
    return fig


def _frame(ax):
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True), s.set_linewidth(0.5)


def main():
    style.use_style('slides')
    df = load_runs()
    if df.empty:
        sys.exit('no runs')
    df.to_csv(CH / 'tables/ch6_bench_sc_runs.csv', index=False, float_format='%.4f')
    t = table(df)
    t.to_csv(CH / 'tables/ch6_bench_sc_table.csv', index=False)
    with pd.option_context('display.width', 200):
        print(t.to_string(index=False))
    colors = rep.group_colors()
    out = []
    for cv in SPLIT:
        for src, k in KFOLD.items():
            for metric, label, lim in METRICS:
                out += style.save_fig(fig_bar(df, src, cv, metric, label, lim, colors),
                                      f'bench/ch6_bench_sc_k{k}_{cv}_{metric}', 6)
        out += style.save_fig(fig_qual(cv, colors), f'qual/ch6_qual_sc_{cv}', 6)
    print('\n'.join(map(str, out)))


if __name__ == '__main__':
    main()
