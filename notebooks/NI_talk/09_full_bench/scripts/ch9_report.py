"""Ch9 SC benchmark report: per-run metrics, Table 1 analogue, NeurIPS-style true-vs-spin bar charts, gain above null.

Reads only 09_full_bench/cache/SC_QSI_INVVOL_MEDLOG/{none,spin}/*.npz (bench.py) and the edge-existence mask from
05_sc_prediction/cache/sc_reps_S456.npz (consensus >= 50% of subjects; build_sc_reps.py). No repo imports; seconds.
Bar charts follow sim/wandb_scrape.py:plot_true_vs_null_model_barchart (NeurIPS Fig 5B): one bar per model, in the fixed
model order ORDER (simple -> complex), coloured by model family, black edges, SD error bars; the spin-null mean drawn over it (light grey,
30% opacity, dashed SD); the best model's value printed. SD is over seeds x folds. The two-head SMT's AUROC / AUPRC
come from its existence head (an SMT design choice, D5.6); other models use their single output.

Outputs:
  tables/ch9_runs_sc.csv              one row per run (test split)
  tables/ch9_table1_sc.csv            mean ± SD per model x split x null (n = runs)
  figures/bars/sc/ch9_bars_sc_<split>.png  AUROC and r panels, true vs spin
  figures/bars/sc/ch9_gain_sc.png          true − spin per model (paired by seed x fold), both splits

  python notebooks/NI_talk/09_full_bench/scripts/ch9_report.py
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _shared import paths, style  # noqa: E402
from _shared.sc_metrics import auprc, auroc, existence, metrics  # noqa: E402

CH = paths.chapter_dir(9)
TARGET = 'SC_QSI_INVVOL_MEDLOG'
RUN_RE = re.compile(r'(?P<model>[a-z]+)_(?P<cv>random|spatial)_s(?P<seed>\d+)_f(?P<fold>\d)$')
GROUPS = {  # NeurIPS model groups and display names (dropped: SMT w/ CLS, MLP w/ coords, Gaussian kernel, CM PLS)
    'Non-Linear': {'smt': 'SMT', 'mlp': 'MLP'},
    'Bilinear': {'cm': 'CM', 'lowrank': 'CM (Low-rank)'},
    'Rules-Based': {'cge': 'CGE', 'decay': 'Exp. Decay'},
}
GROUP_OF = {m: g for g, d in GROUPS.items() for m in d}
NAME = {m: n for d in GROUPS.values() for m, n in d.items()}
ORDER = ['cge', 'decay', 'cm', 'lowrank', 'mlp', 'smt']  # fixed model order (bars, gain, qualitative): simple -> complex
METRICS = [('auroc', 'AUROC (edge exists)', (0.5, 1.0)), ('pearson', 'Pearson r', (0.0, 1.0))]


def group_colors():
    import seaborn as sns  # palette as in sim/wandb_scrape.py
    pal = sns.color_palette('viridis', n_colors=12, desat=1.0)[2::4]
    return dict(zip(GROUPS, pal))


def load_runs():
    E = np.load(paths.chapter_dir(5) / 'cache/sc_reps_S456.npz')['SC_QSI_INVVOL_exist']
    rows = []
    for null in ('none', 'spin'):
        for f in sorted((CH / 'cache' / TARGET / null).glob('*.npz')):
            m = RUN_RE.match(f.stem)
            if not m:
                continue
            z = np.load(f)
            ex = existence(z, 'test', E)
            row = dict(model=m['model'], cv=m['cv'], null=null, seed=int(m['seed']), fold=int(m['fold']),
                       **metrics(z['test_true'], z['test_pred'], ex))
            if 'test_exist_prob' in z.files:  # two-head SMT: existence head is the AUROC / AUPRC score
                row.update(auroc_out=row['auroc'], auroc=auroc(ex, z['test_exist_prob']),
                           auprc=auprc(ex, z['test_exist_prob']))
            rows.append(row)
    return pd.DataFrame(rows)


def table1(df):
    g = df.groupby(['model', 'cv', 'null'])
    cols = ['auroc', 'auprc', 'pearson', 'pearson_pos', 'spearman_pos', 'r2']
    t = g[cols].agg(['mean', 'std'])
    out = pd.DataFrame({c: [f'{m:.3f} ± {s:.3f}' for m, s in zip(t[(c, 'mean')], t[(c, 'std')])] for c in cols},
                       index=t.index)
    out['n'] = g.size()
    return out.reset_index()


def bars(ax, df, cv, metric, label, lim, colors):
    t = df[df.cv == cv]
    rows = []
    for model in ORDER:
        tr, nu = t[(t.model == model) & (t.null == 'none')][metric], t[(t.model == model) & (t.null == 'spin')][metric]
        if len(tr):
            rows.append(dict(model=model, tm=tr.mean(), ts=tr.std(), nm=nu.mean() if len(nu) else np.nan,
                             ns=nu.std() if len(nu) else np.nan, n=len(tr), nn=len(nu)))
    p = pd.DataFrame(rows).reset_index(drop=True)
    for i, r in p.iterrows():
        ax.bar(i, r.tm, width=0.6, color=colors[GROUP_OF[r.model]], edgecolor='black', zorder=1)
        ax.errorbar(i, r.tm, yerr=r.ts, fmt='none', ecolor='black', capsize=2, lw=1, zorder=2)
        if np.isfinite(r.nm):
            ax.bar(i, r.nm, width=0.6, color='lightgray', edgecolor='black', alpha=0.3, zorder=3)
            ax.errorbar(i, r.nm, yerr=r.ns, fmt='none', ecolor='black', capsize=2, lw=1, ls='--', zorder=4)
    if len(p):
        ib = int(p.tm.idxmax())
        best = p.iloc[ib]
        ax.text(ib, best.tm + 0.02, f'{best.tm:.3f}', ha='center', va='bottom', fontsize='small')
    ax.set_xticks(range(len(p)), [NAME[m] + ('' if n >= p.n.max() else f'\n(n={n})') for m, n in zip(p.model, p.n)],
                  rotation=45, ha='right')
    ax.tick_params(axis='x', length=0)
    ax.set_ylim(*lim)
    ax.set_ylabel(label)
    if metric == 'auroc':
        ax.axhline(0.5, color='k', ls=':', lw=1)


def faint_grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='0.88', lw=0.6, zorder=0)


def fig_bars(df, cv, colors, metrics_=METRICS, title=None, grid=False):
    fig, axes = plt.subplots(1, len(metrics_), figsize=(8 * len(metrics_), 7.5), squeeze=False)
    axes = axes[0]
    for ax, (metric, label, lim) in zip(axes, metrics_):
        bars(ax, df, cv, metric, label, lim, colors)
        if grid:
            faint_grid(ax)
    axes[0].legend([plt.Rectangle((0, 0), 1, 1, fc='lightgray', ec='black', alpha=0.3)], ['spin null'],
                   loc='upper left', fontsize='small', frameon=False)
    groups = list(colors)[::-1]  # rules-based -> non-linear, matching the bar order
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[g], ec='black') for g in groups]
    fig.legend(handles, groups, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=len(handles))
    fig.suptitle(title or f'SC prediction (QSIRecon, median-scaled log), HCP S456, {cv} split: true vs spin null',
                 fontweight='bold')
    fig.tight_layout()
    return fig


def fig_gain(df, colors, metrics_=METRICS, title=None, grid=False):
    fig, axes = plt.subplots(1, len(metrics_), figsize=(8 * len(metrics_), 7), squeeze=False)
    axes = axes[0]
    key = ['model', 'cv', 'seed', 'fold']
    for ax, (metric, label, _) in zip(axes, metrics_):
        pr = df[df.null == 'none'][key + [metric]].merge(df[df.null == 'spin'][key + [metric]], on=key,
                                                          suffixes=('_t', '_n'))
        pr['gain'] = pr[f'{metric}_t'] - pr[f'{metric}_n']
        order = [m for m in ORDER if m in set(pr.model)]
        for k, cv in enumerate(('random', 'spatial')):
            for j, model in enumerate(order):
                v = pr[(pr.model == model) & (pr.cv == cv)]['gain'].to_numpy()
                if not len(v):
                    continue
                x = k * (len(order) + 1) + j
                ax.bar(x, v.mean(), color=colors[GROUP_OF[model]], edgecolor='black', alpha=0.9)
                ax.scatter(np.full(len(v), x) + np.linspace(-0.2, 0.2, len(v)), v, color='k', s=8, zorder=3)
        ax.axhline(0, color='k', lw=1)
        ax.set_xticks([(len(order) - 1) / 2, len(order) + 1 + (len(order) - 1) / 2], ['random', 'spatial'])
        ax.set_ylabel(f'gain above spin null ({label})')
        if grid:
            faint_grid(ax)
    fig.suptitle(title or 'SC: true − spin null per model (points: seed × fold pairs)', fontweight='bold')
    fig.tight_layout()
    return fig


ABBREV = [('cm', 'CM', 'Connectome Model (bilinear)'), ('mlp', 'MLP', 'Multilayer Perceptron'),
          ('smt', 'SMT', 'Spatiomolecular Transformer')]


def fig_model_legend(colors):
    """Standalone key for the bar charts: what CM, MLP and SMT stand for, coloured by model family."""
    fig, ax = plt.subplots(figsize=(7.5, 0.6 * len(ABBREV) + 0.2))
    ax.axis('off')
    for i, (m, short, long_) in enumerate(ABBREV):
        y = 1 - (i + 0.5) / len(ABBREV)
        ax.add_patch(plt.Rectangle((0, y - 0.09), 0.045, 0.18, color=colors[GROUP_OF[m]], ec='black',
                                   transform=ax.transAxes))
        ax.text(0.07, y, short, fontweight='bold', va='center', transform=ax.transAxes)
        ax.text(0.22, y, long_, va='center', transform=ax.transAxes)
    return fig


def main():
    style.use_style('slides')
    df = load_runs()
    if df.empty:
        sys.exit(f'no runs under {CH / "cache" / TARGET}')
    (CH / 'tables').mkdir(exist_ok=True)
    df.to_csv(CH / 'tables/ch9_runs_sc.csv', index=False, float_format='%.4f')
    t1 = table1(df)
    t1.to_csv(CH / 'tables/ch9_table1_sc.csv', index=False)
    print(t1.to_string(index=False))
    colors = group_colors()
    out = []
    for cv in sorted(set(df.cv)):
        out += style.save_fig(fig_bars(df, cv, colors, grid=True), f'bars/sc/ch9_bars_sc_{cv}', 9)
    if set(df.null) == {'none', 'spin'}:
        out += style.save_fig(fig_gain(df, colors, grid=True), 'bars/sc/ch9_gain_sc', 9)
    out += style.save_fig(fig_model_legend(colors), 'bars/ch9_model_legend', 9)
    print('\n'.join(map(str, out)))


if __name__ == '__main__':
    main()
