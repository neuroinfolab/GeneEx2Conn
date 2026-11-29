"""Ch5 SC pilot report: metrics tables, benchmark figures and joint qualitative figures, per SC target.

Reads only cache/pilot/[<target>/]*.npz (sc_pilot.sbatch / submit_sim.py with Simulation(save_preds=...)) and
cache/sc_reps_S456.npz (edge-existence masks, build_sc_reps.py). No repo or sklearn imports: reruns in seconds.

Metrics per run and split (pairs are both directions, as in the repo evaluator):
  pearson / r2 / mse      all edges (the NeurIPS FC metrics)
  pearson_pos / spearman_pos   existing edges only
  auroc / auprc           prediction as an edge-existence score (AUPRC base rate = density)
  auroc_exist / auprc_exist   two-head SMT only: the existence head's probability as the score
Edge existence: SC > 0 for the DSI target (SC); present in >= 50% of subjects for the QSIRecon targets (SC_QSI*).
Outputs per target tag (dsi = SC, qsi = SC_QSI, qsi_invvol = SC_QSI_INVVOL, the main SC target):
  tables/sc_pilot_metrics_<tag>.csv
  figures/benches/ch5_bench_<tag>.png   SMT vs bilinear low-rank vs bilinear CM, random vs spatial, folds as points
                                     (a model x split is drawn only when all 4 folds exist; two-head SMT: AUROC /
                                     AUPRC from its existence head, marked in the legend)
  figures/qualitative/ch5_smt_forms_<cv>.png     SMT variants (target scale x single output / two-head) on the qualitative fold
  figures/qualitative/ch5_qual_<tag>_<cv>.png    rows bilinear CM, bilinear low-rank, the target's SMT (test fold QUAL_FOLD); columns true SC,
                                     predicted, scatter + metrics, distance curve, confusion matrix (threshold: the top-k
                                     predictions are called edges, k = number of true edges, so the predicted density
                                     matches the true one)

  python notebooks/NI_talk/05_sc_prediction/scripts/sc_pilot_report.py [--targets SC SC_QSI SC_QSI_INVVOL] [--no-qual]
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from _shared import paths, style  # noqa: E402
from _shared.connectome import plot_matrix  # noqa: E402
from _shared.sc_metrics import auroc, auprc, existence, metrics  # noqa: E402

CH = paths.chapter_dir(5)
PILOT = CH / 'cache/pilot'
SC = style.MODALITY_COLORS['SC']
PRED = '#B64342'
RUN_RE = re.compile(r'(?P<name>.+)_(?P<cv>random|spatial)_f(?P<fold>\d+)$')
QUAL_FOLD = 1  # not used for tuning (tuning used random fold 0)
TARGETS = {  # target: (tag, pilot dir, SMT run name (chosen config), edge label, title)
    'SC': ('dsi', PILOT, 'smt_mse_lr3', 'SC > 0 edges', 'DSI Studio template SC'),
    'SC_QSI': ('qsi', PILOT / 'SC_QSI', 'qsmt_lr3_aug', 'consensus edges (≥50% subj.)', 'QSIRecon SC (SIFT2 count)'),
    'SC_QSI_INVVOL': ('qsi_invvol', PILOT / 'SC_QSI_INVVOL', 'qsmt_lr3_aug', 'consensus edges (≥50% subj.)',
                      'QSIRecon SC (SIFT2 count / node volume)'),
    'SC_QSI_INVVOL_MEDLOG': ('qsi_invvol_medlog', PILOT / 'SC_QSI_INVVOL_MEDLOG', 'qsmt_lr3_aug_h01',
                             'consensus edges (≥50% subj.)', 'QSIRecon SC (/ node volume, median-scaled log): main target'),
}
EXIST = {'SC_QSI_INVVOL_MEDLOG': 'SC_QSI_INVVOL'}  # same consensus labels (a monotonic per-subject rescale)
BENCH = {  # target: [(run name, label, colour)]; SMT first
    'SC': [('smt_mse_lr3', 'SMT', SC)],
    'SC_QSI': [('qsmt_lr3_aug', 'SMT + target aug', SC), ('qsmt_lr3', 'SMT', '#7FA6D6')],
    'SC_QSI_INVVOL': [('qsmt_lr3_aug', 'SMT + target aug', SC), ('qsmt_lr3', 'SMT', '#7FA6D6')],
    'SC_QSI_INVVOL_MEDLOG': [('qsmt_lr3_aug_h01', 'SMT two-head + target aug', SC)],
}
LINEAR = [('bilinear_lowrank', 'bilinear low-rank', '#C77B30'), ('bilinear_cm', 'bilinear CM', '0.65')]
SMT_FORMS = [  # (target, run name, row label): ch5_smt_forms_<split>, SMT variants on the qualitative fold
    ('SC_QSI_INVVOL', 'qsmt_lr3_aug', 'standard log · single output'),
    ('SC_QSI_INVVOL', 'qsmt_lr3_aug_h001', 'standard log · two-head λ 0.01'),
    ('SC_QSI_INVVOL', 'qsmt_lr3_aug_h01', 'standard log · two-head λ 0.1'),
    ('SC_QSI_INVVOL_MEDLOG', 'qsmt_lr3_aug', 'median-scaled log · single output'),
    ('SC_QSI_INVVOL_MEDLOG', 'qsmt_lr3_aug_h01', 'median-scaled log · two-head λ 0.1 (default)'),
]


def load_runs(pilot, E):
    rows, runs = [], {}
    for f in sorted(pilot.glob('*.npz')):
        m = RUN_RE.match(f.stem)
        if not m or 'smoke' in m['name']:
            continue
        z = dict(np.load(f))
        runs[f.stem] = z
        for split in ('train', 'test'):
            ex = existence(z, split, E)
            row = dict(run=f.stem, name=m['name'], cv=m['cv'], fold=int(m['fold']), split=split,
                       **metrics(z[f'{split}_true'], z[f'{split}_pred'], ex))
            if f'{split}_exist_prob' in z and 0 < ex.mean() < 1:
                row.update(auroc_exist=auroc(ex, z[f'{split}_exist_prob']), auprc_exist=auprc(ex, z[f'{split}_exist_prob']))
            rows.append(row)
    return pd.DataFrame(rows), runs


def fig_bench(df, target):
    tag, _, _, edge_label, title = TARGETS[target]
    t = df.query("split == 'test'")
    models = [m for m in BENCH[target] + LINEAR if t.query('name == @m[0]').size]
    cols = [('pearson', 'r, all edges'), ('pearson_pos', f'r, {edge_label}'), ('auroc', 'AUROC (edge exists)'),
            ('auprc', 'AUPRC (edge exists)')]
    fig, axes = plt.subplots(1, len(cols), figsize=(6.5 * len(cols), 6.5))
    for ax, (c, lab) in zip(axes, cols):
        for k, cv in enumerate(['random', 'spatial']):
            for j, (name, label, color) in enumerate(models):
                sel = t[(t.name == name) & (t.cv == cv)]
                cc = f'{c}_exist' if f'{c}_exist' in sel and sel[f'{c}_exist'].notna().all() and len(sel) else c
                v = sel[cc].to_numpy()  # two-head models: existence-head AUROC / AUPRC
                if len(v) < 4:  # partial fold sets are not benchmarked
                    continue
                x = k * (len(models) + 1) + j
                lab_ = label + (' (AUROC/AUPRC: existence head)' if cc != c and c in ('auroc', 'auprc') else '')
                ax.bar(x, v.mean(), color=color, alpha=0.85, label=lab_ if (k == 0 and c == 'auroc') else None)
                ax.scatter(np.full(len(v), x) + np.linspace(-0.15, 0.15, len(v)), v, color='k', s=18, zorder=3)
        ax.set_xticks([(len(models) - 1) / 2, len(models) + 1 + (len(models) - 1) / 2], ['random', 'spatial'])
        ax.set_ylabel(lab)
        if c == 'auroc':
            ax.axhline(0.5, color='k', ls=':', lw=1.5)
            ax.set_ylim(0.5, 1)
        if c == 'auprc':
            ax.axhline(t.density.mean(), color='k', ls=':', lw=1.5)
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=len(models))
    fig.suptitle(f'{title}: HCP S456, seed 42, test folds (points), mean (bars); dotted = chance', fontweight='bold')
    fig.tight_layout()
    return fig, f'benches/ch5_bench_{tag}'


def test_matrices(z, exist):
    pairs = z['test_pairs']
    regions = np.unique(pairs)
    idx = np.searchsorted(regions, pairs)
    shape = (len(regions),) * 2
    T, P, X = np.zeros(shape), np.zeros(shape), np.zeros(shape, dtype=bool)
    T[idx[:, 0], idx[:, 1]], P[idx[:, 0], idx[:, 1]], X[idx[:, 0], idx[:, 1]] = z['test_true'], z['test_pred'], exist
    return T, P, X


def confusion(ax, exist, p):
    k = int(exist.sum())
    called = np.zeros_like(exist)
    called[np.argsort(-p, kind='stable')[:k]] = True
    C = np.array([[np.sum(exist & called), np.sum(exist & ~called)],
                  [np.sum(~exist & called), np.sum(~exist & ~called)]])
    frac = C / C.sum(axis=1, keepdims=True)
    ax.imshow(frac, cmap='Blues', vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{100 * frac[i, j]:.0f}%\n({C[i, j] // 2:,})', ha='center', va='center',
                    color='white' if frac[i, j] > 0.6 else 'black', fontsize='small')
    ax.set_xticks([0, 1], ['edge', 'no edge'])
    ax.set_yticks([0, 1], ['edge', 'no edge'])
    ax.set_xlabel('predicted (top-k)')
    ax.set_ylabel('true')
    bal = (frac[0, 0] + frac[1, 1]) / 2
    ax.set_title(f'balanced acc. {bal:.2f}', fontsize='small')


def draw_row(axes, z, label, exist, edge_label, true_ax=None):
    """One model's qualitative row: [true SC], predicted, scatter + metrics, distance curve, confusion matrix.
    Two-head models also report the existence head's AUROC and rank the confusion matrix by it."""
    y, p = z['test_true'], z['test_pred']
    T, P, _ = test_matrices(z, exist)
    vmax = float(np.quantile(T[T > 0], 0.99))
    if true_ax is not None:
        plot_matrix(T, kind='SC', ax=true_ax, vmin=0, vmax=vmax, title=f'True ({len(T)} test regions)')
    ax_p, ax_s, ax_d, ax_c = axes
    plot_matrix(P, kind='SC', ax=ax_p, vmin=0, vmax=vmax)
    ax_p.set_title(label, color=SC if 'SMT' in label or '·' in label else 'black', fontweight='bold', fontsize='small'
                   if '·' in label else None)
    ax_s.hexbin(y, p, gridsize=50, bins='log', cmap='Blues', mincnt=1, linewidths=0, rasterized=True)
    lim = [min(y.min(), p.min()), max(y.max(), p.max())]
    ax_s.plot(lim, lim, 'k--', lw=1)
    m = metrics(y, p, exist)
    prob = z.get('test_exist_prob')
    txt = (f"r = {m['pearson']:.2f}, R² = {m['r2']:.2f}\nr ({edge_label.split(' (')[0]}) = {m['pearson_pos']:.2f}"
           f"\nAUROC = {m['auroc']:.2f}")
    if prob is not None:
        txt += f" (exist. head {auroc(exist, prob):.2f})"
    ax_s.text(0.03, 0.97, txt, transform=ax_s.transAxes, va='top', fontsize='small')
    ax_s.set_xlabel('true SC')
    ax_s.set_ylabel('predicted')
    d = np.linalg.norm(z['coords'][z['test_pairs'][:, 0]] - z['coords'][z['test_pairs'][:, 1]], axis=1)
    edges = np.arange(0, np.percentile(d, 99) + 5, 5)
    for v, c, lab in [(y, SC, 'true'), (p, PRED, 'predicted')]:
        mu, _, _ = stats.binned_statistic(d, v, 'mean', bins=edges)
        ax_d.plot((edges[1:] + edges[:-1]) / 2, mu, 'o-', color=c, label=lab, ms=5)
    ax_d.set_xlabel('Euclidean distance (mm)')
    ax_d.set_ylabel('mean SC (test pairs)')
    confusion(ax_c, exist, p if prob is None else prob)
    return m


def fig_qual(runs, target, cv, E):
    """Main per-target qualitative figure: bilinear CM, bilinear low-rank, the target's SMT (test fold QUAL_FOLD)."""
    tag, _, smt, edge_label, title = TARGETS[target]
    rows = [('bilinear_cm', 'bilinear CM'), ('bilinear_lowrank', 'bilinear low-rank'),
            (smt, 'SMT two-head' if 'h0' in smt else 'SMT')]
    rows = [(n, lab) for n, lab in rows if f'{n}_{cv}_f{QUAL_FOLD}' in runs]
    fig, axes = plt.subplots(len(rows), 5, figsize=(38, 7.6 * len(rows)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15, 0.8], wspace=0.42, hspace=0.35, top=0.93))
    for r, (name, label) in enumerate(rows):
        z = runs[f'{name}_{cv}_f{QUAL_FOLD}']
        if r:
            axes[r, 0].axis('off')
        draw_row(axes[r, 1:], z, label, existence(z, 'test', E), edge_label, true_ax=axes[r, 0] if r == 0 else None)
    axes[0, 3].legend()
    fig.suptitle(f'{title}: {cv} split, test fold {QUAL_FOLD}', fontweight='bold', y=0.985)
    return fig, f'qualitative/ch5_qual_{tag}_{cv}'


def fig_forms(cv, reps):
    """SMT variants on the qualitative fold (SMT_FORMS): target scale x single / two-head. Returns (fig, name, table)."""
    found, table = [], []
    for target, name, label in SMT_FORMS:
        f = TARGETS[target][1] / f'{name}_{cv}_f{QUAL_FOLD}.npz'
        if f.exists():
            found.append((target, dict(np.load(f)), label))
    fig, axes = plt.subplots(len(found), 4, figsize=(30, 6.8 * len(found)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1, 1, 1.15, 0.8], wspace=0.42, hspace=0.4, top=0.94))
    for r, (target, z, label) in enumerate(found):
        E = reps[f'{EXIST.get(target, target)}_exist']
        exist = existence(z, 'test', E)
        m = draw_row(axes[r], z, label, exist, TARGETS[target][3])
        prob = z.get('test_exist_prob')
        table.append(dict(cv=cv, form=label, auroc=m['auroc'], spearman_pos=m['spearman_pos'],
                          auroc_exist=auroc(exist, prob) if prob is not None else np.nan))
    axes[0, 2].legend()
    fig.suptitle(f'SMT forms, QSIRecon SC / node volume: {cv} split, test fold {QUAL_FOLD} '
                 '(AUROC and ρ comparable across target scales; r and R² are not)', fontweight='bold', y=0.99)
    return fig, f'qualitative/ch5_smt_forms_{cv}', table


def main(targets, qual):
    style.use_style('slides')
    for sub in ('benches', 'qualitative'):
        (CH / 'figures' / sub).mkdir(parents=True, exist_ok=True)
    reps = np.load(CH / 'cache/sc_reps_S456.npz')
    out = []
    for target in targets:
        tag, pilot = TARGETS[target][:2]
        E = reps[f'{EXIST.get(target, target)}_exist']
        df, runs = load_runs(pilot, E)
        if df.empty:
            print(f'no runs in {pilot}')
            continue
        df.to_csv(CH / f'tables/sc_pilot_metrics_{tag}.csv', index=False, float_format='%.4f')
        names = [m[0] for m in BENCH[target] + LINEAR]
        print(f'== {target} (test, mean over folds)')
        print(df.query("split == 'test' and name in @names").groupby(['cv', 'name'])
              [['auroc', 'pearson', 'pearson_pos', 'r2', 'auprc']].agg(['mean', 'count']).round(3).to_string())
        full = df.query("split == 'test'").groupby(['name', 'cv']).size()
        if (full >= 4).any():  # benchmark only when some model has all 4 folds of a split
            fig, name = fig_bench(df, target)
            out += style.save_fig(fig, name, 5)
        if qual:
            for cv in ('random', 'spatial'):
                fig, name = fig_qual(runs, target, cv, E)
                out += style.save_fig(fig, name, 5)
    if qual:
        rows = []
        for cv in ('random', 'spatial'):
            fig, name, table = fig_forms(cv, reps)
            out += style.save_fig(fig, name, 5)
            rows += table
        print(f'== SMT forms (test fold {QUAL_FOLD})')
        print(pd.DataFrame(rows).set_index(['cv', 'form']).round(3).to_string())
    print('\n'.join(map(str, out)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--targets', nargs='+', default=list(TARGETS), choices=list(TARGETS))
    ap.add_argument('--no-qual', dest='qual', action='store_false', help='skip the qualitative figures')
    a = ap.parse_args()
    main(a.targets, a.qual)
