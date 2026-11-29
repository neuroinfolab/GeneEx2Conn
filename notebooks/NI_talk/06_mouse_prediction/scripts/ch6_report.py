"""Ch6 benchmark report (6-run plan): metrics tables, bar charts and qualitative builds from saved predictions.

Reads cache/bench/runs/<target>/<model>_random_s42_f<fold>.npz (mouse_bench.py) and cache/bench/sc211.npz (edge
existence). No repo imports; metrics from _shared/sc_metrics.py (as Ch5 / Ch9).
  FC_MOUSE        r, R² (per fold; and pooled over all folds' test pairs)
  SC_MOUSE        r, R², r on existing edges, AUROC, AUPRC (edge exists = directed W > 0 at p < 0.05)
  SC_MOUSE_COMM   the same existence labels (does the communicability prediction rank the direct edges?)
  asymmetry       mean |p(i, j) - p(j, i)| over test pairs / mean |p|: 0 for symmetric models
Outputs:
  tables/ch6_bench_folds.csv, tables/ch6_bench_summary.csv, tables/ch6_bench_paired.csv (learned vs best
      learning-free per target x metric: fold-matched mean difference, folds won, Wilcoxon signed-rank p)
  figures/bench/ch6_bench_{fc,sc,sc_comm}.png   bars = mean over folds, points = folds, diamond = pooled; learning-free
                                                models grey, learned in colour; dashed line = best learning-free mean
  figures/qualitative/ch6_qual_{fc,sc,sc_comm}.png   test fold QUAL_FOLD: true | predicted | scatter + metrics |
                                                mean vs distance (| top-k confusion for SC), one row per model
Runs whose folds are incomplete are drawn with what exists and flagged in the table (n_folds).

  python notebooks/NI_talk/06_mouse_prediction/scripts/ch6_report.py
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '05_sc_prediction/scripts'))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from _shared import paths  # noqa: E402
from _shared.connectome import plot_matrix  # noqa: E402
from _shared.sc_metrics import existence, metrics  # noqa: E402
from _shared.style import MODALITY_COLORS, save_fig, use_style  # noqa: E402
from sc_pilot_report import test_matrices  # noqa: E402  (Ch5: test-pair matrices)

CH = paths.chapter_dir(6)
RUNS = CH / 'cache/bench/runs'
RUN_RE = re.compile(r'(?P<model>.+)_random_s42_f(?P<fold>\d+)$')
QUAL_FOLD = 1  # as the human qualitative figures (Ch5)
LEARNING_FREE = '0.62'
MODELS = [  # name, label, colour, learned
    ('decay', 'exp. decay', LEARNING_FREE, False),
    ('cge_pc', 'CGE (PCs)', '0.72', False),
    ('cge_srs', 'CGE (SRS)', '0.82', False),
    ('lowrank', 'bilinear low-rank', '#C77B30', True),
    ('smt', 'SMT', None, True),
]
TARGETS = {  # target: tag, title, modality colour, metric panels, existence labels?
    'FC_MOUSE': ('fc', 'Mouse FC (awake, 77 ROIs; 7-fold random CV)', MODALITY_COLORS['FC'],
                 [('pearson', 'Pearson r'), ('r2', 'R²')], False),
    'SC_MOUSE': ('sc', 'Mouse SC, directed W at p < 0.05 (211 regions; 10-fold random CV): main',
                 MODALITY_COLORS['SC'],
                 [('pearson', 'Pearson r'), ('auroc', 'AUROC (edge exists)'), ('auprc', 'AUPRC (edge exists)'),
                  ('pearson_pos', 'r, existing edges')], True),
    'SC_MOUSE_COMM': ('sc_comm', 'Mouse SC communicability (β 0.5; 10-fold random CV)', MODALITY_COLORS['SC'],
                      [('pearson', 'Pearson r'), ('auroc', 'AUROC (direct edge)'), ('auprc', 'AUPRC (direct edge)')],
                      True),
}


def load_runs(target):
    out = {}
    for p in sorted((RUNS / target).glob('*.npz')):
        m = RUN_RE.match(p.stem)
        if m:
            out[(m['model'], int(m['fold']))] = dict(np.load(p, allow_pickle=True))
    return out


def asymmetry(z):
    pairs, p = z['test_pairs'], z['test_pred']
    key = {tuple(a): v for a, v in zip(map(tuple, pairs), p)}
    d = [abs(v - key[(j, i)]) for (i, j), v in key.items() if (j, i) in key]
    return float(np.mean(d) / (np.mean(np.abs(p)) + 1e-12))


def run_metrics(z, E):
    y, p = z['test_true'], z['test_pred']
    ex = existence(z, 'test', E) if E is not None else np.ones_like(y, dtype=bool)
    m = metrics(y, p, ex)
    m['asymmetry'] = asymmetry(z)
    return m, ex


def tables(all_runs, E_sc):
    rows, summ = [], []
    for target, runs in all_runs.items():
        E = E_sc if TARGETS[target][4] else None
        for name, *_ in MODELS:
            folds = sorted(f for (m, f) in runs if m == name)
            ys, ps, exs = [], [], []
            for f in folds:
                z = runs[(name, f)]
                m, ex = run_metrics(z, E)
                rows.append(dict(target=target, model=name, fold=f, **m))
                ys.append(z['test_true']), ps.append(z['test_pred']), exs.append(ex)
            if folds:
                pooled = metrics(np.concatenate(ys), np.concatenate(ps), np.concatenate(exs))
                df = pd.DataFrame([r for r in rows if r['target'] == target and r['model'] == name])
                s = dict(target=target, model=name, n_folds=len(folds))
                for k in ('pearson', 'r2', 'pearson_pos', 'auroc', 'auprc', 'asymmetry'):
                    if k in df:
                        s[f'{k}_mean'], s[f'{k}_sd'] = df[k].mean(), df[k].std()
                    if k in pooled:
                        s[f'{k}_pooled'] = pooled[k]
                summ.append(s)
    return pd.DataFrame(rows), pd.DataFrame(summ)


def paired(folds_df):
    """Learned models vs the best learning-free model (by mean), per target x metric: fold-matched differences,
    folds won and a Wilcoxon signed-rank p (two-sided)."""
    rows = []
    for target, (_, _, _, panels, _) in TARGETS.items():
        for k, _ in panels:
            w = folds_df[folds_df.target == target].pivot(index='fold', columns='model', values=k)
            free = [m for m, _, _, learned in MODELS if not learned and m in w]
            if not free:
                continue
            best = w[free].mean().idxmax()
            for m in [m for m, _, _, learned in MODELS if learned and m in w]:
                diff = (w[m] - w[best]).dropna()
                if len(diff) < 2:
                    continue
                rows.append(dict(target=target, metric=k, model=m, vs=best, n_folds=len(diff), mean_diff=diff.mean(),
                                 folds_won=int((diff > 0).sum()), wilcoxon_p=stats.wilcoxon(diff).pvalue))
    return pd.DataFrame(rows)


def fig_bench(target, folds_df, summ):
    tag, title, mcol, panels, _ = TARGETS[target]
    fig, axes = plt.subplots(1, len(panels), figsize=(7.5 * len(panels), 7.5), squeeze=False)
    for ax, (k, label) in zip(axes[0], panels):
        best_free = None
        for x, (name, mlabel, col, learned) in enumerate(MODELS):
            d = folds_df[(folds_df.target == target) & (folds_df.model == name)]
            if d.empty or k not in d:
                continue
            col = col or mcol
            ax.bar(x, d[k].mean(), color=col, alpha=0.9, width=0.7, edgecolor='black' if learned else 'none',
                   linewidth=1.5 if learned else 0)
            ax.scatter(np.full(len(d), x) + np.linspace(-0.18, 0.18, len(d)), d[k], s=26, color='black', zorder=3,
                       alpha=0.75, linewidths=0)
            s = summ[(summ.target == target) & (summ.model == name)]
            if f'{k}_pooled' in s and np.isfinite(s[f'{k}_pooled'].iloc[0]):
                ax.scatter([x + 0.42], s[f'{k}_pooled'], marker='D', s=70, color='white', edgecolor='black', zorder=4)
            if not learned:
                best_free = d[k].mean() if best_free is None else max(best_free, d[k].mean())
        if best_free is not None:
            ax.axhline(best_free, ls='--', color='black', lw=1.5)
        if k == 'auroc':
            ax.axhline(0.5, ls=':', color='0.5', lw=1.2)
        if k == 'auprc':
            dens = folds_df[(folds_df.target == target)]['density'].mean()
            ax.axhline(dens, ls=':', color='0.5', lw=1.2)
        ax.set_xticks(range(len(MODELS)), [m[1] for m in MODELS], rotation=30, ha='right')
        ax.set_title(label, fontweight='bold')
        lo, hi = ax.get_ylim()
        if k == 'r2' and lo < -1:  # CGE outputs raw correlations (no rescaling): R² far below 0 would flatten the rest
            ax.set_ylim(-1, max(hi, 0.6))
            for x, (name, *_) in enumerate(MODELS):
                d = folds_df[(folds_df.target == target) & (folds_df.model == name)]
                if not d.empty and d[k].mean() < -1:
                    ax.text(x, -0.95, f'{d[k].mean():.1f}', ha='center', va='bottom', fontsize='small')
        else:
            ax.set_ylim(min(0, lo), hi)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker='o', ls='', color='black', label='test fold'),
               Line2D([], [], marker='D', ls='', mfc='white', mec='black', label='pooled over folds'),
               Line2D([], [], ls='--', color='black', label='best learning-free (mean)')]
    if any(k in ('auroc', 'auprc') for k, _ in panels):
        handles.append(Line2D([], [], ls=':', color='0.5', label='chance (AUROC 0.5 / AUPRC = density)'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=len(handles))
    fig.suptitle(title, fontweight='bold', y=1.02)
    fig.tight_layout()
    return fig


def confusion_directed(ax, exist, p):
    """Top-k confusion (k = number of true edges) over directed test pairs (each ordered pair counted once)."""
    k = int(exist.sum())
    called = np.zeros_like(exist)
    called[np.argsort(-p, kind='stable')[:k]] = True
    C = np.array([[np.sum(exist & called), np.sum(exist & ~called)], [np.sum(~exist & called), np.sum(~exist & ~called)]])
    frac = C / np.maximum(C.sum(axis=1, keepdims=True), 1)
    ax.imshow(frac, cmap='Blues', vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{100 * frac[i, j]:.0f}%\n({C[i, j]:,})', ha='center', va='center',
                    color='white' if frac[i, j] > 0.6 else 'black', fontsize='small')
    ax.set_xticks([0, 1], ['edge', 'no edge'])
    ax.set_yticks([0, 1], ['edge', 'no edge'])
    ax.set_xlabel('predicted (top-k)')
    ax.set_ylabel('true')
    ax.set_title(f'balanced acc. {(frac[0, 0] + frac[1, 1]) / 2:.2f}', fontsize='small')


def fig_qual(target, runs, E_sc):
    tag, title, mcol, _, is_sc = TARGETS[target]
    rows = [(n, lab) for n, lab, *_ in MODELS if (n, QUAL_FOLD) in runs and n != 'cge_pc']
    ncol = 5 if is_sc else 4
    fig, axes = plt.subplots(len(rows), ncol, figsize=(7.6 * ncol, 7.4 * len(rows)), squeeze=False,
                             gridspec_kw=dict(wspace=0.42, hspace=0.38))
    kind = 'SC' if is_sc else 'FC'
    for r, (name, label) in enumerate(rows):
        z = runs[(name, QUAL_FOLD)]
        m, ex = run_metrics(z, E_sc if is_sc else None)
        T, P, _ = test_matrices(z, ex)
        if kind == 'SC':
            vmax = float(np.quantile(T[T > 0], 0.99)) if (T > 0).any() else 1
            if r == 0:
                plot_matrix(T, kind='SC', ax=axes[r, 0], vmin=0, vmax=vmax, title=f'True ({len(T)} test regions)')
            plot_matrix(P, kind='SC', ax=axes[r, 1], vmin=0, vmax=vmax)
        else:
            if r == 0:
                plot_matrix(T, kind='FC', ax=axes[r, 0], title=f'True ({len(T)} test regions)')
            plot_matrix(P, kind='sim', ax=axes[r, 1])
        if r:
            axes[r, 0].axis('off')  # the true block is the same for every model (as the Ch5 figures)
        axes[r, 1].set_title(label, fontweight='bold', color=mcol if name in ('smt', 'lowrank') else 'black')
        y, p = z['test_true'], z['test_pred']
        ax = axes[r, 2]
        if len(y) < 3000:  # few test pairs (FC: ~110 ordered pairs per fold): points, not density bins
            ax.scatter(y, p, s=14, alpha=0.6, color=mcol, linewidths=0, rasterized=True)
        else:
            ax.hexbin(y, p, gridsize=35, bins='log', cmap='Blues', mincnt=1, linewidths=0, rasterized=True)
        txt = f"r = {m['pearson']:.2f}, R² = {m['r2']:.2f}"
        if is_sc:
            txt += f"\nAUROC = {m.get('auroc', np.nan):.2f}, AUPRC = {m.get('auprc', np.nan):.2f}"
        txt += f"\nasymmetry = {m['asymmetry']:.2f}"
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, va='top', fontsize='small')
        ax.set_xlabel(f'true {kind}')
        ax.set_ylabel('predicted')
        ax = axes[r, 3]
        d = np.linalg.norm(z['coords'][z['test_pairs'][:, 0]] - z['coords'][z['test_pairs'][:, 1]], axis=1)
        edges = np.arange(0, np.percentile(d, 99) + 0.5, 0.5)
        for v, c, lab in [(y, '0.2', 'true'), (p, '#B64342', 'predicted')]:
            mu, _, _ = stats.binned_statistic(d, v, 'mean', bins=edges)
            ax.plot((edges[1:] + edges[:-1]) / 2, mu, 'o-', color=c, label=lab, ms=5)
        ax.set_xlabel('Euclidean distance (mm)')
        ax.set_ylabel(f'mean {kind} (test pairs)')
        if r == 0:
            ax.legend()
        if is_sc:
            confusion_directed(axes[r, 4], ex, p)
    fig.suptitle(f'{title}: test fold {QUAL_FOLD}', fontweight='bold', y=0.995)
    return fig


def main():
    use_style('slides')
    E_sc = np.load(CH / 'cache/bench/sc211.npz')['exist']
    all_runs = {t: load_runs(t) for t in TARGETS}
    folds_df, summ = tables(all_runs, E_sc)
    for sub in ('tables', 'figures/bench', 'figures/qualitative'):
        (CH / sub).mkdir(parents=True, exist_ok=True)
    folds_df.to_csv(CH / 'tables/ch6_bench_folds.csv', index=False, float_format='%.4f')
    summ.to_csv(CH / 'tables/ch6_bench_summary.csv', index=False, float_format='%.4f')
    pr = paired(folds_df)
    pr.to_csv(CH / 'tables/ch6_bench_paired.csv', index=False, float_format='%.4f')
    cols = [c for c in ['target', 'model', 'n_folds', 'pearson_mean', 'pearson_sd', 'pearson_pooled', 'r2_mean',
                        'auroc_mean', 'auprc_mean', 'pearson_pos_mean', 'asymmetry_mean'] if c in summ]
    print(summ[cols].to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    for target, runs in all_runs.items():
        if not runs:
            continue
        tag = TARGETS[target][0]
        save_fig(fig_bench(target, folds_df, summ), f'bench/ch6_bench_{tag}', 6)
        if any(f == QUAL_FOLD for (_, f) in runs):
            save_fig(fig_qual(target, runs, E_sc), f'qualitative/ch6_qual_{tag}', 6)


if __name__ == '__main__':
    main()
