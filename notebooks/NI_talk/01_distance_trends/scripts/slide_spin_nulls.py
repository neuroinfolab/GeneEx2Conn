"""Slide figures for 'Statistically accounting for spatial autocorrelation' (deck slide 26).

  figures/slide/ch1_null_curve_{true,best,worst}.png   CGE (95%-var PCs) vs distance, exponential + cubic fits, for the
                                                       true brain and the best / worst of the 10,000 spins
  cache/maps/sa_gene_{true,best,worst}.npz             the slide-25 high-SA gene on each brain (brain_panel.py renders)
  figures/slide/ch1_null_error.png                     null fit error over the 10,000 spins, top 10 marked
  figures/slide/ch1_slide_preds.png                    CM and SMT predictions on the held-out block of the
                                                       representative spatial fold (s42f3), true vs spun brain, + target
  figures/slide/ch1_slide_split.png                    the s42f3 split on the FC matrix (train | test)

Spins: data/enigma/10000_null_spins.csv sorted by mean_error_rank, exactly as data_load.load_transcriptome(null_model=
'spin') (seeds 1-9, 42 -> the 10 best rows). Spun brain row i takes region p[i], p = cortical spin ++ (subcortical + 400).
Fit error (the CSV's own columns): standardized_SA_error + standardized_poly_error, i.e. L1 distance between z-scored
exponential / cubic fit parameters of the spun and true raw-CGE curves. Predictions: HCP FC (the saved s42f3 runs;
09_full_bench CM, 04 SMT). Needs cache/maps/sa_gene.npz from slide_autocorr.py. Run from the repo root in main_env.
"""
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '09_full_bench' / 'scripts'))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

from _shared import paths  # noqa: E402
from _shared import data as sd  # noqa: E402
from _shared import decay  # noqa: E402
from _shared.decay_plot import draw_decay_panel, curve_style  # noqa: E402
from _shared.style import MODALITY_COLORS, use_style  # noqa: E402

CH, CH4, CH9 = paths.chapter_dir(1), paths.chapter_dir(4), paths.chapter_dir(9)
OUT, MAPS = CH / 'figures' / 'slide', CH / 'cache' / 'maps'
SPINS = paths.REPO_ROOT / 'data/enigma/10000_null_spins.csv'
ORANGE = '#F28C28'


def spin_perm(row):
    return np.r_[ast.literal_eval(row.cortical_spins), np.asarray(ast.literal_eval(row.subcortical_spins)) + 400]


def curve_fig(d, y, edges, title):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    b = decay.binned_stats(d, y, edges)
    curves = []
    for f in ('exp', 'poly3'):
        r = decay.fit_global(d, y, edges, f)
        xg = np.linspace(edges[0], edges[-1], 200)
        curves.append((f, xg, decay.predict(f, r['params'], xg)))
        if f == 'exp':
            lam = r['params'][1]
    draw_decay_panel(ax, d, y, b, curves, MODALITY_COLORS['CGE'], edges[-1], ylim=(-0.9, 1.1),
                     ylabel='CGE (PCs)', text=f'λ = {lam:.0f} mm', point_alpha=0.04, point_size=3)
    ax.set_xlabel('Distance (mm)')
    ax.set_title(title, fontsize=17)
    fig.tight_layout()
    return fig


def error_fig(S):
    err = (S.standardized_SA_error + S.standardized_poly_error).to_numpy()
    top = err[:10]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.hist(err, bins=80, color='#BDBDBD', edgecolor='white', linewidth=0.3)
    for e in top:
        ax.axvline(e, color=ORANGE, lw=1.6, alpha=0.9)
    ax.set_xlabel('Null fit error')
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    ax.set_ylabel('Spins')
    ax.text(0.97, 0.92, f'{len(err):,} spins', transform=ax.transAxes, ha='right', va='top', fontsize=15,
            color='#333333')
    ax.text(0.97, 0.76, 'top 10 used as nulls', transform=ax.transAxes, ha='right', va='top', fontsize=15,
            color=ORANGE, fontweight='bold')
    fig.tight_layout()
    return fig


def preds_fig():
    """CM | SMT columns (rows: true brain, spun brain) with the target vertically centred between the rows."""
    import ch9_qualitative as q
    files = {('CM', 'True brain'): CH9 / 'cache/FC/none/cm_spatial_s42_f3.npz',
             ('CM', 'Spun brain'): CH9 / 'cache/FC/spin/cm_spatial_s42_f3.npz',
             ('SMT', 'True brain'): CH4 / 'cache/models/FC/smt_true_s42f3_preds.npz',
             ('SMT', 'Spun brain'): CH4 / 'cache/models/FC/smt_null_s42f3_preds.npz'}
    ref = np.load(files[('CM', 'True brain')], allow_pickle=True)
    regs = np.unique(q.region_pairs(ref))
    norm = TwoSlopeNorm(0, -0.5, 0.8)
    W, H = 9.6, 6.4
    fig = plt.figure(figsize=(W, H), facecolor='white')
    s = 2.55  # panel side (in)
    xs, ys = [0.55, 3.35, 6.6], [3.35, 0.35]  # left edges / bottom edges (in)

    def panel(x, y, M, title):
        ax = fig.add_axes([x / W, y / H, s / W, s / H])
        ax.imshow(np.where(np.isfinite(M), M, M.T), cmap='RdBu_r', norm=norm, interpolation='nearest')
        ax.set_xticks([]), ax.set_yticks([])
        [sp.set_visible(False) for sp in ax.spines.values()]
        ax.set_title(title, fontsize=19, pad=4)
        return ax

    T = None
    for c, model in enumerate(('CM', 'SMT')):
        for r, brain in enumerate(('True brain', 'Spun brain')):
            z = np.load(files[(model, brain)], allow_pickle=True)
            Tb, Pb = q.block(z, regs)
            T = Tb if T is None else T
            ok = np.isfinite(Pb) & np.isfinite(Tb)
            rr = np.corrcoef(Tb[ok], Pb[ok])[0, 1]
            ax = panel(xs[c], ys[r], Pb, f'{model}   r = {rr:.2f}' if r == 0 else f'r = {rr:.2f}')
            if c == 0:
                ax.set_ylabel(brain, fontsize=19, labelpad=6)
    yt = (ys[0] + ys[1]) / 2
    panel(xs[2], yt, T, 'Target (held-out FC)')
    fig.text((xs[2] - 0.32) / W, (yt + s / 2) / H, '→', fontsize=30, ha='center', va='center', color='#666666')
    cax = fig.add_axes([(xs[2] + 0.35) / W, (yt - 0.55) / H, (s - 0.7) / W, 0.12 / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='RdBu_r'), cax=cax, orientation='horizontal')
    cb.set_ticks([-0.5, 0, 0.8])
    cb.ax.tick_params(labelsize=15)
    cb.outline.set_linewidth(0.6)
    cax.set_xlabel('FC', fontsize=16, labelpad=2)
    fig.text((xs[2] + s / 2) / W, (yt + s + 0.62) / H, f'Spatial split test fold\n({len(regs)} held-out regions)',
             ha='center', va='bottom', fontsize=15, color='#444444')
    return fig


def split_fig():
    ref = np.load(CH9 / 'cache/FC/none/cm_spatial_s42_f3.npz', allow_pickle=True)
    Y = ref['Y'].astype(float).copy()
    test = np.unique(ref['test_pairs'])
    train = np.setdiff1d(np.arange(len(Y)), test)
    o = np.r_[train, test]
    M = Y[np.ix_(o, o)]
    np.fill_diagonal(M, np.nan)
    n = len(train)
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    ax.imshow(M, cmap='RdBu_r', norm=TwoSlopeNorm(0, -0.5, 0.8), interpolation='nearest')
    ax.add_patch(plt.Rectangle((n - 0.5, -0.5), len(test), n, color='white', alpha=0.75, lw=0))
    ax.add_patch(plt.Rectangle((-0.5, n - 0.5), n, len(test), color='white', alpha=0.75, lw=0))
    ax.add_patch(plt.Rectangle((n - 0.5, n - 0.5), len(test), len(test), fill=False, ec=ORANGE, lw=2.5))
    ax.text(n / 2, n / 2, 'Train', ha='center', va='center', fontsize=20, fontweight='bold', color='#222222')
    ax.text(n + len(test) / 2, n + len(test) / 2, 'Test', ha='center', va='center', fontsize=15, fontweight='bold',
            color='#222222')
    ax.set_xticks([]), ax.set_yticks([])
    [sp.set_visible(False) for sp in ax.spines.values()]
    ax.set_title('Spatial split (test fold)', fontsize=17)
    fig.tight_layout()
    return fig


def main():
    use_style('slides')
    OUT.mkdir(parents=True, exist_ok=True)
    if '--preds' in sys.argv:  # redraw only the prediction panel
        fig = preds_fig()
        fig.savefig(OUT / 'ch1_slide_preds.png', dpi=300, bbox_inches='tight', facecolor='white')
        return print('wrote', OUT / 'ch1_slide_preds.png')
    S = pd.read_csv(SPINS).sort_values('mean_error_rank', ascending=True).reset_index(drop=True)
    C = sd.load_cge('all', run_PCA='95var')
    D = sd.load_dist('all')
    iu = np.triu_indices(len(C), 1)
    edges = decay.shared_bins(D[iu])
    gene = np.load(MAPS / 'sa_gene.npz', allow_pickle=True)
    for key, title, p in [('true', 'True brain', np.arange(len(C))),
                          ('best', 'Low-error null', spin_perm(S.iloc[0])),
                          ('worst', 'High-error null', spin_perm(S.iloc[-1]))]:
        Cs = C[np.ix_(p, p)]
        y = Cs[iu]
        ok = np.isfinite(y)
        fig = curve_fig(D[iu][ok], y[ok], edges, title)
        fig.savefig(OUT / f'ch1_null_curve_{key}.png', dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        np.savez(MAPS / f'sa_gene_{key}.npz', vals=gene['vals'][p], cmap=gene['cmap'], vmin=gene['vmin'],
                 vmax=gene['vmax'], label=gene['label'])
    for name, fig in [('ch1_null_error', error_fig(S)), ('ch1_slide_preds', preds_fig()),
                      ('ch1_slide_split', split_fig())]:
        fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
