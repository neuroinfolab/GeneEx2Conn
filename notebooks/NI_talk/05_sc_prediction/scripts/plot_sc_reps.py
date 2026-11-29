"""Ch5 figures: one per SC target, the target and its dense representations side by side, local to global:
SC -> connection-profile similarity -> 2-hop -> 3-hop -> weighted communicability (all walk lengths).

  reps/ch5_sc_reps_dsi           SC              DSI Studio group template (original placeholder)
  ch5_sc_reps_qsi           SC_QSI          QSIRecon population mean, SIFT2 count
  ch5_sc_reps_qsi_invvol    SC_QSI_INVVOL   QSIRecon population mean, SIFT2 count / node volume (main SC target),
                                            plus SC_med: the same in a median-scaled log space (candidate target scale)
Top row: matrices (_shared/connectome.py style, network boxes, LH/RH/SCTX labels). Bottom row: off-diagonal edge
distributions with edge density and correlation with FC (tables/sc_reps_stats.csv). Walk-based views are drawn
linear (value / max, colour clipped at q99) with log10-axis distributions. All panels viridis (D2.4: SC viridis).

Reads cache/sc_reps_S456.npz and tables/sc_reps_stats.csv only (build_sc_reps.py); renders in seconds.
  python notebooks/NI_talk/05_sc_prediction/scripts/plot_sc_reps.py [--targets SC SC_QSI SC_QSI_INVVOL] [--beta 0.5] [--svg]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from _shared import paths, style  # noqa: E402
from _shared.connectome import log_hist, max_scale, plot_matrix  # noqa: E402

CH = paths.chapter_dir(5)
SC_COLOR = style.MODALITY_COLORS['SC']
TARGETS = {  # target: (figure tag, title, SC panel x label)
    'SC': ('dsi', 'DSI Studio group template (streamline count)', 'log(1 + count), scaled'),
    'SC_QSI': ('qsi', 'QSIRecon population mean (SIFT2 count)', 'mean log(1 + SIFT2 count), scaled'),
    'SC_QSI_INVVOL': ('qsi_invvol', 'QSIRecon population mean (SIFT2 count / node volume)',
                      'mean log(1 + SIFT2 / node vol.), scaled'),
}


def panels(beta, sc_label, target, z):
    """(rep key, title, x label, walk-based: linear matrix + log-axis histogram)."""
    med = []
    if target == 'SC_QSI_INVVOL':
        c = float(z['SC_QSI_INVVOL_median_weight'])
        med = [('SC_med', 'SC, median-scaled log\n(candidate target scale)', f'mean log(1 + w / {c:.2g}), scaled', False)]
    return [('SC', 'Structural\nconnectivity', sc_label, False)] + med + [
            ('cos', 'Connection-profile\nsimilarity', 'cosine similarity', False),
            ('hop2', '2-hop\nwalks', 'walks / max (log axis)', True),
            ('hop3', '3-hop\nwalks', 'walks / max (log axis)', True),
            (f'comm_b{beta:g}', 'Weighted\ncommunicability', rf'communicability / max, $\beta$ = {beta:g} (log axis)', True)]


def fig_target(z, tab, target, beta):
    tag, title, sc_label = TARGETS[target]
    networks = z['network']
    n = len(networks)
    off = ~np.eye(n, dtype=bool)
    E = z[f'{target}_exist']
    cols = panels(beta, sc_label, target, z)
    fig, axes = plt.subplots(2, len(cols), figsize=(8 * len(cols), 15.5),
                             gridspec_kw=dict(height_ratios=[1.6, 1], hspace=0.12, wspace=0.3))
    for k, (rep, ptitle, xlabel, walk) in enumerate(cols):
        M = z[f'{target}_{rep}'].astype(float)
        row = tab.loc[(target, rep)]
        if walk:
            M = max_scale(M)
        hi = float(np.quantile(M[off], 0.99)) if (walk or rep == 'cos') else 1.0
        plot_matrix(M, kind='SC', ax=axes[0, k], vmin=0, vmax=hi, hemi_labels=(k == 0), networks=networks,
                    cbar_fmt='{:.2g}' if walk else '{:.2f}')
        axes[0, k].set_title(ptitle, color=SC_COLOR, fontweight='bold', pad=14)

        ax = axes[1, k]
        vals = M[off]
        if walk:
            zero = log_hist(ax, vals, SC_COLOR)
            txt = 'dense: all edges > 0' if zero < 0.001 else f'{100 * (1 - zero):.0f}% of edges > 0 (shown)'
        elif rep == 'SC' and target == 'SC':
            ax.hist(vals[vals > 0], bins=60, color=SC_COLOR, alpha=0.85)
            txt = f'{100 * row.frac_pos:.0f}% of edges > 0\n(histogram: SC > 0)'
        elif rep in ('SC', 'SC_med'):
            ax.hist(vals, bins=60, color=SC_COLOR, alpha=0.85)
            txt = f'dense: {100 * E[off].mean():.0f}% in ≥50% of subj.\nmedian {np.median(vals):.3f}, skew {row["skew"]:.1f}'
        else:
            ax.hist(vals, bins=60, color=SC_COLOR, alpha=0.85)
            txt = f'{100 * row.frac_pos:.0f}% of edges > 0'
        txt += f"\nr(FC) = {row.pearson_FC:.2f}, ρ(FC) = {row.spearman_FC:.2f}"
        ax.text(0.03 if walk else 0.97, 0.95, txt, transform=ax.transAxes, ha='left' if walk else 'right',
                va='top', fontsize='small')
        ax.set_xlabel(xlabel)
        ax.set_ylabel('edges' if k == 0 else '')
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:g}k' if v else '0'))
        ax.set_ylim(0, ax.get_ylim()[1] * 1.4)  # headroom for the stats text
    fig.suptitle(f'HCP-YA S456 SC: {title}', fontweight='bold', y=0.95)
    return fig, f'reps/ch5_sc_reps_{tag}'


def main(targets, beta, svg):
    style.use_style('slides')
    (CH / 'figures/reps').mkdir(parents=True, exist_ok=True)
    z = np.load(CH / 'cache/sc_reps_S456.npz')
    tab = pd.read_csv(CH / 'tables/sc_reps_stats.csv').set_index(['target', 'rep'])
    for target in targets:
        fig, name = fig_target(z, tab, target, beta)
        print('\n'.join(map(str, style.save_fig(fig, name, 5, formats=('png', 'svg') if svg else None))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--targets', nargs='+', default=list(TARGETS), choices=list(TARGETS))
    p.add_argument('--beta', type=float, default=0.5)
    p.add_argument('--svg', action='store_true')
    a = p.parse_args()
    main(a.targets, a.beta, a.svg)
