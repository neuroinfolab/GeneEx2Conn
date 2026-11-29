"""Ch6 mouse SC figures (cache-only; prep_sc_reps_mouse.py first), companions to ch6_4_sc and Ch5's ch5_sc_reps_*:

  ch6_sc_reps    the within-mouse SC target (scaled log W) and its dense representations, local to global (as Ch5): SC -> out-profile
                 cosine -> 2-hop -> 3-hop -> weighted communicability (beta 0.5); walk-based views linear (value / max,
                 colour clipped at q99) with log10-axis distributions
Regions in Allen division order (rows = source). Stats: tables/sc_reps_mouse_stats.csv.
The target-form comparison moved to Ch7 (plot_sc_forms_xspecies.py -> ch7_sc_forms, D7.7).

  python notebooks/NI_talk/06_mouse_prediction/scripts/plot_sc_reps_mouse.py [--svg]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _shared import paths, style  # noqa: E402
from _shared.connectome import group_legend, log_hist, max_scale  # noqa: E402
from mouse_data import DIV_ACRONYM, DIVISIONS  # noqa: E402
from mouse_plot import div_colors, matrix_panel  # noqa: E402

CH = paths.chapter_dir(6)
SC_C = style.MODALITY_COLORS['SC']


def stats_text(row, extra=''):
    return (f'{100 * row.frac_pos:.1f}% of edges > 0{extra}\nmedian (edges) {row.median_pos:.3f}, skew {row.skew_pos:.1f}\n'
            f'ρ(distance) {row.spearman_dist:.2f}, ρ(CGE) {row.spearman_cge:.2f}')


def fig_reps(z, tab, colors):
    beta = float(z['beta'])
    cols = [('W_scaled', 'SC (within-mouse target)\nscaled log W', 'log10(W / 1e-4), scaled', False),
            ('cos', 'Connection-profile\nsimilarity (out)', 'cosine similarity', False),
            ('hop2', '2-hop\nwalks', 'walks / max (log axis)', True),
            ('hop3', '3-hop\nwalks', 'walks / max (log axis)', True),
            (f'comm_b{beta:g}', 'Weighted\ncommunicability', rf'communicability / max, $\beta$ = {beta:g} (log axis)', True)]
    off = ~np.eye(len(z['dist']), dtype=bool)
    fig, axes = plt.subplots(2, len(cols), figsize=(8 * len(cols), 15.5),
                             gridspec_kw=dict(height_ratios=[1.6, 1], hspace=0.25, wspace=0.3))
    for k, (key, title, xl, walk) in enumerate(cols):
        M = z[key].astype(float)
        if walk:
            M = max_scale(M)
        hi = float(np.quantile(M[off], 0.99)) if (walk or key == 'cos') else 1.0
        matrix_panel(axes[0, k], M, 'SC', z['division'], colors, title, src_tgt=(k == 0), labels=(k == 0),
                     vmin=0, vmax=hi)
        axes[0, k].title.set_color(SC_C)
        axes[0, k].title.set_fontweight('bold')
        ax = axes[1, k]
        v = M[off]
        row = tab.loc[key]
        if walk:
            log_hist(ax, v, SC_C)
            txt = stats_text(row)
        else:
            ax.hist(v[v > 0], bins=50, color=SC_C, alpha=0.85)
            txt = stats_text(row, ' (shown)')
        ax.text(0.03 if walk else 0.97, 0.95, txt, transform=ax.transAxes, ha='left' if walk else 'right', va='top',
                fontsize='small')
        ax.set_xlabel(xl)
        ax.set_ylabel('edges' if k == 0 else '')
        ax.set_ylim(0, ax.get_ylim()[1] * 1.5)
    group_legend(fig, [d for d in DIVISIONS if d in set(z['division'])], colors, labels=DIV_ACRONYM, ncol=13, y=0.04)
    fig.suptitle('Mouse SC (within-mouse target) and its dense representations, local → global (directed, rows = source)',
                 fontweight='bold', y=0.95)
    return fig


def main(svg):
    style.use_style('slides')
    z = dict(np.load(CH / 'cache/sc_reps_mouse.npz'))
    tab = pd.read_csv(CH / 'tables/sc_reps_mouse_stats.csv').set_index('rep')
    colors = div_colors()
    formats = ('png', 'svg') if svg else None
    out = style.save_fig(fig_reps(z, tab, colors), 'ch6_sc_reps', 6, formats=formats)
    for o in out:
        print(o)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--svg', action='store_true')
    main(ap.parse_args().svg)
