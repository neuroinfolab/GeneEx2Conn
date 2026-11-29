"""Ch7 figure ch7_sc_forms (cache-only; prep_sc_forms_xspecies.py first): mouse SC target forms for cross-species work.

Columns: Ch6 within-mouse target (scaled log W) | W median-log | W / target volume median-log (directed) |
symmetrised W / target volume median-log (cross-species target, D7.7). Top: matrices in Allen division order
(rows = source for the directed forms). Bottom: positive-edge distributions, with the human SC_QSI_INVVOL median-log
target (consensus edges) overlaid on the median-log forms. Stats: tables/sc_forms_xspecies_stats.csv.

  python notebooks/NI_talk/07_cross_species/scripts/plot_sc_forms_xspecies.py [--svg]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '06_mouse_prediction/scripts'))  # Ch6 plot helpers
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _shared import paths, style  # noqa: E402
from _shared.connectome import group_legend  # noqa: E402
from mouse_data import DIV_ACRONYM, DIVISIONS  # noqa: E402
from mouse_plot import div_colors, matrix_panel  # noqa: E402

CH = paths.chapter_dir(7)
SC_C = style.MODALITY_COLORS['SC']
HUMAN_C = '#7A7A7A'
FORMS = [('W_scaled', 'Ch6 within-mouse target:\nscaled log W', 'log10(W / 1e-4), scaled'),
         ('W_medlog', 'W, median-scaled log\n(directed)', 'log(1 + W / {c_w:.2g}) / max'),
         ('NCD_medlog', 'W / target volume,\nmedian-scaled log (directed)', 'log(1 + NCD / {c_ncd:.2g}) / max'),
         ('NCD_medlog_sym', 'W / target volume, symmetrised,\nmedian-scaled log (cross-species target)',
          'log(1 + NCD$_{{sym}}$ / {c_sym:.2g}) / max')]


def stats_text(row):
    return (f'{100 * row.frac_pos:.1f}% of pairs > 0\nmedian (edges) {row.median_pos:.3f}, skew {row.skew_pos:.1f}\n'
            f'ρ(distance) {row.spearman_dist:.2f}, ρ(CGE) {row.spearman_cge:.2f}')


def fig_forms(z, tab, colors):
    off = ~np.eye(len(z['dist']), dtype=bool)
    hv, hE = z['human_med'], z['human_med_exist']
    c = dict(c_w=float(z['c_w']), c_ncd=float(z['c_ncd']), c_sym=float(z['c_sym']))
    fig, axes = plt.subplots(2, len(FORMS), figsize=(9 * len(FORMS), 16),
                             gridspec_kw=dict(height_ratios=[1.6, 1], hspace=0.25))
    for k, (key, title, xl) in enumerate(FORMS):
        M = z[key]
        matrix_panel(axes[0, k], M, 'SC', z['division'], colors, title, src_tgt=(k == 0), labels=(k == 0))
        if key == 'NCD_medlog_sym':
            axes[0, k].title.set_fontweight('bold')
        ax = axes[1, k]
        v = M[off]
        bins = np.linspace(0, 1, 41)
        ax.hist(v[v > 0], bins=bins, density=True, color=SC_C, alpha=0.85, label='mouse, existing edges (p < 0.05)')
        if key != 'W_scaled':
            ax.hist(hv[hE], bins=bins, density=True, histtype='step', lw=2.5, color=HUMAN_C,
                    label='human SC_QSI_INVVOL median-log,\nconsensus edges (74% of pairs)')
        ax.text(0.97, 0.95, stats_text(tab.loc[key]), transform=ax.transAxes, ha='right', va='top', fontsize='small')
        ax.set_xlabel(xl.format(**c))
        ax.set_ylabel('density' if k == 0 else '')
        ax.set_ylim(0, ax.get_ylim()[1] * 1.5)
        if k == len(FORMS) - 1:
            ax.legend(fontsize=14, loc='center right')
    group_legend(fig, [d for d in DIVISIONS if d in set(z['division'])], colors, labels=DIV_ACRONYM, ncol=13, y=0.04)
    fig.subplots_adjust(top=0.86)
    fig.suptitle('Mouse SC target forms for cross-species work (Oh 2014, 211 regions; W at p < 0.05)',
                 fontweight='bold', y=0.97)
    return fig


def main(svg):
    style.use_style('slides')
    z = dict(np.load(CH / 'cache/sc_forms_xspecies.npz'))
    tab = pd.read_csv(CH / 'tables/sc_forms_xspecies_stats.csv').set_index('form')
    out = style.save_fig(fig_forms(z, tab, div_colors()), 'ch7_sc_forms', 7, formats=('png', 'svg') if svg else None)
    for o in out:
        print(o)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--svg', action='store_true')
    main(ap.parse_args().svg)
