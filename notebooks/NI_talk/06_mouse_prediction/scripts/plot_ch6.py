"""Ch6 figures (mouse; what goes into the models and the targets), read from cache/ and tables/ only.

Run prep_eda.py (Oh 213: SC, ISH, CGE, fits) and prep_fc.py (Gozzi FC, 77-ROI ISH, shared regions) first.
  ch6_1_transcriptome  model-input transcriptomes in native mouse SRS (per gene across regions): Oh 213 | FC 77 ROIs
  ch6_2_cge            CGE under each processing (raw, z, SRS, 95%-var PCs) on Oh 213 + CGE vs distance
  ch6_3_fc             mean awake FC: 162 ROIs (R | L), the 77 right-hemisphere modelling ROIs, FC vs distance
  ch6_4_sc             Oh SC: p < 0.05 (main), all W > 0, weighted communicability + SC vs distance
  ch6_5_shared         the regions shared by FC and SC (exact Allen matches): CGE forms, FC, SC
Regions in Allen division order; SC is directed (rows = source).

  python notebooks/NI_talk/06_mouse_prediction/scripts/plot_ch6.py [--target slides|print] [--svg]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _shared import paths  # noqa: E402
from _shared.connectome import group_legend, plot_matrix  # noqa: E402
from _shared.decay_plot import default_legend_entries, fig_legend  # noqa: E402
from _shared.style import MODALITY_COLORS, save_fig, use_style  # noqa: E402
from mouse_data import DIV_ACRONYM, DIVISIONS  # noqa: E402
from mouse_plot import div_colors, fit_panel, heatmap_panel, matrix_panel  # noqa: E402

CH = paths.chapter_dir(6)
FC_C, SC_C, CGE_C = MODALITY_COLORS['FC'], MODALITY_COLORS['SC'], MODALITY_COLORS['CGE']
CGE_FORMS = [('CGE_raw', 'raw energy', (0.4, 1.02)), ('CGE_z', 'z (combZ)', (-0.75, 1.05)),
             ('CGE_srs', 'SRS', (-0.75, 1.05)), ('CGE_pca', '95%-var PCs', (-0.75, 1.05))]


def legend(fig, divs, colors, y=0.02):
    group_legend(fig, [d for d in DIVISIONS if d in set(divs)], colors, labels=DIV_ACRONYM, ncol=13, y=y)


def fig_transcriptome(M, C, colors):
    fig, axes = plt.subplots(1, 2, figsize=(30, 9.5))
    heatmap_panel(fig, axes[0], M['X_srs'], M['division'], colors,
                  f'Oh 213 regions (SC set) × {M["X_srs"].shape[1]:,} genes',
                  xlabel='genes measured in all regions (GRCm39 order)')
    heatmap_panel(fig, axes[1], C['X77_srs'], C['division77'], colors,
                  f'77 FC ROIs × {C["X77_srs"].shape[1]:,} genes',
                  xlabel='orthologs of the human 0.2 genes, measured in all 77 ROIs')
    legend(fig, M['division'], colors, y=0.04)
    fig.suptitle('Mouse transcriptome, native SRS (each gene scaled robust sigmoid across regions): the model input',
                 fontweight='bold', y=1.0)
    fig.tight_layout(w_pad=6)
    return fig


def fig_cge(M, E, tab, colors):
    fig, axes = plt.subplots(2, 4, figsize=(32, 15.5))
    for c, (k, label, ylim) in enumerate(CGE_FORMS):
        matrix_panel(axes[0, c], M[k], 'sim', M['division'], colors, f'CGE, {label}', labels=(c == 0))
        F = dict(np.load(CH / f'cache/fits_{k}.npz'))
        fit_panel(axes[1, c], F, tab, k, E['d_und'], E[k], CGE_C, 'CGE (Pearson r)', f'CGE, {label}', ylim)
    fig_legend(fig, default_legend_entries(cubic=True, pairs=True))
    fig.suptitle('Mouse CGE (Oh 213 regions) under each processing, and CGE vs distance', fontweight='bold', y=1.0)
    fig.tight_layout(h_pad=4)
    return fig


def fig_fc(C, colors):
    tab = pd.read_csv(CH / 'tables/fc_decay_params.csv')
    F, order, div81 = C['F'], C['div_order'], C['division81']
    rows = np.r_[order, order + 81]
    fig, axes = plt.subplots(1, 3, figsize=(30, 9))
    ax = axes[0]
    plot_matrix(F[np.ix_(rows, rows)], kind='FC', ax=ax)
    from _shared.connectome import add_group_bars
    add_group_bars(ax, np.r_[div81[order], div81[order]], colors, labels=None)
    ax.axhline(80.5, color='black', lw=1.5)
    ax.axvline(80.5, color='black', lw=1.5)
    ax.text(-0.09, 0.75, 'R', transform=ax.transAxes, ha='center', va='center')
    ax.text(-0.09, 0.25, 'L', transform=ax.transAxes, ha='center', va='center')
    ax.set_title('Mean awake FC, 162 ROIs', pad=24)
    matrix_panel(axes[1], C['F77'], 'FC', C['division77'], colors, 'Right hemisphere, 77 ROIs with ISH (modelling set)')
    Fz = dict(np.load(CH / 'cache/fits_FC.npz'))
    iu = np.triu_indices(81, 1)
    d, y = C['D81'][iu], C['F81'][iu]
    ok = np.isfinite(d)
    fit_panel(axes[2], Fz, tab, 'FC', d[ok], y[ok], FC_C, 'FC (Pearson r)', 'FC vs distance (81 right ROIs)', (-0.4, 1.02))
    fig_legend(fig, default_legend_entries(cubic=False, pairs=True))
    legend(fig, C['division77'], colors, y=-0.06)
    fig.suptitle('Mouse FC (awake rs-fMRI, Gozzi lab via Hansen 2026; N = 10, Fisher-z mean)', fontweight='bold', y=1.0)
    fig.tight_layout(w_pad=5)
    return fig


def fig_sc(M, E, tab, colors):
    off = ~np.eye(len(M['D']), dtype=bool)
    fig, axes = plt.subplots(2, 3, figsize=(27, 16))
    matrix_panel(axes[0, 0], M['SC_p05'], 'SC', M['division'], colors, 'SC, p < 0.05 (main)', src_tgt=True)
    matrix_panel(axes[0, 1], M['SC_all'], 'SC', M['division'], colors, 'SC, all W > 0', labels=False)
    matrix_panel(axes[0, 2], M['SC_p05_comm'], 'comm', M['division'], colors,
                 f'Weighted communicability (β = {float(M["comm_beta"]):g})', labels=False)
    d, sc = E['d_dir'], E['SC_p05']
    fit_panel(axes[1, 0], dict(np.load(CH / 'cache/fits_Pedge_SC_p05.npz')), tab, 'Pedge_SC_p05', d,
              (sc > 0).astype(float), SC_C, 'P(edge)', 'P(edge), p < 0.05', (0, 0.3), points='none', show_sd=False)
    fit_panel(axes[1, 1], dict(np.load(CH / 'cache/fits_SC_p05.npz')), tab, 'SC_p05', d[sc > 0], sc[sc > 0], SC_C,
              'SC strength (scaled log W), W > 0', 'Strength, p < 0.05', (0, 1.0))
    cm = M['SC_p05_comm'] / M['SC_p05_comm'][off].max()
    fit_panel(axes[1, 2], dict(np.load(CH / 'cache/fits_SC_p05_comm.npz')), tab, 'SC_p05_comm', M['D'][off], cm[off],
              SC_C, 'communicability / max', 'Communicability', (0, 0.6))
    fig_legend(fig, default_legend_entries(cubic=False))
    legend(fig, M['division'], colors, y=-0.03)
    fig.suptitle('Mouse SC (Oh 2014, 213 regions, right hemisphere; directed, rows = source)', fontweight='bold', y=1.0)
    fig.tight_layout(h_pad=4)
    return fig


def fig_shared(C, colors):
    div = C['oh_division']
    panels = [[('CGE_z', 'sim', 'CGE, z'), ('CGE_srs', 'sim', 'CGE, SRS'), ('CGE_pca', 'sim', 'CGE, 95%-var PCs')],
              [('FC', 'FC', 'FC (main)'), ('SC_p05_sym', 'SC', 'SC, p < 0.05, sym. (main)'),
               ('SC_p05_comm_sym', 'comm', 'SC communicability, sym.')]]
    fig, axes = plt.subplots(2, 3, figsize=(25, 16))
    for r, row in enumerate(panels):
        for c, (k, kind, title) in enumerate(row):
            matrix_panel(axes[r, c], C[f'shared_{k}'], kind, div, colors, title, labels=(c == 0))
    legend(fig, div, colors, y=0.0)
    fig.suptitle(f'The {len(div)} regions with both FC and SC (FC ROIs that are exact Oh regions; right hemisphere)',
                 fontweight='bold', y=1.0)
    fig.tight_layout(h_pad=4, w_pad=5)
    return fig


def main(target, svg):
    use_style(target)
    formats = ('png', 'svg') if svg else None
    M = dict(np.load(CH / 'cache/mouse_matrices.npz'))
    E = dict(np.load(CH / 'cache/mouse_edges.npz'))
    C = dict(np.load(CH / 'cache/mouse_fc.npz'))
    tab = pd.read_csv(CH / 'tables/mouse_decay_params.csv')
    colors = div_colors()
    out = []
    out += save_fig(fig_transcriptome(M, C, colors), 'ch6_1_transcriptome', 6, formats=formats)
    out += save_fig(fig_cge(M, E, tab, colors), 'ch6_2_cge', 6, formats=formats)
    out += save_fig(fig_fc(C, colors), 'ch6_3_fc', 6, formats=formats)
    out += save_fig(fig_sc(M, E, tab, colors), 'ch6_4_sc', 6, formats=formats)
    out += save_fig(fig_shared(C, colors), 'ch6_5_shared', 6, formats=formats)
    for o in out:
        print(o)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--target', default='slides', choices=['slides', 'print'])
    ap.add_argument('--svg', action='store_true')
    a = ap.parse_args()
    main(a.target, a.svg)
