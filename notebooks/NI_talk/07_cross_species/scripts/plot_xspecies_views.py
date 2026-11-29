"""Ch7 figures: what goes into the model and how it relates to the targets, in both species (cache/xspecies_views.npz).

  ch7_1_inputs        transcriptome X and its CGE at matched processing levels (native, z, SRS): human rows on top,
                      mouse (77 FC ROIs) below; SRS is the model input (D7.6)
  ch7_2_cge_distance  CGE vs relative distance (d / 99th-percentile pair distance) at each processing level: human
                      (S456 intra-hemisphere), mouse FC 77 ROIs, mouse Oh 213
  ch7_3_joint_fc      model input X (SRS) -> CGE (SRS) -> FC, human and mouse
  ch7_4_joint_sc      model input X (SRS) -> CGE (SRS) -> SC weighted communicability (beta 0.5), human and mouse Oh 213
Human parcels in S456 order (LH | RH | subcortex); mouse regions in Allen division order.

  python notebooks/NI_talk/07_cross_species/scripts/plot_xspecies_views.py [--target slides|print] [--svg]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '06_mouse_prediction/scripts'))  # Ch6 mouse helpers
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from _shared import paths  # noqa: E402
from _shared.connectome import add_small_colorbar, group_legend, max_scale, plot_matrix  # noqa: E402
from _shared.style import MODALITY_COLORS, save_fig, use_style  # noqa: E402
from mouse_data import DIV_ACRONYM, DIVISIONS  # noqa: E402
from mouse_plot import div_colors, heatmap_panel, matrix_panel  # noqa: E402

CH = paths.chapter_dir(7)
LEVELS = [('native', 'native'), ('z', 'z across regions'), ('srs', 'SRS across regions (model input)')]
SET_STYLE = {'h': ('human (S456, intra-hemisphere)', MODALITY_COLORS['CGE'], '-'),
             'm': ('mouse (77 FC ROIs)', '#8C6D31', '-'),
             'o': ('mouse (Oh 213 SC regions)', '#C9A24E', '--')}


def human_bounds(ax, n):
    """LH | RH | subcortex boundaries for the S456 order (first 400 cortical parcels)."""
    for b in (200, 400):
        ax.axhline(b - 0.5, color='white', lw=1.5)
    ax.set_yticks([100, 300, (400 + n) / 2], ['LH', 'RH', 'sctx'])
    ax.tick_params(axis='y', length=0)


def human_matrix(ax, M, kind, title, **kw):
    if kind == 'comm':
        Ms = max_scale(M)
        off = Ms[~np.eye(len(Ms), dtype=bool)]
        im = plot_matrix(Ms, kind='SC', ax=ax, vmax=float(np.quantile(off, 0.99)), **kw)
    else:
        im = plot_matrix(M, kind=kind, ax=ax, **kw)
    for b in (200, 400):
        ax.axhline(b - 0.5, color='black', lw=0.8)
        ax.axvline(b - 0.5, color='black', lw=0.8)
    ax.set_yticks([100, 300, (400 + len(M)) / 2], ['LH', 'RH', 'sctx'])
    ax.tick_params(axis='y', length=0)
    ax.set_title(title, pad=12)
    return im


def x_panel(fig, ax, X, lvl, title, div=None, colors=None):
    cmap, lo, hi = {'native': ('viridis', None, None), 'z': ('RdBu_r', -3, 3), 'srs': ('viridis', 0, 1)}[lvl]
    if lo is None:
        lo, hi = np.quantile(X, [0.01, 0.99])
    if div is None:
        im = ax.imshow(X, aspect='auto', cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')
        ax.set_xticks([])
        human_bounds(ax, len(X))
        add_small_colorbar(fig, ax, im, ticks=[lo, (lo + hi) / 2, hi], fmt='{:.1f}')
        ax.set_title(title)
    else:
        heatmap_panel(fig, ax, X, div, colors, title, cmap=cmap, vmin=lo, vmax=hi)


def fig_inputs(V, colors):
    fig, axes = plt.subplots(4, 3, figsize=(30, 34))
    for c, (lvl, label) in enumerate(LEVELS):
        x_panel(fig, axes[0, c], V[f'h_X_{lvl}'], lvl, f'Human X, {label}\n{V["h_X_srs"].shape[0]} parcels × 2,820 genes')
        human_matrix(axes[1, c], V[f'h_CGE_{lvl}'], 'sim', f'Human CGE, {label}')
        x_panel(fig, axes[2, c], V[f'm_X_{lvl}'], lvl, f'Mouse X, {label}\n77 FC ROIs × 2,820 genes',
                div=V['m_division'], colors=colors)
        matrix_panel(axes[3, c], V[f'm_CGE_{lvl}'], 'sim', V['m_division'], colors, f'Mouse CGE, {label}', labels=(c == 0))
    axes[2, 0].set_xlabel('mouse native = log10(1 + ISH energy); human native = AHBA parcel means', fontsize='small')
    group_legend(fig, [d for d in DIVISIONS if d in set(V['m_division'])], colors, labels=DIV_ACRONYM, ncol=9, y=0.005)
    fig.suptitle('Model inputs and their CGE at matched processing levels (same 2,820 ortholog genes)',
                 fontweight='bold', y=1.0)
    fig.tight_layout(h_pad=4)
    return fig


def fig_cge_distance(V):
    levels = LEVELS + [('pca', '95%-var PCs (of z)')]
    fig, axes = plt.subplots(1, 4, figsize=(32, 8.5), sharey=True)
    for ax, (lvl, label) in zip(axes, levels):
        lines = []
        for s_, (name, col, ls) in SET_STYLE.items():
            ok = V[f'{s_}_{lvl}_bin_n'] > 0
            ax.plot(V[f'{s_}_{lvl}_bin_centers'][ok], V[f'{s_}_{lvl}_bin_mean'][ok], 'o', ms=6, color=col,
                    mec='white', mew=0.4)
            ax.plot(V['rel_grid'], V[f'{s_}_{lvl}_curve'], ls, color=col, lw=2.5)
            inf, lam, lam_mm, r2, _ = V[f'{s_}_{lvl}_fit']
            lines.append((f'λ {lam:.2f} ({lam_mm:.1f} mm), SA∞ {inf:.2f}', col))
        for k, (txt, col) in enumerate(lines):
            ax.text(0.03, 0.04 + 0.075 * (len(lines) - 1 - k), txt, color=col, transform=ax.transAxes, fontsize=15)
        ax.axhline(0, color='0.6', lw=1, zorder=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, 1.02)
        ax.set_xlabel('distance / 99th-percentile distance')
        ax.set_title(f'CGE, {label}', fontweight='bold')
    axes[0].set_ylabel('CGE (Pearson r)')
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=c, ls=ls, lw=2.5, marker='o', label=n) for n, c, ls in SET_STYLE.values()],
               loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=3)
    fig.suptitle('CGE vs relative distance across species: per-gene normalisation across regions aligns the curves',
                 fontweight='bold', y=1.02)
    fig.tight_layout()
    return fig


def fig_joint(V, colors, target):
    """target: 'FC' (mouse 77 ROIs) or 'SC' (mouse Oh 213; communicability, beta 0.5)."""
    m = 'm' if target == 'FC' else 'o'
    mdiv = V['m_division'] if target == 'FC' else V['o_division']
    fig, axes = plt.subplots(2, 3, figsize=(30, 17))
    x_panel(fig, axes[0, 0], V['h_X_srs'], 'srs', f'Human X (SRS), {len(V["h_X_srs"])} parcels × {V["h_X_srs"].shape[1]:,} genes')
    human_matrix(axes[0, 1], V['h_CGE_srs'], 'sim', 'Human CGE (SRS)')
    mx = V[f'{m}_X_srs']
    x_panel(fig, axes[1, 0], mx, 'srs', f'Mouse X (SRS), {len(mx)} regions × {mx.shape[1]:,} genes', div=mdiv, colors=colors)
    matrix_panel(axes[1, 1], V[f'{m}_CGE_srs'], 'sim', mdiv, colors, 'Mouse CGE (SRS)')
    if target == 'FC':
        human_matrix(axes[0, 2], V['h_FC'], 'FC', 'Human FC (HCP-YA)')
        matrix_panel(axes[1, 2], V['m_FC'], 'FC', mdiv, colors, 'Mouse FC (awake, 77 ROIs)', labels=False)
        title = 'Inputs → CGE → FC in both species'
    else:
        b = float(V['beta'])
        human_matrix(axes[0, 2], V['h_SC_comm'], 'comm', f'Human SC communicability (β {b:g}; QSIRecon SIFT2 / vol)')
        matrix_panel(axes[1, 2], V['o_SC_comm'], 'comm', mdiv, colors,
                     f'Mouse SC communicability (β {b:g}; Oh p < 0.05, directed)', labels=False)
        title = 'Inputs → CGE → SC (weighted communicability) in both species'
    group_legend(fig, [d for d in DIVISIONS if d in set(mdiv)], colors, labels=DIV_ACRONYM, ncol=13, y=0.0)
    fig.suptitle(title, fontweight='bold', y=1.0)
    fig.tight_layout(h_pad=4, w_pad=5)
    return fig


def main(target, svg):
    use_style(target)
    formats = ('png', 'svg') if svg else None
    V = dict(np.load(CH / 'cache/xspecies_views.npz'))
    colors = div_colors()
    out = save_fig(fig_inputs(V, colors), 'ch7_1_inputs', 7, formats=formats)
    out += save_fig(fig_cge_distance(V), 'ch7_2_cge_distance', 7, formats=formats)
    out += save_fig(fig_joint(V, colors, 'FC'), 'ch7_3_joint_fc', 7, formats=formats)
    out += save_fig(fig_joint(V, colors, 'SC'), 'ch7_4_joint_sc', 7, formats=formats)
    for o in out:
        print(o)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--target', default='slides', choices=['slides', 'print'])
    ap.add_argument('--svg', action='store_true')
    a = ap.parse_args()
    main(a.target, a.svg)
