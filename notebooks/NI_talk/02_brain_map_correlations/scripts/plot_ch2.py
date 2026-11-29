"""Ch2 step 3: figures, read from cache/ and tables/ only (run build_cache.py and correlate.py first).

  ch2_modalities         the 7 modality matrices (S400) in the shared connectome style:
                         top = ours (HCP-YA FC, log SC; AHBA CGE), bottom = Hansen 2023 (receptor, laminar, metabolic, MEG)
  ch2_corr_grid          Spearman grid: rows FC (top), SC; columns CGE / receptor / laminar / metabolic / MEG
  ch2_corr_grid_check    the same grid for ours and for Hansen's data (pipeline check), stacked
  ch2_scatter            the grid as edge scatters, styled after Hansen 2023 Fig 1d: x = modality edge weight
                         (Fisher z, as Hansen), y = our FC or log SC (SC > 0 edges), light linear trend, Spearman rho;
                         modality matrices above the column titles, FC / SC matrices left of each row;
                         all matrices red-blue (SC too, 0 = white) with one conceptual low-0-high colorbar

  python notebooks/NI_talk/02_brain_map_correlations/scripts/plot_ch2.py [--target slides|print] [--networks] [--svg]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

from _shared import paths  # noqa: E402
from _shared.connectome import add_small_colorbar, plot_matrix  # noqa: E402
from _shared.style import save_fig, use_style  # noqa: E402

CH = paths.chapter_dir(2)
# cache key -> (panel title, connectome kind)
PANELS_TOP = {'FC': ('FC', 'FC'), 'SC': ('log SC', 'SC'), 'CGE': ('CGE', 'sim')}
PANELS_BOTTOM = {'receptor': ('Receptor', 'sim'), 'laminar': ('Laminar', 'sim'),
                 'metabolic': ('Metabolic', 'sim'), 'MEG': ('MEG', 'sim')}
MODS = ['CGE', 'receptor', 'laminar', 'metabolic', 'MEG']  # columns
CONNS = ['FC', 'SC']  # rows, FC above SC
COL_TITLES = {'CGE': 'correlated gene\nexpression', 'receptor': 'receptor\nsimilarity', 'laminar': 'laminar\nsimilarity',
              'metabolic': 'metabolic\nconnectivity', 'MEG': 'MEG\nconnectivity'}
GRID_LABELS = {'CGE': 'CGE', 'receptor': 'receptor', 'laminar': 'laminar', 'metabolic': 'metabolic', 'MEG': 'MEG'}
CONN_LABEL = {'FC': 'FC (r)', 'SC': 'log SC'}
GRID_TITLES = {'ours': 'Ours', 'hansen': 'Hansen data (check)'}
HANSEN_BLUE = '#2080bf'  # Hansen code/01_show_networks.py scatter colour
TREND_COLOR = '#555555'


def plot_modalities(mats, networks):
    fig = plt.figure(figsize=(17, 9.6))
    gs = GridSpec(2, 8, figure=fig, top=0.9, hspace=0.42, wspace=0.9)
    rows = [(PANELS_TOP, [gs[0, 1:3], gs[0, 3:5], gs[0, 5:7]]),
            (PANELS_BOTTOM, [gs[1, 0:2], gs[1, 2:4], gs[1, 4:6], gs[1, 6:8]])]
    for r, (panels, slots) in enumerate(rows):
        for c, ((key, (title, kind)), slot) in enumerate(zip(panels.items(), slots)):
            ax = fig.add_subplot(slot)
            plot_matrix(mats[key], kind=kind, ax=ax, title=title, hemi_labels=(c == 0), networks=networks)
    fig.text(0.5, 0.955, 'Ours: HCP-YA FC and SC, AHBA CGE', ha='center', va='bottom', fontweight='bold')
    fig.text(0.5, 0.475, 'Hansen et al. 2023', ha='center', va='bottom', fontweight='bold')
    return fig


def rho_matrix(tab, grid):
    return tab[tab.grid == grid].pivot(index='x', columns='y', values='rho').loc[CONNS, MODS].to_numpy()


def draw_grid(ax, R, vmax, col_labels=True):
    im = ax.imshow(R, cmap='RdBu_r', vmin=-vmax, vmax=vmax, aspect='equal')
    for (i, j), v in np.ndenumerate(R):
        ax.text(j, i, f'{v:.2f}', ha='center', va='center', color='white' if abs(v) > 0.6 * vmax else 'black')
    ax.set_yticks(range(len(CONNS)), CONNS)
    ax.set_xticks(range(len(MODS)), [GRID_LABELS[k] for k in MODS] if col_labels else [])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def plot_grid(tab, vmax):
    fig, ax = plt.subplots(figsize=(10, 4))
    im = draw_grid(ax, rho_matrix(tab, 'ours'), vmax)
    add_small_colorbar(fig, ax, im, ticks=[-vmax, 0, vmax])
    ax.set_xlabel('Spearman ρ over edges (SC: SC > 0 edges)', fontsize='small', labelpad=10)
    return fig


def plot_grid_check(tab, vmax):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))
    for k, (ax, g) in enumerate(zip(axes, ['ours', 'hansen'])):
        im = draw_grid(ax, rho_matrix(tab, g), vmax, col_labels=(k == 0))
        ax.set_ylabel(GRID_TITLES[g], fontsize='small', labelpad=12)
    add_small_colorbar(fig, axes[-1], im, ticks=[-vmax, 0, vmax])
    axes[-1].set_xlabel('Spearman ρ over edges (SC: SC > 0 edges)', fontsize='small', labelpad=10)
    return fig


def plot_scatter(mats, tab, pad=0.008):
    """Hansen Fig 1d style (one blue, small rasterised points, square panels, left/bottom spines, rho top left),
    plus a light least-squares line. Matrix margins: modality matrices just above the column titles, FC / SC
    matrices just left of each row's y-axis (placed from the drawn scatter panels, so they hug the labels)."""
    iu = np.triu_indices(400, 1)
    fig = plt.figure(figsize=(22, 10.2))
    gs = GridSpec(2, 5, figure=fig, hspace=0.3, wspace=0.42, left=0.2, right=0.99, top=0.7, bottom=0.08)
    scat = {}
    for r, conn in enumerate(CONNS):
        y_all = mats[conn][iu]
        keep = y_all > 0 if conn == 'SC' else np.ones_like(y_all, dtype=bool)
        for c, mod in enumerate(MODS):
            share = {k: v for k, v in dict(sharex=scat.get((0, c)), sharey=scat.get((r, 0))).items() if v is not None}
            ax = scat[(r, c)] = fig.add_subplot(gs[r, c], **share)
            x = np.arctanh(np.clip(mats[mod][iu], -0.999999, 0.999999))[keep]  # Hansen normalises edge weights by arctanh
            y = y_all[keep]
            ax.scatter(x, y, s=0.75 if conn == 'SC' else 0.2, c=HANSEN_BLUE, alpha=1.0 if conn == 'SC' else 0.25,
                       linewidths=0, rasterized=True)
            slope, icpt = np.polyfit(x, y, 1)
            xs = np.quantile(x, [0.005, 0.995])
            ax.plot(xs, icpt + slope * xs, color=TREND_COLOR, lw=1.5, alpha=0.8)
            rho = tab.query('grid == "ours" and x == @conn and y == @mod').rho.iloc[0]
            ax.text(0.03, 0.97, f'ρ={rho:.2f}', transform=ax.transAxes, ha='left', va='top')
            ax.set_box_aspect(1)
            ax.tick_params(labelleft=True, labelbottom=True)
            if c == 0:
                ax.set_ylabel(CONN_LABEL[conn])
            if r == 0:
                ax.set_title(COL_TITLES[mod])
            if r == len(CONNS) - 1:
                ax.set_xlabel('edge weight')

    # place the margin matrices from the final scatter geometry
    fig.canvas.draw()
    rend, to_fig = fig.canvas.get_renderer(), fig.transFigure.inverted()
    fw, fh = fig.get_size_inches()
    for r, conn in enumerate(CONNS):
        ax0 = scat[(r, 0)]
        pos, bb = ax0.get_position(), ax0.get_tightbbox(rend).transformed(to_fig)
        w = pos.height * fh / fw
        # one shared red-blue scheme in this figure: SC (all >= 0) uses the 'sim' rule, so 0 is white, edges red
        plot_matrix(mats[conn], kind='FC' if conn == 'FC' else 'sim', ax=fig.add_axes([bb.x0 - pad - w, pos.y0, w, pos.height]),
                    colorbar=False)
        if r == 0:
            mat_box = (bb.x0 - pad - w, w)
    for c, mod in enumerate(MODS):
        ax0 = scat[(0, c)]
        pos, bb = ax0.get_position(), ax0.get_tightbbox(rend).transformed(to_fig)
        h = pos.width * fw / fh
        plot_matrix(mats[mod], kind='sim', ax=fig.add_axes([pos.x0, bb.y1 + pad, pos.width, h]), colorbar=False)
        top_box = (bb.y1 + pad, h)
    # conceptual colorbar for every matrix: low -> 0 (neutral) -> high connectivity, no numbers
    x0, w = mat_box
    y0, h = top_box
    cax = fig.add_axes([x0 + 0.1 * w, y0 + 0.45 * h, 0.8 * w, 0.06 * h])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-1, 1), cmap='RdBu_r'), cax=cax, orientation='horizontal')
    cb.set_ticks([-1, 0, 1], labels=['low', '0', 'high'])
    cb.ax.tick_params(length=0, labelsize='small')
    cb.outline.set_linewidth(plt.rcParams['axes.linewidth'])
    cb.ax.set_title('connectivity', fontsize='small', pad=8)
    return fig


def main(target, networks, svg):
    use_style(target)
    fmt = ('png', 'svg') if svg else None
    mats = dict(np.load(CH / 'cache/modalities_S400.npz'))
    meta = json.loads((CH / 'cache/modalities_S400.json').read_text())
    tab = pd.read_csv(CH / 'tables/corr_grid.csv')
    vmax = float(np.ceil(tab.rho.abs().max() * 10) / 10)  # shared by both grids so they are comparable

    figs = {
        'ch2_modalities': plot_modalities(mats, meta['networks'] if networks else None),
        'ch2_corr_grid': plot_grid(tab, vmax),
        'ch2_corr_grid_check': plot_grid_check(tab, vmax),
        'ch2_scatter': plot_scatter(mats, tab),
    }
    for name, fig in figs.items():
        for p in save_fig(fig, name, 2, formats=fmt):
            print(p.relative_to(paths.REPO_ROOT))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--target', default='slides', choices=['slides', 'print'])
    ap.add_argument('--networks', action='store_true', help='draw boxes around the 7-network blocks')
    ap.add_argument('--svg', action='store_true', help='also write SVG (for BioRender)')
    a = ap.parse_args()
    main(a.target, a.networks, a.svg)
