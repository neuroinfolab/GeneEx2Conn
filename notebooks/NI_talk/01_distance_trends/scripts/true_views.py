"""True-brain statics for the autocorrelation slides, in the spin-null reel layout (curve left, gyrified brain right).

  figures/slide/true/cge_view.png (+ assets/cge_{curve,brain,cbar}.png)
      CGE vs distance of the true brain: cubic fit (black) over the bin means (all-PC CGE on the ranking's own 5 mm,
      0-to-max bins: cache/null_curves_full_bin5mm_archivebins.npz, as the reel) | SST on the folded left hemisphere
  figures/slide/true/fc_view.png (+ assets/fc_{curve,brain,cbar}.png)
      FC vs distance: global exponential fit over all cortical edges (cache/fits_FC_full_cortex.npz, lambda 13 mm, the
      fit the intro animations use; the cortex + subcortex fit is 9 mm because subcortical edges have low FC even at
      short distances) + one visual seed's cortical edges as grey dots (default LH_Vis_14) | FC with that seed on the folded left
      hemisphere, seed in black
*_view.png is the 1920 x 1080 composite; assets/ holds its separate panels (brain on a transparent background).
Layout constants and the curve style come from spin_reel.py, so the statics and the movies stay aligned.
Run from the repo root in vformer_env (~30 s, login node is fine):
  bash notebooks/NI_talk/01_distance_trends/scripts/true_views.sh [--seed LH_Vis_14]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from numpy.polynomial import polynomial as Pn  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import spin_render as sr  # noqa: E402
import spin_reel as rl  # noqa: E402
from _shared.style import use_style  # noqa: E402

CH = sr.CH
OUT = CH / 'figures' / 'slide' / 'true'
ATLAS = sr.REPO / 'data/atlases/atlas-4S456Parcels_dseg_reformatted.csv'
DOT_C, SEED_RGB = '0.55', np.array([0.08, 0.08, 0.08])  # data dots (CGE bin means, seed edges) | seed parcel


def exp_decay(x, inf, lam):  # sim/null.exp_decay
    return inf + (1 - inf) * np.exp(-x / lam)


def axes_style(ax, xmax, ylabel):
    ax.axhline(0, color='0.75', lw=1.2, zorder=0)
    ax.set_xlim(0, xmax)
    ax.set_xticks([0, 50, 100, 150])
    ax.set_xlabel('Distance (mm)', fontsize=rl.FS['axis']), ax.set_ylabel(ylabel, fontsize=rl.FS['axis'])
    ax.tick_params(labelsize=rl.FS['tick'])


def legend(ax, h):
    ax.legend(handles=h, loc='upper right', fontsize=rl.FS['legend'], handlelength=1.0, handletextpad=0.5,
              labelspacing=0.35, borderaxespad=0.2)


def cge_curve(Z):
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.16, top=0.96)
    xmax = Z['edges'][-1]
    xg = np.linspace(0, xmax, 300)
    ax.scatter(Z['centers'], Z['true_mean'], s=46, color=DOT_C, alpha=0.8, lw=0, zorder=3)
    ax.plot(xg, Pn.polyval(xg, Z['true_poly']), color=rl.TRUE_C, lw=4.6, zorder=5)
    ax.set_ylim(-0.65, 1.3), ax.set_yticks([-0.5, 0, 0.5, 1])
    axes_style(ax, xmax, 'CGE (r)')
    legend(ax, [Line2D([], [], color=rl.TRUE_C, lw=4.6, label='True brain, cubic fit'),
                Line2D([], [], color=DOT_C, marker='o', ls='', ms=10, label='Bin means')])
    return fig


def fc_curve(F, d, y, xmax=175):  # same x range as the CGE curve
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.16, top=0.96)
    xg = np.linspace(0, xmax, 300)
    g = F['global_exp']
    ax.scatter(d, y, s=34, color=DOT_C, alpha=0.6, lw=0, zorder=3)
    ax.plot(xg, exp_decay(xg, *g), color=rl.TRUE_C, lw=4.6, zorder=5)
    ax.set_ylim(-0.35, 1.32), ax.set_yticks([0, 0.5, 1])  # headroom for the legend
    axes_style(ax, xmax, 'FC (r)')
    legend(ax, [Line2D([], [], color=rl.TRUE_C, lw=4.6, label=f'Cortex-wide fit, λ = {g[1]:.0f} mm'),
                Line2D([], [], color=DOT_C, marker='o', ls='', ms=10, label='Visual seed edges')])
    return fig


def fc_cbar(lim, label='FC with the seed (r)'):
    fig = plt.figure(figsize=(6.6, 1.75))
    cax = fig.add_axes([0.15, 0.36, 0.70, 0.19])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap='RdBu_r', norm=plt.Normalize(-lim, lim)), cax=cax,
                      orientation='horizontal')
    cb.set_ticks([-lim, 0, lim]), cb.set_ticklabels([f'−{lim:.1f}', '0', f'{lim:.1f}'])
    cb.ax.tick_params(labelsize=rl.FS['cbar_tick'], length=0, pad=4)
    cb.outline.set_visible(False)
    cax.set_title(label, fontsize=rl.FS['cbar'], pad=10)
    return rl.fig_img(fig)


def render(h, rgb):
    sc = sr.Scene(h, size=(1300, 1000))
    sc.camera('lateral'), sc.set_grid(0)
    sc.set_points(h.fold), sc.set_rgb(rgb)
    return sc.shot()


def compose(curve_fig, shot, cbar, title, sub, name):
    A = OUT / 'assets'  # separate panels; the composite stays at the top level
    A.mkdir(parents=True, exist_ok=True)
    curve_fig.savefig(A / f'{name}_curve.png', dpi=300, bbox_inches='tight', facecolor='white')
    curve = rl.fig_img(curve_fig)
    sr.save_png(shot, A / f'{name}_brain.png')
    cbar.save(A / f'{name}_cbar.png')
    cv = Image.new('RGB', (rl.W, rl.H), 'white')
    rl.paste_center(cv, rl.fit_into(curve, *rl.CURVE_BOX), *rl.CURVE_C)
    rl.paste_center(cv, rl.fit_into(Image.fromarray(shot), *rl.BRAIN_BOX), *rl.BRAIN_C)
    rl.paste_center(cv, cbar, rl.BRAIN_C[0], rl.CBAR_Y)
    d = ImageDraw.Draw(cv)
    d.text((rl.BRAIN_C[0], rl.TITLE_Y), title, fill='#222222', font=rl.font(rl.FS['title'], True), anchor='mm')
    if sub:
        d.text((rl.BRAIN_C[0], rl.TITLE_Y + rl.SUB_DY), sub, fill='#555555', font=rl.font(rl.FS['sub']), anchor='mm')
    cv.save(OUT / f'{name}_view.png')
    print('wrote', OUT / f'{name}_view.png')


def main(a):
    use_style('slides')
    OUT.mkdir(parents=True, exist_ok=True)
    # CGE: true brain (SST) + its CGE curve
    z = np.load(CH / 'cache' / 'maps' / 'sa_gene.npz', allow_pickle=True)
    Z = dict(np.load(CH / 'cache' / 'null_curves_full_bin5mm_archivebins.npz'))
    h = sr.Hemi(z, subdiv=a.subdiv)
    compose(cge_curve(Z), render(h, h.true_rgb), rl.colorbar_img(z), 'Gene expression', 'SST (high spatial autocorrelation)', 'cge')
    # FC: seed FC + cortical decay
    F = dict(np.load(CH / 'cache' / 'fits_FC_full_cortex.npz', allow_pickle=True))
    E = np.load(CH / 'cache' / 'edges_S456.npz', allow_pickle=True)
    atlas = pd.read_csv(ATLAS)
    k = int(np.flatnonzero(atlas.label.to_numpy() == a.seed)[0])
    n = len(atlas)
    M, D = np.full((n, n), np.nan), np.zeros((n, n))
    M[E['i'], E['j']] = M[E['j'], E['i']] = E['FC']
    D[E['i'], E['j']] = D[E['j'], E['i']] = E['d']
    row, dist = M[k], D[k]
    ok = np.isfinite(row) & (np.arange(n) != k) & (np.arange(n) < 400)  # cortical partners only
    lim = float(np.round(np.nanpercentile(np.abs(row[ok]), 98), 1))
    hf = sr.Hemi(dict(vals=np.where(ok, row, 0.0), vmin=-lim, vmax=lim, cmap='RdBu_r'), subdiv=a.subdiv)
    rgb = hf.true_rgb.copy()
    rgb[hf.lab == k] = SEED_RGB
    print(f'{a.seed}: {ok.sum()} cortical edges; cortical global lambda {F["global_exp"][1]:.1f} mm')
    compose(fc_curve(F, dist[ok], row[ok]), render(hf, rgb), fc_cbar(lim), 'Functional connectivity',
            f'FC with a visual seed ({a.seed.replace("_", " ")})', 'fc')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', default='LH_Vis_14')
    ap.add_argument('--subdiv', type=int, default=1)
    main(ap.parse_args())
