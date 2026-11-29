"""Curve building blocks for the spin-null slides (reads the null_curves.py cache; no fitting here).

Default: CGE of ALL PCs on the ranking's own bins (5 mm, 0 to the maximum distance; null_curves.py --space full --bin-mm 5
--archive-bins). All-PC CGE is a denoised view of gene-space CGE; on these bins its fit errors track the stored ranking
errors (Spearman 0.89 combined; raw on the same bins reproduces them exactly). On the Ch1 2.5 mm / p99 bins the cubic
fits, and so the errors, change a lot, so those caches are for reference only (--space / --bin-mm / --no-archive-bins
draw them into figures/slide/curves/<space>_bin<mm>mm[_archivebins]/).

  figures/slide/curves/
    curve_true.png, curve_row<r>.png   CGE (95%-var PCs) vs distance for the true brain / spin row r: edges, bin mean +- SD,
                                       exponential (CGE colour) and cubic (dashed) fits, lambda. Same axes for all.
    overlay_bins.png                   bin-mean curves: true brain (black), top 10 nulls (orange), 300 of the 10k spins (muted)
    overlay_fits.png                   the same with cubic fits instead of bin means
    overlay_band.png                   true + top 10 over the 5-95 % band of the 10k spins
    selection_scatter.png              curve-fit error vs spin cost for the 10k spins, top 10 marked
    selection_hist.png                 curve-fit error histogram, top 10 marked
Curve-fit error = standardized exp error + standardized cubic error from the spins file (raw CGE; what the ranking used).
Run from the repo root in main_env:
  python notebooks/NI_talk/01_distance_trends/scripts/plot_null_curves.py [--space full] [--rows 0 4 8 9 9999]
"""
import argparse
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from numpy.polynomial import polynomial as Pn  # noqa: E402

from _shared import paths  # noqa: E402
from _shared import data as sd  # noqa: E402
from _shared.decay_plot import draw_decay_panel  # noqa: E402
from _shared.style import MODALITY_COLORS, use_style  # noqa: E402
from sim.null import exp_decay  # noqa: E402

CH = paths.chapter_dir(1)
OUT = CH / 'figures' / 'slide' / 'curves'
SPINS = paths.REPO_ROOT / 'data/enigma/10000_null_spins.csv'
TRUE_C, SEL_C, REST_C = '#111111', '#F28E2B', '#E3AFA8'  # true brain | top 10 nulls (house test orange) | 10k spins
YLIM, YLAB = (-0.9, 1.1), 'CGE (r)'
NSEL = 10


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=300, bbox_inches='tight', facecolor='white', transparent=False)
    plt.close(fig)
    print('wrote', OUT / name)



def panel(d, y, Z, mean, sd_, e, p, text):
    fig, ax = plt.subplots(figsize=(5.4, 3.9))
    xg = np.linspace(0, Z['edges'][-1], 300)
    draw_decay_panel(ax, d, y, dict(centers=Z['centers'], mean=mean, sd=sd_, n=Z['n']),
                     [('exp', xg, exp_decay(xg, *e)), ('poly3', xg, Pn.polyval(xg, p))], MODALITY_COLORS['CGE'],
                     Z['edges'][-1], ylim=YLIM, ylabel=YLAB, text=text, point_alpha=0.04, point_size=3,
                     xlabel='Distance (mm)')
    ax.set_xticks([0, 50, 100, 150])
    return fig


def overlay(Z, kind, rest_idx):
    fig, ax = plt.subplots(figsize=(5.4, 3.9))
    x, xg = Z['centers'], np.linspace(0, Z['edges'][-1], 300)
    curve = (lambda i: (x, Z['null_mean'][i])) if kind == 'bins' else (lambda i: (xg, Pn.polyval(xg, Z['null_poly'][i])))
    if kind == 'band':
        lo, hi = np.nanpercentile(Z['null_mean'], [5, 95], axis=0)
        ax.fill_between(x, lo, hi, color=REST_C, alpha=0.45, lw=0)
    else:
        for i in rest_idx:
            ax.plot(*curve(i), color=REST_C, lw=0.6, alpha=0.35, zorder=1)
    for i in range(NSEL):
        ax.plot(*(curve(i) if kind != 'band' else (x, Z['null_mean'][i])), color=SEL_C, lw=2.0, zorder=3)
    tx, ty = (x, Z['true_mean']) if kind != 'fits' else (xg, Pn.polyval(xg, Z['true_poly']))
    ax.plot(tx, ty, color=TRUE_C, lw=3.0, zorder=5)
    ax.set_xlim(0, Z['edges'][-1]), ax.set_ylim(-0.65, 1.05)
    ax.set_xticks([0, 50, 100, 150]), ax.set_yticks([-0.5, 0, 0.5, 1])
    ax.set_xlabel('Distance (mm)'), ax.set_ylabel(YLAB)
    rest_lab = '5–95 % of 10k spins' if kind == 'band' else '10k spins'
    h = [Line2D([], [], color=TRUE_C, lw=3, label='True brain'), Line2D([], [], color=SEL_C, lw=2.5, label='Top 10 nulls'),
         Line2D([], [], color=REST_C, lw=6 if kind == 'band' else 2, alpha=0.6 if kind == 'band' else 1, label=rest_lab)]
    ax.legend(handles=h, loc='upper right', fontsize=15, handlelength=1.4)
    return fig


def selection(Z):
    err = Z['sa_error'] + Z['poly_error']
    cost = Z['total_cost'] / 1000
    sel = np.arange(NSEL)
    fig = plt.figure(figsize=(5.6, 4.6))
    ax = fig.add_axes([0.16, 0.15, 0.62, 0.6])
    hx = fig.add_axes([0.16, 0.77, 0.62, 0.16], sharex=ax)
    ax.scatter(err, cost, s=3, color='#BDBDBD', alpha=0.5, lw=0, rasterized=True)
    ax.scatter(err[sel], cost[sel], s=46, color=SEL_C, ec='white', lw=0.6, zorder=3)
    ax.set_xlabel('Curve-fit error'), ax.set_ylabel('Spin cost (×10³ mm)')
    hx.hist(err, bins=80, color='#BDBDBD', edgecolor='white', linewidth=0.3)
    for e in err[sel]:
        hx.axvline(e, color=SEL_C, lw=1.2)
    hx.axis('off')
    ax.text(0.98, 0.96, '10k spins', transform=ax.transAxes, ha='right', va='top', fontsize=15, color='#333333')
    ax.text(0.98, 0.84, f'Top {NSEL} nulls', transform=ax.transAxes, ha='right', va='top', fontsize=15, color=SEL_C,
            fontweight='bold')
    return fig


def hist(Z):
    err = Z['sa_error'] + Z['poly_error']
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.hist(err, bins=80, color='#BDBDBD', edgecolor='white', linewidth=0.3)
    for e in err[:NSEL]:
        ax.axvline(e, color=SEL_C, lw=1.6)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    ax.set_xlabel('Curve-fit error'), ax.set_ylabel('Spins')
    ax.text(0.97, 0.94, '10k spins', transform=ax.transAxes, ha='right', va='top', fontsize=15, color='#333333')
    ax.text(0.97, 0.78, f'Top {NSEL} nulls', transform=ax.transAxes, ha='right', va='top', fontsize=15,
            color=SEL_C, fontweight='bold')
    return fig


def main(a):
    global OUT
    use_style('slides')
    from null_curves import SPACES, out_path
    Z = dict(np.load(out_path(a.space, a.bin_mm, a.archive_bins)))
    if (a.space, a.bin_mm, a.archive_bins) != ('full', 5.0, True):
        OUT = OUT / out_path(a.space, a.bin_mm, a.archive_bins).stem.replace('null_curves', 'cache')
    C = sd.load_cge('all', run_PCA=SPACES[a.space])
    D = sd.load_dist('all')
    iu = np.triu_indices(len(C), 1)
    lam = lambda e: f'λ = {e[1]:.0f} mm'  # noqa: E731
    y = C[iu]
    ok = np.isfinite(y)
    save(panel(D[iu][ok], y[ok], Z, Z['true_mean'], Z['true_sd'], Z['true_exp'], Z['true_poly'], lam(Z['true_exp'])),
         'curve_true.png')
    S = pd.read_csv(SPINS, usecols=['cortical_spins', 'subcortical_spins'])
    for r in a.rows:
        p = np.r_[ast.literal_eval(S.cortical_spins[r]), np.asarray(ast.literal_eval(S.subcortical_spins[r])) + 400]
        y = C[np.ix_(p, p)][iu]
        ok = np.isfinite(y)
        b = np.digitize(D[iu][ok], Z['edges']) - 1
        sdv = np.array([y[ok][b == k].std() if (b == k).any() else np.nan for k in range(len(Z['centers']))])
        save(panel(D[iu][ok], y[ok], Z, Z['null_mean'][r], sdv, Z['null_exp'][r], Z['null_poly'][r],
                   lam(Z['null_exp'][r])), f'curve_row{r}.png')
    rng = np.random.default_rng(0)
    rest = rng.choice(np.arange(NSEL, len(Z['null_mean'])), 300, replace=False)
    for kind in ('bins', 'fits', 'band'):
        save(overlay(Z, kind, rest), f'overlay_{kind}.png')
    save(selection(Z), 'selection_scatter.png')
    save(hist(Z), 'selection_hist.png')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rows', type=int, nargs='+', default=list(range(10)) + [9999])
    ap.add_argument('--space', choices=['full', 'pca95', 'raw'], default='full')
    ap.add_argument('--bin-mm', type=float, default=5.0)
    ap.add_argument('--no-archive-bins', dest='archive_bins', action='store_false')
    main(ap.parse_args())
