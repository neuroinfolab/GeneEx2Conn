"""Ch1 step 2: distance-trend figures, read from cache/ and tables/ only (run fit_decay.py first).

For each edge mask (full, intra) x region set (cortex, all):
  ch1_decay_<mask>_<regions>        FC | SC | CGE: raw edges (light scatter; --points hexbin for density), bin mean +- SD, global fits
  ch1_focal_fan_<mask>_<regions>    FC | SC: per-region focal curves with the global fit
  ch1_focal_maps_<mask>_<regions>   focal SA-lambda and SA-inf on parcel centroids (axial, left, right)
  ch1_cge_compare_<mask>_<regions>  CGE raw | CGE of 95%-variance PCs (same layout as ch1_decay)
Focal fits that failed or ended at a parameter bound are left out of fans and maps (open circles on maps).
and per region set: ch1_sc_density_<regions> (fraction of edges with SC > 0 vs distance).

  python notebooks/NI_talk/01_distance_trends/scripts/plot_decay.py [--bin-mm 2.5] [--target slides|print] [--svg] [--cge raw|pca]
Figures go to figures/bin_<w>mm/{full_brain,intra_hemi}/{ctx_only,ctx_sub}/ (SC density: figures/bin_<w>mm/sc_density/).
--bin-mm reads the matching fit_decay.py outputs (run fit_decay.py with the same --bin-mm first).
Output is PNG (300 dpi) only unless --svg is given. --cge picks the CGE shown in ch1_decay (default raw).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _shared import paths  # noqa: E402
from _shared import decay  # noqa: E402
from _shared.style import MODALITY_COLORS, MODALITY_LABELS, NEUTRAL, save_fig, use_style  # noqa: E402
from _shared.decay_plot import FORM_LABEL, default_legend_entries, draw_decay_panel, fig_legend  # noqa: E402

CH = paths.chapter_dir(1)
N_REGIONS = {'cortex': 400, 'all': 456}
REGION_TITLE = {'cortex': 'cortex', 'all': 'cortex + subcortex + cerebellum'}
MASK_TITLE = {'full': 'all edges', 'intra': 'intra-hemisphere edges'}
YLIM = {'FC': (-0.35, 1.02), 'SC': (0, 1.0), 'CGE': (-0.9, 1.15), 'CGE_pca': (-0.9, 1.15)}
# CGE_pca (correlation of 95%-variance PC scores, the PCA-input models' features) is drawn in the CGE colour.
COLORS = {**MODALITY_COLORS, 'CGE_pca': MODALITY_COLORS['CGE']}
LABELS = {**MODALITY_LABELS, 'CGE_pca': 'CGE, 95%-var PCs (Pearson r)'}
TITLES = {'CGE': 'CGE', 'CGE_pca': 'CGE (95%-var PCs)'}  # fixed so variants share axes
POINT_SIZE, POINT_ALPHA = 6, 0.14  # raw-edge scatter (shared default 4 / 0.08 is lighter)
MASK_DIR = {'full': 'full_brain', 'intra': 'intra_hemi'}
REGION_DIR = {'cortex': 'ctx_only', 'all': 'ctx_sub'}
CACHE = CH / 'cache'  # set per bin width in main()


def load_fits(m, mask, regions):
    return dict(np.load(CACHE / f'fits_{m}_{mask}_{regions}.npz'))


def edge_subset(E, m, mask, regions):
    nr = N_REGIONS[regions]
    h = E['hemisphere']
    hi, hj = h[E['i']], h[E['j']]
    key = 'CGE_pca_cortex' if (m == 'CGE_pca' and regions == 'cortex') else m  # PCA fit on the 400 cortical regions
    sel = (E['i'] < nr) & (E['j'] < nr) & np.isfinite(E[key])
    if mask == 'intra':
        sel &= (hi == hj) & np.isin(hi, ['L', 'R'])
    if m == 'SC':
        sel &= E[m] > 0
    return E['d'][sel], E[key][sel]


def param_text(tab, m, mask, regions, form):
    r = tab.query('modality == @m and mask == @mask and regions == @regions and fit == @f',
                  local_dict=dict(m=m, mask=mask, regions=regions, f=f'global_{form}')).iloc[0]
    if form == 'poly3':
        return f'cubic R² = {r.r2_bins:.2f}'
    return f'λ = {r.SA_lambda:.1f} mm\nSA∞ = {r.SA_inf:.2f}\nR² = {r.r2_bins:.2f}'  # bin-mean R²; edge R² in the table


def fig_decay(E, tab, mask, regions, points='scatter', mods=('FC', 'SC', 'CGE')):
    fig, axes = plt.subplots(1, len(mods), figsize=(7 * len(mods), 7))
    xmax = E['bin_edges'][-1]
    for ax, m in zip(axes, mods):
        c = COLORS[m]
        d, y = edge_subset(E, m, mask, regions)
        F = load_fits(m, mask, regions)
        forms = [k[len('curve_'):] for k in F if k.startswith('curve_')]
        draw_decay_panel(ax, d, y, dict(centers=F['bin_centers'], mean=F['bin_mean'], sd=F['bin_sd'], n=F['bin_n']),
                         [(f, F['x_grid'], F[f'curve_{f}']) for f in forms], c, xmax, ylim=YLIM[m],
                         ylabel=LABELS[m] + (', SC > 0' if m == 'SC' else ''), title=TITLES.get(m, m),
                         text='\n'.join(param_text(tab, m, mask, regions, f) for f in forms), points=points,
                         point_size=POINT_SIZE, point_alpha=POINT_ALPHA)
        if mask == 'intra':
            for h, ls in [('L', '--'), ('R', ':')]:
                ax.plot(F['bin_centers'], F[f'bin_mean_{h}'], ls, color='black', lw=1, label=f'{h}–{h} mean', zorder=4)
    entries = default_legend_entries()
    if mask == 'intra':
        entries += [('L–L mean', dict(color='black', lw=1, ls='--')), ('R–R mean', dict(color='black', lw=1, ls=':'))]
    fig_legend(fig, entries)
    fig.suptitle(f'Distance trends, HCP-YA S456 ({REGION_TITLE[regions]}; {MASK_TITLE[mask]})', y=1.02)
    fig.tight_layout()
    return fig


def fig_focal_fan(E, mask, regions):
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax, m in zip(axes, ['FC', 'SC']):
        c = MODALITY_COLORS[m]
        F = load_fits(m, mask, regions)
        x = F['x_grid']
        drop = F['focal_failed'] | F['focal_at_bound']  # at-bound fits are unidentified; not drawn
        for curve in F['focal_curves'][~drop]:
            ax.plot(x, curve, color=c, alpha=0.07, lw=0.6, rasterized=True)
        ok = F['bin_n'] > 0
        ax.plot(F['bin_centers'][ok], F['bin_mean'][ok], 'o', ms=6, color=NEUTRAL, mec='none')
        gform = [k for k in F if k.startswith('curve_') and k != 'curve_poly3'][0]
        ax.plot(x, F[gform], color='black', lw=2.5)
        nf, nb = int(F['focal_failed'].sum()), int(F['focal_at_bound'].sum())
        ax.text(0.97, 0.97, f'{len(drop) - drop.sum()} regions drawn\n{nf} failed, {nb} at a bound (not drawn)',
                transform=ax.transAxes, ha='right', va='top', fontsize='small')
        ax.set_xlim(0, x[-1])
        ax.set_xlabel('Euclidean distance (mm)')
        ax.set_ylabel(MODALITY_LABELS[m])
        ax.set_ylim(*YLIM[m])
        ax.set_title(m, color=c, fontweight='bold')
    fig_legend(fig, [('focal (per-region) fits', dict(color='0.4', lw=1.5)), ('global fit', dict(color='black', lw=2.5)),
                     ('bin mean', dict(marker='o', ls='', color=NEUTRAL, ms=8))])
    fig.suptitle(f'Focal distance decay ({REGION_TITLE[regions]}; {MASK_TITLE[mask]})', y=1.02)
    fig.tight_layout()
    return fig


def _brain_views(axes, coords, hemi, vals, failed, cmap, vmin, vmax):
    """Axial (from above), left lateral and right lateral projections of parcel centroids."""
    views = [
        ('axial', np.ones(len(hemi), bool), 0, 1, coords[:, 2]),
        ('left', hemi == 'L', 1, 2, -coords[:, 0]),   # viewed from the left: most lateral (min x) drawn last
        ('right', hemi == 'R', 1, 2, coords[:, 0]),
    ]
    for ax, (name, sel, xi, yi, depth) in zip(axes, views):
        x = coords[:, xi] * (-1 if name == 'right' else 1)  # right view: anterior to the left
        y = coords[:, yi]
        good = sel & ~failed
        o = np.flatnonzero(good)[np.argsort(depth[good])]
        sc = ax.scatter(x[o], y[o], c=vals[o], cmap=cmap, vmin=vmin, vmax=vmax, s=45, edgecolor='black',
                        linewidth=0.25, rasterized=True)
        bad = sel & failed
        ax.scatter(x[bad], y[bad], s=45, facecolor='none', edgecolor='0.6', linewidth=0.6)
        ax.set_aspect('equal')
        ax.axis('off')
    return sc


def fig_focal_maps(E, mask, regions):
    nr = N_REGIONS[regions]
    coords, hemi = E['coords'][:nr], E['hemisphere'][:nr]
    rows = [(m, p) for m in ['FC', 'SC'] for p in ['SA_lambda', 'SA_inf']]
    fig, axes = plt.subplots(len(rows), 3, figsize=(16, 4.2 * len(rows)),
                             gridspec_kw=dict(width_ratios=[0.75, 1.15, 1.15], wspace=0.02))
    for r, (m, p) in enumerate(rows):
        F = load_fits(m, mask, regions)
        vals = F['focal_params'][:, list(F['focal_names']).index(p)]
        failed = F['focal_failed'] | F['focal_at_bound']
        lo, hi = np.nanpercentile(vals[~failed], [2, 98])
        sc = _brain_views(axes[r], coords, hemi, vals, failed, 'viridis' if p == 'SA_lambda' else 'cividis', lo, hi)
        cb = fig.colorbar(sc, ax=axes[r], fraction=0.025, pad=0.01)
        cb.set_label(f'{m} ' + ('λ (mm)' if p == 'SA_lambda' else 'SA∞'), labelpad=14)
        cb.outline.set_visible(False)
        if r == 0:
            for ax, t in zip(axes[r], ['axial (top)', 'left lateral', 'right lateral']):
                ax.set_title(t)
    fig.suptitle(f'Focal decay parameters ({REGION_TITLE[regions]}; {MASK_TITLE[mask]})\nopen circles = failed or at-bound fits',
                 y=1.0)
    return fig


def fig_sc_density(regions):
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for mask, ls in [('full', '-'), ('intra', '--')]:
        F = load_fits('SC', mask, regions)
        ax.plot(F['bin_centers'], F['sc_density'], ls, color=MODALITY_COLORS['SC'], lw=3, label=MASK_TITLE[mask])
    ax.set_xlim(0, F['bin_edges'][-1])
    ax.set_ylim(0, 1)
    ax.set_xlabel('Euclidean distance (mm)')
    ax.set_ylabel('fraction of edges with SC > 0')
    ax.set_title(f'SC density ({REGION_TITLE[regions]})')
    ax.legend()
    fig.tight_layout()
    return fig


def main(target, formats, points='scatter', cge='raw', bin_mm=decay.BIN_MM):
    global CACHE
    CACHE, tables = decay.out_dirs(CH, bin_mm)
    mods = ('FC', 'SC', 'CGE' if cge == 'raw' else 'CGE_pca')
    use_style(target)
    E = dict(np.load(CACHE / 'edges_S456.npz'))
    tab = pd.read_csv(tables / 'decay_params.csv')
    root = decay.bin_tag(bin_mm)
    for regions in N_REGIONS:
        for mask in ['full', 'intra']:
            sub = f'{root}/{MASK_DIR[mask]}/{REGION_DIR[regions]}'
            save_fig(fig_decay(E, tab, mask, regions, points, mods), f'{sub}/ch1_decay_{mask}_{regions}', 1, formats=formats)
            save_fig(fig_decay(E, tab, mask, regions, points, ('CGE', 'CGE_pca')), f'{sub}/ch1_cge_compare_{mask}_{regions}', 1,
                     formats=formats)
            save_fig(fig_focal_fan(E, mask, regions), f'{sub}/ch1_focal_fan_{mask}_{regions}', 1, formats=formats)
            save_fig(fig_focal_maps(E, mask, regions), f'{sub}/ch1_focal_maps_{mask}_{regions}', 1, formats=formats)
        save_fig(fig_sc_density(regions), f'{root}/sc_density/ch1_sc_density_{regions}', 1, formats=formats)
    print('figures ->', CH / 'figures' / root)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--target', default='slides', choices=['slides', 'print'])
    ap.add_argument('--svg', action='store_true', help='also write SVG (editable text, for BioRender)')
    ap.add_argument('--points', default='scatter', choices=['scatter', 'hexbin'], help='how raw edges are drawn')
    ap.add_argument('--cge', default='raw', choices=['raw', 'pca'], help='CGE version in ch1_decay (both in ch1_cge_compare)')
    ap.add_argument('--bin-mm', type=float, default=decay.BIN_MM, help='bin width; must match a fit_decay.py run')
    a = ap.parse_args()
    main(a.target, ('png', 'svg') if a.svg else ('png',), a.points, a.cge, a.bin_mm)
