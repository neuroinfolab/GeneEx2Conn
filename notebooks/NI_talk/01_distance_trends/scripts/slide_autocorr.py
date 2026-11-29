"""Slide figures for 'Accounting for autocorrelation effects in human brain maps' (deck slide 25).

Simplified, slide-sized versions built from the Ch1 cache (no refitting):
  figures/slide/ch1_slide_curves.png     distance vs CGE (95%-var PCs; exponential + cubic) | distance vs FC (exponential)
  figures/slide/ch1_slide_matrices.png   zoomed LH Vis + SomMot block: distance kernel e^(-d/λ_FC) | CGE (PCs) | FC
  figures/slide/ch1_slideA_grid.png      --grid: 2 x 3 slide body, rows CGE / FC: curve | cortex brain | zoomed matrix
                                         (brains: figures/slide/cortex/{sa_gene,fc_vis}_brain.png from brain_panel.py
                                         --views left_lateral left_medial --no-cbar; no refit, no Moran rerun)
  tables/gene_moran_I.csv                Moran's I (inverse-distance weights, 400 cortical parcels) for every gene
  cache/maps/<name>.npz                  456-value maps for 08_viewers/scripts/brain_panel.py (vformer_env):
      sa_gene      the top-ranked high-SA gene (AHBA population mean, SRS 0-1)
      fc_g1        FC gradient 1 (diffusion map, subcortex embedded; Ch4 region axes table)
      fc_vis       mean FC to the visual network

HCP-YA S456 throughout (Ch1 default). Run from the repo root in main_env.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _shared import paths  # noqa: E402
from _shared import data as sd  # noqa: E402
from _shared.style import MODALITY_COLORS, use_style  # noqa: E402
from _shared.decay_plot import draw_decay_panel  # noqa: E402
from data.data_load import load_transcriptome, load_coords  # noqa: E402

CH = paths.chapter_dir(1)
CH4 = paths.chapter_dir(4)
OUT = CH / 'figures' / 'slide'
MAPS = CH / 'cache' / 'maps'


def fits(m):
    return dict(np.load(CH / f'cache/fits_{m}_full_all.npz'))


def curves(E, tab):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    xmax = E['bin_edges'][-1]
    spec = [('CGE_pca', 'Correlated gene expression', MODALITY_COLORS['CGE'], (-0.9, 1.1)),
            ('FC', 'Functional connectivity', MODALITY_COLORS['FC'], (-0.35, 1.02))]
    ylabs = {'CGE_pca': 'CGE (r)', 'FC': 'FC (r)'}
    for ax, (m, ylab, c, ylim) in zip(axes, spec):
        sel = np.isfinite(E[m])
        F = fits(m)
        forms = [k[len('curve_'):] for k in F if k.startswith('curve_')]
        r = tab.query('modality == @m and mask == "full" and regions == "all" and fit == "global_exp"').iloc[0]
        draw_decay_panel(ax, E['d'][sel], E[m][sel],
                         dict(centers=F['bin_centers'], mean=F['bin_mean'], sd=F['bin_sd'], n=F['bin_n']),
                         [(f, F['x_grid'], F[f'curve_{f}']) for f in forms], c, xmax, ylim=ylim, ylabel=ylabs[m], title=ylab,
                         text=f'λ = {r.SA_lambda:.0f} mm', point_alpha=0.05)
        ax.set_xlabel('Distance (mm)')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color='black', lw=2.5, label='Exponential'),
         Line2D([], [], color='black', lw=2.5, ls='--', label='Cubic polynomial')]
    from _shared.decay_plot import curve_style
    h = [Line2D([], [], label='Exponential', **{**curve_style('exp', 'black')}),
         Line2D([], [], label='Cubic polynomial', **{**curve_style('poly3', 'black')})]
    fig.legend(handles=h, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def moran(X, coords):
    """Moran's I per column of X (regions x genes) with inverse-distance weights (zero diagonal)."""
    d = np.linalg.norm(coords[:, None] - coords[None], axis=-1)
    W = np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0.0)
    Z = (X - X.mean(0)) / X.std(0)
    n, s0 = len(X), W.sum()
    return (n / s0) * (Z * (W @ Z)).sum(0) / (Z ** 2).sum(0)


def matrices(E, tab):
    atlas = sd.atlas('all')
    lh = (atlas.hemisphere == 'L').to_numpy()[:400] & atlas.network_label.isin(['Vis', 'SomMot']).to_numpy()[:400]
    idx = np.flatnonzero(lh)
    D = sd.load_dist('all')[np.ix_(idx, idx)]
    lam = tab.query('modality == "FC" and mask == "full" and regions == "all" and fit == "global_exp"').iloc[0].SA_lambda
    K = np.exp(-D / lam)
    C = sd.load_cge('all', run_PCA='95var')[np.ix_(idx, idx)]
    Fc = sd.load_hcp('FC', 'all')[np.ix_(idx, idx)]
    for M in (K, C, Fc):
        np.fill_diagonal(M, np.nan)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    spec = [(K, 'Distance kernel  $e^{-d/\\lambda}$', 'Reds', 0, 1),
            (C, 'Correlated gene expression', 'RdBu_r', -1, 1),
            (Fc, 'Functional connectivity', 'RdBu_r', -0.8, 0.8)]
    nv = int((atlas.network_label.to_numpy()[idx] == 'Vis').sum())
    for ax, (M, t, cmap, lo, hi) in zip(axes, spec):
        ax.imshow(M, cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')
        ax.axhline(nv - 0.5, color='black', lw=0.8)
        ax.axvline(nv - 0.5, color='black', lw=0.8)
        ax.set_title(t, fontsize=17)
        ax.set_xticks([nv / 2, nv + (len(idx) - nv) / 2])
        ax.set_xticklabels(['Vis', 'SomMot'], fontsize=14)
        ax.set_yticks([nv / 2, nv + (len(idx) - nv) / 2])
        ax.set_yticklabels(['Vis', 'SomMot'], fontsize=14, rotation=90, va='center')
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_linewidth(0.8)
    fig.suptitle(f'Left-hemisphere visual + somatomotor regions (n = {len(idx)})', fontsize=15, y=0.04)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def grid(E, tab):
    """Slide 25 body: row 1 CGE, row 2 FC; columns distance-decay curve | cortex brain (lateral, medial) | matrix."""
    from matplotlib.lines import Line2D
    from _shared.decay_plot import curve_style
    S = OUT / 'cortex'
    atlas = sd.atlas('all')
    lh = (atlas.hemisphere == 'L').to_numpy()[:400] & atlas.network_label.isin(['Vis', 'SomMot']).to_numpy()[:400]
    idx = np.flatnonzero(lh)[::2]  # every other LH Vis / SomMot parcel
    nv = int((atlas.network_label.to_numpy()[idx] == 'Vis').sum())
    mats = {'CGE_pca': sd.load_cge('all', run_PCA='95var')[np.ix_(idx, idx)],
            'FC': sd.load_hcp('FC', 'all')[np.ix_(idx, idx)]}
    rows = [('CGE_pca', 'Correlated gene expression', MODALITY_COLORS['CGE'], (-0.9, 1.1), 'CGE (r)', 'sa_gene',
             (-1, 1)),
            ('FC', 'Functional connectivity', MODALITY_COLORS['FC'], (-0.35, 1.02), 'FC (r)', 'fc_vis', (-0.8, 0.8))]
    W, H = 12.0, 7.0
    fig = plt.figure(figsize=(W, H), facecolor='white')
    xmax = E['bin_edges'][-1]
    R = lambda x, y, w, h: [x / W, y / H, w / W, h / H]  # inches -> figure fraction
    for r, (m, name, c, ylim, ylab, bname, (lo, hi)) in enumerate(rows):
        top = H - 0.05 - r * 3.3
        y0, ah = top - 2.55, 2.0  # axes bottom / height (in)
        fig.text(0.1 / W, (top - 0.18) / H, name, fontsize=19, fontweight='bold', color=c, va='center')
        ax = fig.add_axes(R(0.85, y0, 3.3, ah))
        sel = np.isfinite(E[m])
        F = fits(m)
        forms = [k[len('curve_'):] for k in F if k.startswith('curve_')]
        q = tab.query('modality == @m and mask == "full" and regions == "all" and fit == "global_exp"').iloc[0]
        draw_decay_panel(ax, E['d'][sel], E[m][sel],
                         dict(centers=F['bin_centers'], mean=F['bin_mean'], sd=F['bin_sd'], n=F['bin_n']),
                         [(f, F['x_grid'], F[f'curve_{f}']) for f in forms], c, xmax, ylim=ylim, ylabel=ylab,
                         text=f'λ = {q.SA_lambda:.0f} mm', point_alpha=0.05)
        ax.set_xlabel('Distance (mm)', fontsize=15, labelpad=2)
        ax.set_ylabel(ylab, fontsize=15)
        ax.tick_params(labelsize=13)
        for t in ax.texts:
            t.set_fontsize(15)
        # cortex brain + colourbar
        z = np.load(MAPS / f'{bname}.npz', allow_pickle=True)
        im = plt.imread(S / f'{bname}_brain.png')
        bw = 4.1
        bh = bw * im.shape[0] / im.shape[1]
        bx = fig.add_axes(R(4.6, y0 + 0.75, bw, bh))
        bx.imshow(im)
        bx.axis('off')
        cax = fig.add_axes(R(5.55, y0 + 0.05, 2.2, 0.16))
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap=str(z['cmap']), norm=plt.Normalize(float(z['vmin']),
                          float(z['vmax']))), cax=cax, orientation='horizontal')
        cb.set_ticks([])
        cb.outline.set_visible(False)
        lab = 'SST expression' if bname == 'sa_gene' else 'Mean FC with the visual network'
        cax.text(-0.03, 0.5, 'low', transform=cax.transAxes, ha='right', va='center', fontsize=13)
        cax.text(1.03, 0.5, 'high', transform=cax.transAxes, ha='left', va='center', fontsize=13)
        cax.set_title(lab, fontsize=14, pad=5)
        # matrix
        M = mats[m].copy()
        np.fill_diagonal(M, np.nan)
        mx = fig.add_axes(R(9.35, y0 + 0.1, 2.3, 2.3))
        mx.imshow(M, cmap='RdBu_r', vmin=lo, vmax=hi, interpolation='nearest')
        mx.axhline(nv - 0.5, color='black', lw=0.8)
        mx.axvline(nv - 0.5, color='black', lw=0.8)
        t = [nv / 2 - 0.5, nv + (len(idx) - nv) / 2 - 0.5]
        mx.set_xticks(t, ['Vis', 'SomMot'], fontsize=13)
        mx.set_yticks(t, ['Vis', 'SomMot'], fontsize=13, rotation=90, va='center')
        mx.tick_params(length=0, pad=2)
        mx.set_title('CGE matrix' if m == 'CGE_pca' else 'FC matrix', fontsize=15, pad=4)
        for sp in mx.spines.values():
            sp.set_linewidth(0.8)
    h = [Line2D([], [], label='Exponential', **curve_style('exp', 'black')),
         Line2D([], [], label='Cubic polynomial', **curve_style('poly3', 'black'))]
    fig.legend(handles=h, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(2.5 / W, -0.01), fontsize=13)
    fig.text(10.5 / W, 0.02, f'LH Vis + SomMot parcels (n = {len(idx)})', ha='center', fontsize=12, color='#444444')
    return fig


def write_map(name, vals, cmap, vmin, vmax, label):
    MAPS.mkdir(parents=True, exist_ok=True)
    np.savez(MAPS / f'{name}.npz', vals=np.asarray(vals, float), cmap=cmap, vmin=vmin, vmax=vmax, label=label)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gene', help='gene for the high-SA map (default: top Moran I)')
    ap.add_argument('--grid', action='store_true', help='only draw the 2 x 3 slide body (needs cached maps + brains)')
    a = ap.parse_args()
    use_style('slides')
    OUT.mkdir(parents=True, exist_ok=True)
    E = dict(np.load(CH / 'cache/edges_S456.npz', allow_pickle=True))
    tab = pd.read_csv(CH / 'tables/decay_params.csv')
    if a.grid:
        fig = grid(E, tab)
        fig.savefig(OUT / 'ch1_slideA_grid.png', dpi=300, facecolor='white')
        plt.close(fig)
        print('wrote', OUT / 'ch1_slideA_grid.png')
        return

    fig = curves(E, tab)
    fig.savefig(OUT / 'ch1_slide_curves.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    fig = matrices(E, tab)
    fig.savefig(OUT / 'ch1_slide_matrices.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    # high-SA gene: Moran's I on the 400 cortical parcels with data
    X, genes = load_transcriptome(parcellation='S456', gene_list='0.2', return_valid_genes=True)
    coords = load_coords(parcellation='S456', omit_subcortical=False)
    ok = np.isfinite(X[:400]).all(1)
    I = moran(X[:400][ok], coords[:400][ok])
    rank = pd.DataFrame({'gene': genes, 'moran_I': I}).sort_values('moran_I', ascending=False)
    rank.to_csv(CH / 'tables/gene_moran_I.csv', index=False)
    print('top Moran I genes:', ', '.join(f'{g} {i:.3f}' for g, i in rank.head(15).itertuples(index=False)))
    g = a.gene or rank.gene.iloc[0]
    v = X[:, list(genes).index(g)]
    write_map('sa_gene', v, 'viridis', *np.nanpercentile(v, [2, 98]), f'{g} expression (Moran I = {I[list(genes).index(g)]:.2f})')

    ax = pd.read_csv(CH4 / 'tables/ch4_region_axes_FC_r42f0.csv')  # valid regions only (455); place by label
    at = sd.atlas('all')
    norm = lambda s: s.replace('LH_H_', 'LH_').replace('RH_H_', 'RH_').replace('LH_H-', 'LH-').replace('RH_H-', 'RH-')
    lut = dict(zip(ax.label.map(norm), ax.fc_g1))  # Ch4 labels carry an extra '_H' after the hemisphere
    g1 = np.array([lut.get(a, lut.get(b, np.nan)) for a, b in zip(at.label, at.label_7network)], float)
    print('fc_g1 mapped regions:', np.isfinite(g1).sum())
    m = np.nanpercentile(np.abs(g1), 98)
    write_map('fc_g1', g1, 'RdBu_r', -m, m, 'FC gradient 1')
    Y = np.load(CH4 / 'cache/pop_FC.npz')['y'].copy()
    np.fill_diagonal(Y, np.nan)
    vis = (sd.atlas('all').network_label == 'Vis').to_numpy()
    fv = np.nanmean(Y[:, vis], axis=1)
    m = np.nanpercentile(np.abs(fv), 98)
    write_map('fc_vis', fv, 'RdBu_r', -m, m, 'Mean FC with the visual network')
    print('wrote', OUT, MAPS)


if __name__ == '__main__':
    main()
