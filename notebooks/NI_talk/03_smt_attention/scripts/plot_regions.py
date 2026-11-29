"""Ch3 figures: region x region similarity on the held-out test regions (CPU; reads full/cache + full/tables only).

  ch3_triptych           gene expression -> bilinear low-rank -> SMT embedding -> SMT integrated gradients ->
                         connectivity (FC fingerprints of the held-out regions to the training regions); HCP FC, seed A.
                         Under each model panel: rho with FC, and rho with FC beyond expression similarity.
  ch3_region_similarity  one row: raw expression (not centred) | PCA | SMT embedding | attention | IG (seed A);
                         a second row under the SMT panels for seed B (seed replication).
Regions in network order (Yeo-7, then subcortex, cerebellum); one shared colour scale.

  python notebooks/NI_talk/03_smt_attention/scripts/plot_regions.py [--svg]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _shared import paths  # noqa: E402
from _shared.connectome import add_group_bars, group_legend, plot_matrix  # noqa: E402
from _shared.style import use_style  # noqa: E402

CH = paths.chapter_dir(3)
NET_COLORS = {'Vis': '#781286', 'SomMot': '#4682B4', 'DorsAttn': '#00760E', 'SalVentAttn': '#C43AFA',
              'Limbic': '#DCF8A4', 'Cont': '#E69422', 'Default': '#CD3E4E', 'Subcortical': '#8C8C8C',
              'Cerebellum': '#3D3D3D'}
VLIM = 0.8
TRIPTYCH = [('expr_raw', 'Gene expression', '{d:,} genes'), ('bilinear', 'Bilinear low-rank', '{d} per region'),
            ('emb_A', 'SMT embedding', '{d} per region'),
            ('ig_A', 'SMT integrated gradients', '{d} per region'), ('fc', 'Connectivity (FC)', 'held-out regions')]
GRID = [('expr_raw_nc', 'Gene expression\nraw, not centred'), ('expr_pca', 'Gene expression\nPCA'),
        ('emb', 'SMT embedding'), ('attn', 'SMT attention\nreceived (layer 1)'), ('ig', 'SMT integrated\ngradients')]


def panel(ax, M, nets):
    im = plot_matrix(M, kind='sim', ax=ax, networks=nets, vmin=-VLIM, vmax=VLIM, cmap='RdBu_r', colorbar=False)
    add_group_bars(ax, list(nets), NET_COLORS, sides=('left', 'top'), width=0.03)
    return im


def fig_triptych(S, R, P, dims):
    nets = S['networks']
    panels = [t for t in TRIPTYCH if t[0] in S['names']]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 7.4), constrained_layout=True)
    for ax, (key, title, sub) in zip(axes, panels):
        im = panel(ax, S[key], nets)
        ax.set_title(f'{title}\n{sub.format(d=dims.get(key, 0))}', fontsize=20, pad=22)
        if key == 'fc':
            note = f'n = {len(S[key])} test regions'
        elif key == 'expr_raw':
            note = f"ρ with FC {R.loc[key, 'fc']:.2f}"
        else:
            note = f"ρ with FC {R.loc[key, 'fc']:.2f}\nbeyond expression {P.loc[key, 'fc']:.2f}"
        ax.text(0.5, -0.03, note, transform=ax.transAxes, ha='center', va='top', fontsize=17)
    fig.colorbar(im, ax=axes, shrink=0.6, pad=0.01, ticks=[-VLIM, 0, VLIM], label='Region similarity (r)')
    group_legend(fig, list(dict.fromkeys(nets)), NET_COLORS, ncol=9, y=-0.02)
    return fig


def fig_grid(S, R):
    """Top row: expression (raw not centred, PCA) then SMT panels for seed A; bottom row: seed B under the SMT panels."""
    nets = S['networks']
    fig, axes = plt.subplots(2, len(GRID), figsize=(5.3 * len(GRID), 12), constrained_layout=True)
    for c, (key, title) in enumerate(GRID):
        smt = not key.startswith('expr')
        for r, seed in enumerate(('A', 'B')):
            ax = axes[r, c]
            k = f'{key}_{seed}' if smt else key
            if not smt and r == 1:
                ax.axis('off')
                continue
            if key == 'expr_raw_nc':  # correlations near 1: own symmetric range and colour bar
                M = S[k]
                lim = float(np.abs(np.quantile(M[np.triu_indices(len(M), 1)], [0.01, 0.99])).max())
                plot_matrix(M, kind='sim', ax=ax, networks=nets, vmin=-lim, vmax=lim, cmap='RdBu_r', colorbar=True)
                add_group_bars(ax, list(nets), NET_COLORS, sides=('left', 'top'), width=0.03)
            else:
                im = panel(ax, S[k], nets)
            ax.set_title(f'{title}' + (f'\nseed {seed}' if smt else ''), fontsize=17, pad=20)
            if smt and r == 1:
                note = f"ρ seed A vs B {R.loc[k, f'{key}_A']:.2f}"
            elif key == 'expr_raw_nc':
                note = f'n = {len(S[k])} test regions'
            else:
                note = f"ρ vs raw expression {R.loc[k, 'expr_raw_nc']:.2f}"
            ax.text(0.5, -0.03, note, transform=ax.transAxes, ha='center', va='top', fontsize=15)
    fig.colorbar(im, ax=axes[:, 1:], shrink=0.45, pad=0.01, ticks=[-VLIM, 0, VLIM], label='Region similarity (r)')
    group_legend(fig, list(dict.fromkeys(nets)), NET_COLORS, ncol=9, y=-0.005)
    return fig


def main(a):
    use_style('slides')
    S = np.load(CH / 'full' / 'cache' / 'region_similarity.npz', allow_pickle=True)
    T = pd.read_csv(CH / 'full' / 'tables' / 'ch3_region_similarity.csv')
    R = T.pivot(index='a', columns='b', values='spearman_rho')
    P = T.pivot(index='a', columns='b', values='rho_beyond_expr')
    dims = dict(zip(S['names'], S['dims']))
    out = CH / 'full' / 'figures'
    out.mkdir(exist_ok=True)
    for name, fig in (('ch3_triptych', fig_triptych(S, R, P, dims)), ('ch3_region_similarity', fig_grid(S, R))):
        for f in (('png', 'svg') if a.svg else ('png',)):
            fig.savefig(out / f'{name}.{f}', dpi=300)
        plt.close(fig)
    print(f'wrote {out}/ch3_triptych.png, ch3_region_similarity.png')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--svg', action='store_true')
    main(p.parse_args())
