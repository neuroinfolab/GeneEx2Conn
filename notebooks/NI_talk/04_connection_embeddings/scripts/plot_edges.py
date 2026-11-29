"""Ch4 H2a figures for one TAG (<FC|SC>_<split>; CPU, seconds; no model imports). Reads cache/edges/<TAG>.npz,
cache/embed/<TAG>_<regions>_<space>_<method>.npz and tables/ch4_knn_readout_<TAG>.csv.

  figures/h2_embeddings/<method>/ch4_h2_<method>_<TAG>_<regions>.png   6 panels (raw, PCA, bilinear, SMT embedding,
        SMT IG, SMT decoder last layer): region pairs coloured by the target; training edges small, held-out test edges outlined; title = kNN r
  (interactive exploration: export_viewer.py -> figures/viewer/ch4_edge_viewer.html)
  figures/h2_embeddings/ch4_h2_knn_readout_<TAG>.png                   kNN readout r per space, all regions vs cortex
Methods: umap, phate (each rendered only if its caches exist). Region sets: all, cortex (no subcortex / cerebellum).

  python notebooks/NI_talk/04_connection_embeddings/scripts/plot_edges.py --tag FC_s42f3 [--svg]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _shared import paths  # noqa: E402
from _shared.style import use_style  # noqa: E402

CH4 = paths.chapter_dir(4)
SPACES = ('raw', 'pca', 'bilinear', 'smt_emb', 'smt_ig', 'smt_head')
REGION_SETS = ('all', 'cortex')
METHODS = ('umap', 'phate')
NAMES = {'raw': 'Gene expression (raw)', 'pca': 'Gene expression (PCA)', 'bilinear': 'Bilinear low-rank',
         'smt_emb': 'SMT embedding', 'smt_ig': 'SMT integrated gradients',
         'smt_head': 'SMT decoder (last layer)'}
REGION_LABELS = {'all': 'all regions', 'cortex': 'cortex only'}
COLORS = {'raw': '#9E9E9E', 'pca': '#6B6B6B', 'bilinear': '#3775BA', 'smt_emb': '#B64342', 'smt_ig': '#C77B30', 'smt_head': '#7A1F1F'}
CMAP = {'FC': ('RdBu_r', True), 'SC': ('YlGnBu', False)}  # colormap, symmetric about 0


def load(tag, method, regions):
    """Edge table + 2-D coordinates of every space for one method and region set, or None if not cached."""
    files = [CH4 / 'cache' / 'embed' / f'{tag}_{regions}_{s}_{method}.npz' for s in SPACES]
    if not all(f.exists() for f in files):
        return None
    z = np.load(CH4 / 'cache' / 'edges' / f'{tag}.npz', allow_pickle=True)
    U, sel = {'networks': z['networks'], 'labels': z['labels']}, None
    for s, f in zip(SPACES, files):
        e = np.load(f)
        if sel is not None and not np.array_equal(sel, e['sel']):
            raise ValueError(f'{method}/{regions} caches use different edge samples; rerun edge_spaces.py --force')
        sel, U[s] = e['sel'], e['xy']
    U.update(pairs=z['pairs'][sel], split=z['split'][sel], fc=z['y'][sel])
    return U


def readout_of(T, regions):
    return T[(T.edges == 'all') & (T.regions == regions)].set_index('space').knn_r.reindex(SPACES)


def fig_embedding(U, readout, vmax, method, regions, target):
    test = U['split'] == 'test'
    fc = U['fc']
    cmap, sym = CMAP[target]
    vmin = -vmax if sym else float(np.quantile(fc, 0.01))
    fig, axes = plt.subplots(1, len(SPACES), figsize=(5.6 * len(SPACES), 6.4), constrained_layout=True)
    for ax, s in zip(axes, SPACES):
        xy = U[s]
        ax.scatter(*xy[~test].T, c=fc[~test], cmap=cmap, vmin=vmin, vmax=vmax, s=3, alpha=0.55, linewidths=0, rasterized=True)
        sc = ax.scatter(*xy[test].T, c=fc[test], cmap=cmap, vmin=vmin, vmax=vmax, s=6, edgecolors='k', linewidths=0.2, rasterized=True)
        ax.set_title(f'{NAMES[s]}\nkNN r = {readout.loc[s]:.2f}', fontsize=18)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.colorbar(sc, ax=axes, shrink=0.7, pad=0.01, label=f'Edge {target} (HCP)')
    fig.suptitle(f'{target}: {method.upper()} of edge spaces, {REGION_LABELS[regions]}: small = training edges, '
                 f'outlined = held-out test edges', fontsize=18)
    return fig


def fig_readout(T, target):
    fig, ax = plt.subplots(figsize=(11, 5.8), constrained_layout=True)
    x = np.arange(len(SPACES))
    w = 0.38
    for k, regions in enumerate(REGION_SETS):
        r = readout_of(T, regions)
        bars = ax.bar(x + (k - 0.5) * w, r.values, w, color=[COLORS[s] for s in SPACES], alpha=1.0 if k == 0 else 0.55,
                      edgecolor='k' if k == 1 else 'none', linewidth=0.8, label=REGION_LABELS[regions])
        for b, v in zip(bars, r.values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f'{v:.2f}', ha='center', va='bottom', fontsize=13)
    ax.set_xticks(x, [NAMES[s].replace(' (', '\n(').replace('SMT ', 'SMT\n') for s in SPACES], fontsize=14)
    ax.set_ylabel('kNN readout r\n(held-out edges)')
    ax.set_ylim(0, T[T.edges == 'all'].knn_r.max() * 1.18)
    ax.legend(loc='upper left', fontsize=13)
    ax.set_title(f'Do unseen connections sit next to training connections with similar {target}? (k = 20)', fontsize=15)
    return fig


def main(a):
    use_style('slides')
    T = pd.read_csv(CH4 / 'tables' / f'ch4_knn_readout_{a.tag}.csv')
    out = CH4 / 'figures' / 'h2_embeddings'
    target = a.tag.split('_')[0]
    fmts = ('png', 'svg') if a.svg else ('png',)

    def save(fig, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        for f in fmts:
            fig.savefig(path.with_suffix(f'.{f}'), dpi=300)
        plt.close(fig)

    save(fig_readout(T, target), out / f'ch4_h2_knn_readout_{a.tag}.png')
    written = [f'ch4_h2_knn_readout_{a.tag}.png']
    for method in METHODS:
        views = {rs: U for rs in REGION_SETS if (U := load(a.tag, method, rs)) is not None}
        if not views:
            print(f'{method}: no caches yet; skipped')
            continue
        vmax = float(np.quantile(np.abs(np.concatenate([U['fc'] for U in views.values()])), 0.99))
        for rs, U in views.items():
            save(fig_embedding(U, readout_of(T, rs), vmax, method, rs, target), out / method / f'ch4_h2_{method}_{a.tag}_{rs}.png')
            written.append(f'{method}/ch4_h2_{method}_{a.tag}_{rs}.png')
    print('wrote ' + ', '.join(written))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tag', required=True, help='<FC|SC>_<split>')
    p.add_argument('--svg', action='store_true')
    main(p.parse_args())
