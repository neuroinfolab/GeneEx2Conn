"""Train/test split on fixed sagittal / coronal / axial glass-brain views, cycling through the folds.

Rebuilds the exact NeurIPS split: S456 regions with AHBA expression (load_transcriptome, run defaults of the spatial
configs), SpatialCVSplit / RandomCVSplit with num_splits=4 and seed 42, as sim/sim.py does. Train regions grey, test
regions orange; the views never move, only the fold changes.

Outputs (figures/):
  ch8_<cv>_split_ortho.gif       one frame per fold (slides)
  ch8_<cv>_split_ortho_grid.png  all folds stacked, 300 dpi (print / README / backup)
  ch8_<cv>_split_ortho_fold<k>.png  single frames

Usage (repo root):  python notebooks/NI_talk/08_viewers/scripts/cv_split_views.py [--cv spatial|random] [--copy-to DIR]
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from _shared import paths  # noqa: E402

paths.enter_repo()
from data.data_load import load_transcriptome, load_coords, load_connectome  # noqa: E402
from data.cv_split import SpatialCVSplit, RandomCVSplit  # noqa: E402

CHAPTER = 8
TRAIN_C, TEST_C = '#A6A6A6', '#F28C28'
LABEL_FS, VIEW_FS, LEGEND_FS = 30, 24, 24  # GIF/grid: sized for a ~5-inch-wide placement on a 10-inch slide
EDGE_C = '#9A9A9A'
N_SPLITS, SEED = 4, 42


def build_splits(cv):
    X = load_transcriptome(parcellation='S456', gene_list='0.2', omit_subcortical=False, hemisphere='both',
                           impute_strategy='mirror_interpolate', sort_genes='refgenome', null_model='none',
                           random_seed=SEED)
    valid = ~np.isnan(X).all(axis=1)
    coords = load_coords(parcellation='S456', omit_subcortical=False, hemisphere='both')[valid]
    X = X[valid]
    Y = np.zeros((len(X), 1))  # the split classes only index Y when building folds
    if cv == 'spatial':
        obj = SpatialCVSplit(X, Y, coords, num_splits=N_SPLITS, random_seed=SEED)
    else:
        obj = RandomCVSplit(X, Y, num_splits=N_SPLITS, shuffled=True, use_random_state=True, random_seed=SEED)
    return coords, valid, [(np.asarray(tr), np.asarray(te)) for tr, te in obj.split()]


def train_edges(valid, train, frac):
    """Strongest `frac` of train-train UKBB FC edges (the target the spatial configs train on) as a 0/1 matrix."""
    Y = load_connectome(parcellation='S456', dataset='UKBB', measure='FC', omit_subcortical=False)[valid][:, valid]
    i, j = np.triu_indices(len(train), 1)
    vals = Y[train[i], train[j]]
    keep = vals >= np.quantile(vals, 1 - frac)
    A = np.zeros_like(Y)
    A[train[i[keep]], train[j[keep]]] = 1
    return A + A.T


VIEWS = [('x', 'Sagittal', 0.40), ('y', 'Coronal', 0.30), ('z', 'Axial', 0.30)]  # (nilearn mode, name, width share)


def draw_fold(fig, rect, coords, train, test, label=None, edges=None, view_fs=VIEW_FS, label_fs=LABEL_FS):
    """Sagittal, coronal and axial glass-brain views side by side in `rect` of `fig`, fold label above."""
    from nilearn import plotting
    x0, y0, w, h = rect
    top = 0.20 * h if label else 0.02 * h  # headroom for the fold label
    name_h = 0.12 * h  # footroom for the view names
    x = x0
    for mode, name, share in VIEWS:
        ax = fig.add_axes([x, y0 + name_h, w * share, h - top - name_h])
        ax.axis('off')
        disp = plotting.plot_glass_brain(None, display_mode=mode, figure=fig, axes=ax, annotate=False,
                                         black_bg=False, alpha=0.35)
        if edges is not None:  # very faint train-train edges under the nodes
            from matplotlib.colors import ListedColormap
            disp.add_graph(edges, coords, node_size=0, edge_cmap=ListedColormap([EDGE_C]), edge_vmin=0, edge_vmax=1,
                           edge_kwargs={'linewidth': 0.6, 'alpha': 0.12})
        disp.add_markers(coords[train], marker_color=TRAIN_C, marker_size=40, alpha=0.6, linewidths=0)
        disp.add_markers(coords[test], marker_color=TEST_C, marker_size=62, alpha=0.95,
                         edgecolors='#8A4B0F', linewidths=0.4)
        fig.text(x + w * share / 2, y0 + name_h * 0.4, name, ha='center', va='center', fontsize=view_fs, color='#555555')
        x += w * share
    if label:
        fig.text(x0 + w / 2, y0 + h - top / 2, label, ha='center', va='center', fontsize=label_fs,
                 fontweight='bold', color='#222222')


def legend(fig, y, fontsize=LEGEND_FS, ms=16):
    handles = [Line2D([], [], ls='', marker='o', ms=ms, mfc=TRAIN_C, mec='none', label='Train regions'),
               Line2D([], [], ls='', marker='o', ms=ms + 2, mfc=TEST_C, mec='#8A4B0F', mew=0.8, label='Test regions')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, y), ncol=2, frameon=False, fontsize=fontsize,
               handletextpad=0.3, columnspacing=1.6)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cv', choices=['spatial', 'random'], default='spatial')
    ap.add_argument('--fps', type=float, default=0.7, help='GIF frames per second (0.7 = about 1.4 s per fold)')
    ap.add_argument('--copy-to', help='also copy the outputs here (e.g. the slides/ folder)')
    ap.add_argument('--single', type=int, metavar='K', help='only a static PNG of fold K (no GIF/grid), smaller text')
    ap.add_argument('--train-edges', type=float, default=0.03, metavar='FRAC',
                    help='with --single: draw the strongest FRAC of train-train FC edges, very faint (0 = none)')
    args = ap.parse_args()

    coords, valid, splits = build_splits(args.cv)
    print(f'{args.cv}: {len(coords)} regions, test sizes {[len(te) for _, te in splits]}')
    out = paths.chapter_dir(CHAPTER) / 'figures'
    out.mkdir(exist_ok=True)
    stem = f'ch8_{args.cv}_split_ortho'

    if args.single:  # static single fold for the slide: no label (the slide header names it), faint train edges
        tr, te = splits[args.single - 1]
        edges = train_edges(valid, tr, args.train_edges) if args.train_edges > 0 else None
        fig = plt.figure(figsize=(12, 4.6), facecolor='white')
        draw_fold(fig, [0.0, 0.1, 1.0, 0.9], coords, tr, te, edges=edges, view_fs=16)
        legend(fig, 0.0, fontsize=16, ms=11)
        p = out / f'{stem}_fold{args.single}_static.png'
        fig.savefig(p, dpi=300, facecolor='white')
        plt.close(fig)
        print('wrote', p)
        if args.copy_to:
            Path(args.copy_to).mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, Path(args.copy_to) / p.name)
        return

    # one frame per fold: 3 views in a row, fold label, legend underneath
    frames = []
    for k, (tr, te) in enumerate(splits, 1):
        fig = plt.figure(figsize=(12, 5.8), facecolor='white')
        draw_fold(fig, [0.0, 0.11, 1.0, 0.89], coords, tr, te, f'Test fold {k} / {len(splits)}')
        legend(fig, 0.0)
        p = out / f'{stem}_fold{k}.png'
        fig.savefig(p, dpi=150, facecolor='white')
        plt.close(fig)
        frames.append(p)

    import imageio.v2 as imageio
    imgs = [imageio.imread(p) for p in frames]
    gif = out / f'{stem}.gif'
    imageio.mimsave(gif, imgs, duration=1000 / args.fps, loop=0)

    # all folds stacked (static backup)
    fig = plt.figure(figsize=(12, 5.0 * len(splits) + 0.9), facecolor='white')
    h = (1 - 0.9 / fig.get_figheight()) / len(splits)
    for k, (tr, te) in enumerate(splits, 1):
        draw_fold(fig, [0.0, 1 - k * h, 1.0, h], coords, tr, te, f'Test fold {k}')
    legend(fig, 0.0)
    grid = out / f'{stem}_grid.png'
    fig.savefig(grid, dpi=300, facecolor='white')
    plt.close(fig)
    print('wrote', gif, grid, sep='\n  ')

    if args.copy_to:
        dst = Path(args.copy_to)
        dst.mkdir(parents=True, exist_ok=True)
        for p in (gif, grid):
            shutil.copy2(p, dst / p.name)
        print('copied to', dst)


if __name__ == '__main__':
    main()
