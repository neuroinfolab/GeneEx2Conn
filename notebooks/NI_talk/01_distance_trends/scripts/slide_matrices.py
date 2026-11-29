"""Held-out FC matrices for the autocorrelation slides: model prediction vs ground truth on the test set of one split.

HCP FC, spatial split seed 42 fold 3 (the representative fold), saved test predictions only (no refitting):
  distance decay: 09_full_bench/cache/FC/none/decay_spatial_s42_f3.npz (exponential distance-decay model)
  SMT (true brain): 04_connection_embeddings/cache/models/FC/smt_true_s42f3_preds.npz
Styling is Ch9's qualitative views (09_full_bench/scripts/ch9_qual_matrix.py, ch9_subset_qual.py), reused directly:
test x test block in network order, RdBu_r +/-0.8 with grey missing cells, 'r = ' above and the model name below, arrow
between, vertical colourbar. Differences: black frame on every panel (Ch9 frames the target in orange), thicker frames
for slide size, no network strip or block outlines. r is Pearson over the displayed
off-diagonal cells (as ch9_subset_qual).

  figures/slide/matrices/decay_vs_target_vertical.png   distance decay (top) -> target (bottom)
  figures/slide/matrices/smt_vs_target_horizontal.png   SMT (left) -> target (right)
  figures/slide/matrices/assets/{decay,smt,target}_s42f3.png   single panels + fc_cbar.png
Run from the repo root in main_env (seconds):
  python notebooks/NI_talk/01_distance_trends/scripts/slide_matrices.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parents[2] / '09_full_bench' / 'scripts'))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import ch9_qual_matrix as qm  # noqa: E402
from _shared import paths  # noqa: E402

pf = qm.pf
CH = paths.chapter_dir(1)
OUT = CH / 'figures' / 'slide' / 'matrices'
FILES = {'decay': paths.chapter_dir(9) / 'cache/FC/none/decay_spatial_s42_f3.npz',
         'smt': paths.chapter_dir(4) / 'cache/models/FC/smt_true_s42f3_preds.npz'}
LABEL = {'decay': 'Distance Decay', 'smt': 'SMT', 'target': 'Held-out target'}  # Ch9 model names (qm.ABBR)
S = 4.4  # panel side (in), as ch9_qualitative
FRAME = 3.0  # pt, black on every panel (Ch9: 2.1 on predictions, orange 3.2 on the target)
FS = dict(r=34, label=36, tick=30, cbar=32)


def region_pairs(z):  # as ch9_qualitative.region_pairs: test pairs as atlas region ids
    v = z['valid_indices']
    v = np.flatnonzero(v) if v.dtype == bool else v
    return v[z['test_pairs']]


def block(z, regs):
    """Held-out region x region (true, predicted), symmetric, NaN on the diagonal (as ch9_qualitative.block)."""
    pos = {r: i for i, r in enumerate(regs)}
    T, P = (np.full((len(regs), len(regs)), np.nan) for _ in range(2))
    for (a, b), t, p in zip(region_pairs(z), z['test_true'], z['test_pred']):
        if a in pos and b in pos:
            T[pos[a], pos[b]] = T[pos[b], pos[a]] = t
            P[pos[a], pos[b]] = P[pos[b], pos[a]] = p
    np.fill_diagonal(T, np.nan), np.fill_diagonal(P, np.nan)
    return T, P


def panel(ax, M, kind, r=None):
    ax.imshow(np.ma.masked_invalid(M), cmap=qm.CMAP, norm=qm.NORM, interpolation='nearest')
    qm.frame(ax, FRAME)  # black, same on every panel
    if r is not None:
        ax.text(0.5, 1.03, f'r = {r:.2f}', transform=ax.transAxes, ha='center', va='bottom', fontsize=FS['r'])
    ax.text(0.5, -0.05, LABEL[kind], transform=ax.transAxes, ha='center', va='top', fontsize=FS['label'],
            fontweight='bold', color='k')


def colorbar(fig, rect):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(plt.cm.ScalarMappable(qm.NORM, qm.CMAP), cax=cax, ticks=[-pf.FC_LIM, -0.4, 0, 0.4, pf.FC_LIM])
    cb.ax.tick_params(length=5, width=1.4, labelsize=FS['tick'])
    cb.outline.set_linewidth(1.2)
    cb.set_label('FC (r)', fontsize=FS['cbar'], labelpad=12)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('wrote', path)


def main():
    Z = {k: np.load(f, allow_pickle=True) for k, f in FILES.items()}
    _, net, _ = pf.networks()
    regs = qm.net_sort(np.unique(region_pairs(Z['decay'])), net)
    assert set(np.unique(region_pairs(Z['smt']))) == set(regs), 'SMT and decay test regions differ'
    M, R = {}, {}
    for k, z in Z.items():
        T, P = block(z, regs)
        ok = np.isfinite(T) & np.isfinite(P)
        M[k], M['target'], R[k] = P, T, np.corrcoef(T[ok], P[ok])[0, 1]
        print(f'{k}: r = {R[k]:.3f} ({ok.sum() // 2:,} test pairs, {len(regs)} held-out regions)')
    with plt.rc_context(pf.RC):
        # distance decay -> target, vertical
        g, W, H = 2.7, S + 2.6, 2 * S + 2.7 + 1.8
        fig = plt.figure(figsize=(W, H), facecolor='white')
        a1 = fig.add_axes([0.6 / W, (1.0 + S + g) / H, S / W, S / H])
        a2 = fig.add_axes([0.6 / W, 1.0 / H, S / W, S / H])
        panel(a1, M['decay'], 'decay', R['decay'])
        panel(a2, M['target'], 'target')
        lab = 0.8  # height of the model label under the top panel (in)
        fig.text((0.6 + S / 2) / W, (1.0 + S + (g - lab) / 2) / H, '↕', ha='center', va='center', fontsize=56)
        colorbar(fig, [(0.6 + S + 0.35) / W, (1.0 + 0.08 * S) / H, 0.3 / W, 0.84 * S / H])
        save(fig, OUT / 'decay_vs_target_vertical.png')
        # SMT -> target, horizontal
        g, W, H = 1.6, 2 * S + 1.6 + 2.8, S + 2.2
        fig = plt.figure(figsize=(W, H), facecolor='white')
        a1 = fig.add_axes([0.4 / W, 1.0 / H, S / W, S / H])
        a2 = fig.add_axes([(0.4 + S + g) / W, 1.0 / H, S / W, S / H])
        panel(a1, M['smt'], 'smt', R['smt'])
        panel(a2, M['target'], 'target')
        fig.text((0.4 + S + g / 2) / W, (1.0 + S / 2) / H, '↔', ha='center', va='center', fontsize=56)
        colorbar(fig, [(0.4 + 2 * S + g + 0.35) / W, (1.0 + 0.08 * S) / H, 0.3 / W, 0.84 * S / H])
        save(fig, OUT / 'smt_vs_target_horizontal.png')
        # single panels + colourbar
        for k in ('decay', 'smt', 'target'):
            fig = plt.figure(figsize=(S + 0.8, S + 1.8), facecolor='white')
            ax = fig.add_axes([0.4 / (S + 0.8), 1.0 / (S + 1.8), S / (S + 0.8), S / (S + 1.8)])
            panel(ax, M[k], k, R.get(k))
            save(fig, OUT / 'assets' / f'{k}_s42f3.png')
        fig = plt.figure(figsize=(1.6, S), facecolor='white')
        colorbar(fig, [0.15, 0.08, 0.2, 0.84])
        save(fig, OUT / 'assets' / 'fc_cbar.png')


if __name__ == '__main__':
    main()
