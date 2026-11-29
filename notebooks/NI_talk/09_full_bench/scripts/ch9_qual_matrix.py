"""Ch9 qualitative HCP FC matrix views at the Ch4 representative splits (random r42f0, spatial s42f3).

Per split, two figures (styling after 08_viewers intro_fc: network order, Yeo strip, outlined within-network blocks,
thick frames, RdBu_r at +/-0.8):
  fc_<cv>_matrix       A  full target, regions ordered train | test (network order within each); shared train-test edges
                          under a translucent grey veil (not used for training or testing)
                       B  held-out test x test target     C  SMT prediction     D  SMT spin-null prediction (same split)
  fc_<cv>_matrix_zoom  Target | SMT | SMT null on the test regions of the leading networks (in network order) whose
                       held-out edges come closest to ZOOM_FRAC (20%); within-network blocks outlined

SMT predictions: 04_connection_embeddings/cache/models/FC/smt_{true,null}_<key>_preds.npz (null runs reuse the true
run's split, Ch4 D4.7; at r42f0 the spin moves one held-out region, shown grey in D). Test pairs are directed; each cell
is the prediction for its (row, col) pair. Pairs are placed by atlas region (valid_indices), never by local index.
r = Pearson over the displayed off-diagonal cells.

Run (main_env, repo root): python notebooks/NI_talk/09_full_bench/scripts/ch9_qual_matrix.py
Outputs: 09_full_bench/figures/qual/split_views/matrix_views/fc_{random,spatial}_matrix{,_zoom}.png
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import ConnectionPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / '08_viewers' / 'scripts'))
import population_fc as pf  # noqa: E402

SPLITS = {'random': 'r42f0', 'spatial': 's42f3'}
CH4 = HERE.parents[2] / '04_connection_embeddings' / 'cache' / 'models' / 'FC'
OUT = HERE.parents[1] / 'figures' / 'qual' / 'split_views' / 'matrix_views'
GREY = '#CFCFCF'  # missing cells
SHARED_C, SHARED_A = '#BDBDBD', 0.72  # translucent veil over the shared (train-test) edges in panel A
TEST_C = '#F28C28'  # test-region orange, as in the split views
ZOOM_FRAC = 0.20
NORM = Normalize(-pf.FC_LIM, pf.FC_LIM)
CMAP = plt.get_cmap(pf.FC_CMAP).with_extremes(bad=GREY)
FRAME = 1.8
PRED_FRAME = 1.3  # prediction panels (C, D)
SPLIT_LW = 2.6  # panel A frame; train / test divider 3.0 = the test block's orange outline


def load(kind, key):
    z = np.load(CH4 / f'smt_{kind}_{key}_preds.npz')
    v = z['valid_indices']
    return z, (np.flatnonzero(v) if v.dtype == bool else v)


BENCH = HERE.parents[1] / 'cache' / 'FC'
FOLD = {'r42f0': 0, 's42f3': 3}
CH4_NAME = {'smt': 'smt', 'lowrank': 'blr'}
ABBR = {'cge': 'CGE', 'decay': 'Distance Decay', 'cm': 'CM', 'lowrank': 'CM-LR', 'mlp': 'MLP', 'smt': 'SMT'}


def load_run(m, cv, null=False):
    """(npz, valid atlas ids) of an HCP FC run at the representative split: SMT / CM-LR from the Ch4 model cache,
    the rest from the Ch9 FC side runs (same split: Ch4 split_from_true)."""
    key, kind = SPLITS[cv], 'null' if null else 'true'
    if m in CH4_NAME:
        return _npz(CH4 / f'{CH4_NAME[m]}_{kind}_{key}_preds.npz')
    return _npz(BENCH / ('spin' if null else 'none') / f'{m}_{cv}_s42_f{FOLD[key]}.npz')


def _npz(f):
    z = np.load(f)
    v = z['valid_indices']
    return z, (np.flatnonzero(v) if v.dtype == bool else v)


def pred_matrix(z, v, regs):
    """Prediction on atlas regions regs x regs (NaN where the run has no test pair), diagonal 0."""
    pos = {r: i for i, r in enumerate(regs)}
    P = np.full((len(regs), len(regs)), np.nan)
    for (a, b), p in zip(v[z['test_pairs']], z['test_pred']):
        if a in pos and b in pos:
            P[pos[a], pos[b]] = p
    np.fill_diagonal(P, 0)
    return P


def net_sort(regs, net):
    rank = np.array([list(pf.NET_COLORS).index(n) for n in net[regs]])
    return regs[np.lexsort((regs, rank))]


def blocks(labels):
    e = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1], True])
    return [(labels[a], a, b) for a, b in zip(e[:-1], e[1:])]


def frame(ax, lw=FRAME):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(lw); s.set_color('k')


def strip(ax, labels, side='top', fs=11, min_frac=0.06, offset=0, tilt=0):
    """Yeo colour strip along the top (or left) of ax; names for blocks wider than min_frac of the axis."""
    n_ax = ax.get_xlim()[1] + 0.5
    if side == 'top':
        s = ax.inset_axes([0, 1.012, 1, 0.032])
    else:
        s = ax.inset_axes([-0.044, 0, 0.032, 1])
    for n, a, b in blocks(labels):
        a, b = a + offset, b + offset
        if side == 'top':
            s.add_patch(Rectangle((a - 0.5, 0), b - a, 1, color=pf.NET_COLORS[n], lw=0))
            if (b - a) / n_ax >= min_frac:
                s.annotate(pf.NET_SHORT[n], ((a + b - 1) / 2, 1), xytext=(0, 3), textcoords='offset points',
                           ha='left' if tilt else 'center', va='bottom', fontsize=fs, rotation=tilt,
                           rotation_mode='anchor')  # tilt where neighbouring names would collide
        else:
            s.add_patch(Rectangle((0, a - 0.5), 1, b - a, color=pf.NET_COLORS[n], lw=0))
            if (b - a) / n_ax >= min_frac:
                s.text(-0.35, (a + b - 1) / 2, pf.NET_SHORT[n], ha='right', va='center', fontsize=fs)
    if side == 'top':
        s.set_xlim(-0.5, n_ax - 0.5); s.set_ylim(0, 1)
    else:
        s.set_ylim(n_ax - 0.5, -0.5); s.set_xlim(0, 1)
    s.axis('off')
    return s


def diag_blocks(ax, labels, offset=0, lw=1.2, grid=False):
    n = len(labels)
    for _, a, b in blocks(labels):
        a, b = a + offset, b + offset
        ax.add_patch(Rectangle((a - 0.5, a - 0.5), b - a, b - a, fill=False, lw=lw, ec='k', zorder=3))
        if grid and b < n + offset:  # faint network grid lines across the whole matrix
            ax.axhline(b - 0.5, color='k', lw=0.5, alpha=0.35, zorder=2)
            ax.axvline(b - 0.5, color='k', lw=0.5, alpha=0.35, zorder=2)


def show(ax, M):
    return ax.imshow(np.ma.masked_invalid(M), cmap=CMAP, norm=NORM, interpolation='nearest')


def r_of(T, P):
    off = ~np.eye(len(T), dtype=bool)
    ok = off & np.isfinite(T) & np.isfinite(P)
    return np.corrcoef(T[ok], P[ok])[0, 1]


def colorbar(fig, ax, im, fs=15):
    p = ax.get_position()
    cax = fig.add_axes([p.x1 + 0.012, p.y0 + 0.15 * p.height, 0.009, 0.7 * p.height])
    cb = fig.colorbar(im, cax=cax, ticks=[-pf.FC_LIM, -0.4, 0, 0.4, pf.FC_LIM])
    cb.ax.tick_params(length=3, width=0.8, labelsize=fs)
    cb.outline.set_linewidth(0.8)
    cb.set_label('Functional connectivity (r)', fontsize=fs + 1, labelpad=8)


def split_data(key):
    zt, v = load('true', key)
    zn, vn = load('null', key)
    _, net, _ = pf.networks()
    test = np.unique(v[zt['test_pairs']])  # atlas ids
    train = np.setdiff1d(v, test)
    Yfull = np.full((456, 456), np.nan)
    Yfull[np.ix_(v, v)] = zt['Y']
    return dict(zt=zt, v=v, zn=zn, vn=vn, net=net, Y=Yfull, train=net_sort(train, net), test=net_sort(test, net))


def panel_split(ax, d, title=True, fs=18, stack=False, counts=True):
    """Panel A: full target ordered train | test, shared train-test edges veiled, test block outlined orange. stack: two-line
    train / test labels (large text); counts=False: 'Train' / 'Test' only."""
    net, Y, tr, te = d['net'], d['Y'], d['train'], d['test']
    ntr, nte = len(tr), len(te)
    perm = np.r_[tr, te]
    A = Y[np.ix_(perm, perm)].copy()
    show(ax, A)
    frame(ax, SPLIT_LW)
    for k in (ax.axhline, ax.axvline):
        k(ntr - 0.5, color='k', lw=3.0, zorder=4)  # above the shared-edge veil; = orange test outline
    for xy, wh in (((ntr - 0.5, -0.5), (nte, ntr)), ((-0.5, ntr - 0.5), (ntr, nte))):  # shared train-test edges:
        ax.add_patch(Rectangle(xy, *wh, fc=SHARED_C, alpha=SHARED_A, lw=0, zorder=2))  # veiled, pattern visible
    ax.add_patch(Rectangle((ntr - 0.5, ntr - 0.5), nte, nte, fill=False, lw=3.0, ec=TEST_C, zorder=4))
    s = strip(ax, net[tr], fs=10, min_frac=2)  # colours only: names collide at 455 regions (B-D carry them)
    for n_, a, b in blocks(net[te]):
        s.add_patch(Rectangle((a + ntr - 0.5, 0), b - a, 1, color=pf.NET_COLORS[n_], lw=0))
    sep = '\n' if stack else ' '
    for lab, a, b, c in (('Train regions' if counts else 'Train', 0, ntr, '0.2'), ('Test', ntr, ntr + nte, TEST_C)):
        ax.annotate('', xy=(b - 0.5 - 2, -0.03), xytext=(a - 0.5 + 2, -0.03), xycoords=('data', 'axes fraction'),
                    arrowprops=dict(arrowstyle='-', lw=2.4, color=c))
        ax.text((a + b) / 2, -0.055, (f'{lab}{sep}({b - a})' if counts else lab), transform=ax.get_xaxis_transform(), ha='center', va='top',
                fontsize=fs, fontweight='bold', color=c, linespacing=1.1)
    ax.text(ntr + nte / 2, ntr / 2, 'shared\nedges\nnot\nused', ha='center', va='center', fontsize=min(fs - 2, 25),  # must fit the narrow shared column
            color='0.15', style='italic', zorder=5)
    if title:
        ax.set_title('Train / test split', fontsize=22, fontweight='bold', pad=16)
    return ntr, nte


def fig_matrix(cv, d):
    net, Y, tr, te = d['net'], d['Y'], d['train'], d['test']
    ntr, nte = len(tr), len(te)
    T = Y[np.ix_(te, te)]
    P = pred_matrix(d['zt'], d['v'], te)
    N = pred_matrix(d['zn'], d['vn'], te)

    with plt.rc_context(pf.RC):
        fig = plt.figure(figsize=(19.5, 6.2), facecolor='white')
        w, y0, h = 0.185, 0.12, 0.185 * 19.5 / 6.2
        xs = [0.02, 0.285, 0.505, 0.725]
        axs = [fig.add_axes([x, y0, w, h]) for x in xs]

        # A: train | test
        panel_split(axs[0], d)

        # B-D: test x test
        titles = [('Held-out target', None), ('SMT', r_of(T, P)), ('SMT, spin null', r_of(T, N))]
        for ax, M, (t, r) in zip(axs[1:], (T, P, N), titles):
            im = show(ax, M)
            frame(ax, FRAME if ax is axs[1] else PRED_FRAME)
            for sp in ax.spines.values():
                sp.set_color(TEST_C if ax is axs[1] else 'k')
            strip(ax, net[te], fs=14, min_frac=0.02, tilt=55)
            ax.text(0.5, -0.055, t if r is None else f'{t}   r = {r:.2f}', transform=ax.transAxes, ha='center', va='top',
                    fontsize=22, fontweight='bold')  # label under the panel, level with A's train / test labels
        for sp in axs[1].spines.values():
            sp.set_linewidth(3.0)
        # zoom connectors A test block -> B
        for ya, yb in ((ntr - 0.5, -0.5), (ntr + nte - 0.5, nte - 0.5)):
            fig.add_artist(ConnectionPatch((ntr + nte - 0.5, ya), (-0.5, yb), 'data', 'data', axesA=axs[0], axesB=axs[1],
                                           color=TEST_C, lw=1.4, ls='--'))
        for ax, L in zip(axs, 'ABCD'):
            ax.text(-0.04, 1.2, L, transform=ax.transAxes, fontsize=30, fontweight='bold', va='bottom', ha='right')
        colorbar(fig, axs[-1], im)
        top = axs[0].get_position().y1
        fig.text(0.5, top + 1.35 / fig.get_figheight(), f'HCP FC, {cv} split ({SPLITS[cv]}): {nte} held-out regions, '
                 f'{nte * (nte - 1):,} held-out edges', ha='center', va='bottom', fontsize=24)
    return fig


def zoom_regions(d):
    """Leading networks (network order) whose test regions hold the held-out-edge share closest to ZOOM_FRAC, and those
    regions (atlas ids). They form the top-left corner of the network-sorted test block, so a zoom is a contiguous crop."""
    net = d['net']
    order = list(dict.fromkeys(net[d['test']]))  # networks present, in network order
    n_all = len(d['test']) * (len(d['test']) - 1)
    fr = [np.isin(net[d['test']], order[:k + 1]).sum() for k in range(len(order))]
    k = int(np.argmin([abs(n * (n - 1) / n_all - ZOOM_FRAC) for n in fr]))
    nets = order[:k + 1]
    return nets, d['test'][np.isin(net[d['test']], nets)]


def fig_zoom(cv, d):
    net, Y = d['net'], d['Y']
    nets, te = zoom_regions(d)
    T = Y[np.ix_(te, te)]
    P = pred_matrix(d['zt'], d['v'], te)
    N = pred_matrix(d['zn'], d['vn'], te)
    frac = len(te) * (len(te) - 1) / (len(d['test']) * (len(d['test']) - 1))
    with plt.rc_context(pf.RC):
        fig = plt.figure(figsize=(17, 6.6), facecolor='white')
        w, y0, h = 0.25, 0.06, 0.25 * 17 / 6.6
        xs = [0.06, 0.37, 0.68]
        axs = [fig.add_axes([x, y0, w, h]) for x in xs]
        for i, (ax, M, t) in enumerate(zip(axs, (T, P, N), ('Held-out target', 'SMT', 'SMT, spin null'))):
            im = show(ax, M)
            frame(ax, FRAME if i == 0 else PRED_FRAME)
            diag_blocks(ax, net[te], lw=1.6, grid=True)
            strip(ax, net[te], fs=18, min_frac=0.02)
            if i == 0:
                strip(ax, net[te], side='left', fs=18, min_frac=0.04)
            r = None if i == 0 else r_of(T, M)
            ax.text(0.5, -0.04, t if r is None else f'{t}   r = {r:.2f}', transform=ax.transAxes, ha='center', va='top',
                    fontsize=23, fontweight='bold')
        colorbar(fig, axs[-1], im, fs=16)
        fig.suptitle(f'HCP FC, {cv} split ({SPLITS[cv]}): held-out {", ".join(pf.NET_SHORT[n] for n in nets)} '
                     f'regions ({len(te)}; {frac:.0%} of held-out edges)', fontsize=24,
                     y=axs[0].get_position().y1 + 0.8 / fig.get_figheight(), va='bottom')
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for cv, key in SPLITS.items():
        d = split_data(key)
        for name, fn in ((f'fc_{cv}_matrix', fig_matrix), (f'fc_{cv}_matrix_zoom', fig_zoom)):
            fig = fn(cv, d)
            p = OUT / f'{name}.png'
            fig.savefig(p, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.1)
            plt.close(fig)
            print('wrote', p)


if __name__ == '__main__':
    main()
