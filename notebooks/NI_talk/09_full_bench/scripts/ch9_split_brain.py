"""Ch9 on-brain train / test split for the qualitative FC splits (random r42f0, spatial s42f3). Prototype.

One row per split: sagittal (left lateral) | axial (dorsal). S456 nodes at their MNI centroids, train grey / test
orange (test nodes larger); slightly curved edges (quadratic Bezier, bowed away from the brain centre)
between test regions only: the strongest positive (--frac-pos) and strongest negative (--frac-neg) test-test edges of the
HCP target, so anticorrelations show too (thinner and fainter). Translucent fsLR midthickness cortex (both hemispheres, yabplot) + 4S cerebellar meshes.

Edge colour, two variants per split:
  fc     edge colour = target FC (RdBu_r, +/-0.8)
  split  edge colour = test orange

Cerebellum: the S456 atlas centroids of the 10 cerebellar regions all sit in the left hemisphere, but the 4S meshes are
bilateral. Each region is drawn as two mirror-image nodes at (+/-x, y, z), x / y / z from the region mesh's two halves
(mean of the |x| centroids); an edge attaches to the copy on its partner's side (midline partner -> left).

Split and FC: 04_connection_embeddings/cache/models/FC/smt_true_<key>_preds.npz (valid_indices, Y, test_pairs).

  bash notebooks/NI_talk/09_full_bench/scripts/ch9_split_brain.sh [--frac-pos 0.02] [--frac-neg 0.005] [--edges fc split]
Outputs: 09_full_bench/figures/qual/split_views/brain/fc_<cv>_split_brain_<edges>.png (+ per-view tiles in tiles/,
incl. tiles/fc_<cv>_zoom_fc_left_lateral.png: edges among the zoom-subset regions only, for ch9_split_joint.py)
"""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault('PYVISTA_OFF_SCREEN', 'true')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ch9_qual_matrix as qm  # noqa: E402  (zoom subset, shared with the matrix views)

HERE = Path(__file__).resolve()
REPO = HERE.parents[4]
CH4 = HERE.parents[2] / '04_connection_embeddings' / 'cache' / 'models' / 'FC'
OUT = HERE.parents[1] / 'figures' / 'qual' / 'split_views' / 'brain'
ATLAS = REPO / 'data' / 'atlases' / 'atlas-4S456Parcels_dseg_reformatted.csv'
CB_MESH = Path('/scratch/asr655/neuroinformatics/Seq2GeneEx/gtex_gp/data/brain_viz/brain_atlas_4s/subcortical')
SPLITS = {'random': 'r42f0', 'spatial': 's42f3'}
TRAIN_C, TEST_C = '#9A9A9A', '#F28E2B'
FC_LIM = 0.8
CENTRE = np.array([0., -25., 5.])
VIEWS = [('left_lateral', 'Sagittal'), ('dorsal', 'Axial')]
NODE_R, TEST_R, BOW = 1.6, 2.6, 0.16  # train / test node radius (mm)
TIMES = []


def timed(step, fn, *a, **k):
    t = time.perf_counter()
    out = fn(*a, **k)
    TIMES.append((step, time.perf_counter() - t))
    print(f'  {step}: {TIMES[-1][1]:.2f} s', flush=True)
    return out


# ------------------------------------------------------------------------------------------------- data
def cerebellar_nodes(pv, names):
    """{atlas id: (left xyz, right xyz)}: mirror-symmetric node pair per cerebellar region from its 4S mesh."""
    out = {}
    for i, n in enumerate(names):
        if not n.startswith('Cerebellar_Region'):
            continue
        p = pv.read(str(CB_MESH / f'{n}.vtk')).points
        L, R = p[p[:, 0] < 0], p[p[:, 0] > 0]
        halves = [h.mean(0) for h in (L, R) if len(h) > 50]  # a region with one side only keeps that side's position
        c = np.mean([np.r_[abs(h[0]), h[1:]] for h in halves], 0)
        out[i] = (np.r_[-c[0], c[1:]], c.copy())
    return out


def split_data(pv, key):
    z = np.load(CH4 / f'smt_true_{key}_preds.npz')
    v = z['valid_indices']
    v = np.flatnonzero(v) if v.dtype == bool else v
    A = pd.read_csv(ATLAS)
    xyz = A[['mni_x', 'mni_y', 'mni_z']].to_numpy(float)[v]
    test = np.isin(np.arange(len(v)), np.unique(z['test_pairs']))
    cb = cerebellar_nodes(pv, A.label.to_numpy())
    cb_local = {j: cb[a] for j, a in enumerate(v) if a in cb}
    return dict(xyz=xyz, test=test, F=z['Y'].astype(float), cb=cb_local, v=v)


def top_edges(F, mask, frac):
    """Edges within mask: the top frac[0] by FC (most positive) and the bottom frac[1] (most negative)."""
    iu = np.triu_indices(len(F), 1)
    keep = mask[iu[0]] & mask[iu[1]]
    i, j = iu[0][keep], iu[1][keep]
    w = F[i, j]
    sel = (w >= np.quantile(w, 1 - frac[0])) | (w <= np.quantile(w, frac[1]))
    return i[sel], j[sel], w[sel]


def endpoint(d, a, b):
    """Position of node a for an edge to b (cerebellar a -> the mirror copy on b's side)."""
    if a not in d['cb']:
        return d['xyz'][a]
    xb = d['xyz'][b][0] if b not in d['cb'] else -1
    return d['cb'][a][1] if xb > 0 else d['cb'][a][0]


def bezier(p0, p1, n=24):
    m = (p0 + p1) / 2
    u = m - CENTRE
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 8 else np.array([0., 0., 1.])
    c = m + BOW * np.linalg.norm(p1 - p0) * u
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t ** 2 * p1


def curves(pv, d, i, j, w):
    pts, lines, sc = [], [], []
    k = 0
    for a, b, x in zip(i, j, w):
        c = bezier(endpoint(d, a, b), endpoint(d, b, a))
        pts.append(c)
        lines.append(np.r_[len(c), np.arange(k, k + len(c))])
        sc.append(np.full(len(c), x))
        k += len(c)
    m = pv.PolyData(np.vstack(pts), lines=np.concatenate(lines))
    m['fc'] = np.concatenate(sc)
    return m


def node_points(d, mask):
    P = [d['xyz'][k] for k in np.flatnonzero(mask) if k not in d['cb']]
    P += [p for k in np.flatnonzero(mask) if k in d['cb'] for p in d['cb'][k]]
    return np.array(P)


# ------------------------------------------------------------------------------------------------- render
def hull(pv):
    from yabplot.data import get_surface_paths
    from yabplot.utils import load_gii
    ctx = []
    for path in get_surface_paths('midthickness', 'bmesh'):
        v, f = load_gii(path)
        f = np.asarray(f)
        ctx.append(pv.PolyData(np.asarray(v, np.float32), np.hstack([np.full((len(f), 1), 3, np.int64), f]).ravel()))
    cb = pv.merge([pv.read(str(p)) for p in sorted(CB_MESH.glob('Cerebellar_Region*.vtk'))]).smooth_taubin(n_iter=30)
    return ctx, cb


def camera(p, view, scale=92):
    c = (0, -22, 0)
    pos, up = {'left_lateral': ((-600, -22, 0), (0, 0, 1)), 'posterior': ((0, -600, 0), (0, 0, 1)),
               'dorsal': ((0, -22, 600), (0, 1, 0))}[view]
    p.camera_position = [pos, c, up]
    p.camera.parallel_projection = True
    p.camera.parallel_scale = scale


def render(pv, surf, d, view, edges, frac_test, sub=None):
    """sub: optional mask of test regions (zoom): edges among sub only; sub nodes large, other test nodes small orange."""
    sub = d['test'] if sub is None else sub
    ctx, cb = surf
    p = pv.Plotter(off_screen=True, window_size=[1500, 1300])
    p.set_background('white')
    for m in ctx:
        p.add_mesh(m, color=(0.72, 0.72, 0.75), opacity=0.16, smooth_shading=True, specular=0.2, ambient=0.3, diffuse=0.8)
    p.add_mesh(cb, color=(0.72, 0.72, 0.75), opacity=0.16, smooth_shading=True, ambient=0.3, diffuse=0.8)
    i, j, w = top_edges(d['F'], sub, frac_test)  # test-test (or within-subset) edges only
    for sel, rad, op in ((w < 0, 0.3, 0.35), (w > 0, 0.5, 0.95)):  # negatives thinner and fainter, drawn first
        if not sel.any():
            continue
        tube = curves(pv, d, i[sel], j[sel], w[sel]).tube(radius=rad, n_sides=10)
        if edges == 'fc':
            p.add_mesh(tube, scalars='fc', cmap='RdBu_r', clim=(-FC_LIM, FC_LIM), opacity=op, smooth_shading=True,
                       show_scalar_bar=False, ambient=0.35)
        else:
            p.add_mesh(tube, color=TEST_C, opacity=op * 0.9, smooth_shading=True)
    for mask, col, r in ((~d['test'], TRAIN_C, NODE_R), (d['test'] & ~sub, TEST_C, NODE_R + 0.3), (sub, TEST_C, TEST_R)):
        if not mask.any():
            continue
        g = pv.PolyData(node_points(d, mask)).glyph(geom=pv.Sphere(radius=r, theta_resolution=18, phi_resolution=18),
                                                    scale=False, orient=False)
        p.add_mesh(g, color=col, smooth_shading=True, specular=0.3, ambient=0.35)
    camera(p, view)
    img = p.screenshot(return_img=True, transparent_background=True)
    p.close()
    return img


def crop(img, pad=12):
    ys, xs = np.where(img[..., 3] > 0)
    return img[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]


def compose(tiles, cv, key, edges, d, frac_test, out):
    h = max(t.shape[0] for t in tiles)
    w = [t.shape[1] / h for t in tiles]
    W, right, gap = 15.0, 0.84, 0.35  # brains span [0, right] with a gap (in tile-height units); colourbar on the right
    tot = sum(w) + gap * (len(w) - 1)
    H = W * right / tot + 2.0
    with plt.rc_context({'font.family': 'Nimbus Sans', 'font.size': 26}):
        fig = plt.figure(figsize=(W, H), facecolor='white')
        x = 0
        top = 1 - 1.0 / H
        bot = 1.0 / H
        for t, wi in zip(tiles, w):
            ax = fig.add_axes([x / tot * right, bot, wi / tot * right, top - bot])
            ax.imshow(t)
            ax.axis('off')
            x += wi + gap
        ntr, nte = int((~d['test']).sum()), int(d['test'].sum())
        fig.text(right / 2, 1 - 0.1 / H, f'HCP FC, {cv} split ({key})', ha='center', va='top', fontsize=36,
                 fontweight='bold')
        hs = [Line2D([], [], ls='', marker='o', ms=16, mfc=TRAIN_C, mec='none', label=f'Train regions ({ntr})'),
              Line2D([], [], ls='', marker='o', ms=24, mfc=TEST_C, mec='none', label=f'Test regions ({nte})')]
        if edges == 'split':
            hs += [Line2D([], [], color=TEST_C, lw=5, label=f'Test–test edges (top {frac_test[0] * 100:g}% +, top {frac_test[1] * 100:g}% −)')]
        fig.legend(handles=hs, loc='lower center', bbox_to_anchor=(right / 2, 0.0), ncol=len(hs), frameon=False,
                   fontsize=26, handletextpad=0.3, columnspacing=1.4)
        if edges == 'fc':
            cax = fig.add_axes([right + 0.03, bot + 0.12 * (top - bot), 0.022, 0.76 * (top - bot)])
            sm = plt.cm.ScalarMappable(cmap='RdBu_r', norm=plt.Normalize(-FC_LIM, FC_LIM))
            cb = fig.colorbar(sm, cax=cax, ticks=[-FC_LIM, -0.4, 0, 0.4, FC_LIM])
            cb.ax.tick_params(labelsize=24, length=5, width=1)
            cb.outline.set_linewidth(1)
            cb.set_label(f'Test–test edge FC (r)', fontsize=28, labelpad=12)
        fig.savefig(out, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.15)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frac-pos', type=float, default=0.02, help='strongest positive test-test edges shown')
    ap.add_argument('--frac-neg', type=float, default=0.005, help='strongest negative test-test edges shown')
    ap.add_argument('--edges', nargs='+', default=['fc', 'split'], choices=['fc', 'split'])
    ap.add_argument('--zoom-frac', type=float, nargs=2, default=(0.05, 0.01), metavar=('POS', 'NEG'),
                    help='edge fractions for the zoom-subset sagittal tile (joint view)')
    a = ap.parse_args()
    import pyvista as pv
    pv.OFF_SCREEN = True
    (OUT / 'tiles').mkdir(parents=True, exist_ok=True)
    surf = timed('build hull (fsLR midthickness + cerebellum)', hull, pv)
    for cv, key in SPLITS.items():
        d = timed(f'{cv}: load split + FC', split_data, pv, key)
        for edges in a.edges:
            tiles = []
            for view, _ in VIEWS:
                img = crop(timed(f'{cv}: render {edges} {view}', render, pv, surf, d, view, edges, (a.frac_pos, a.frac_neg)))
                plt.imsave(OUT / 'tiles' / f'fc_{cv}_{edges}_{view}.png', img)
                tiles.append(img)
            out = OUT / f'fc_{cv}_split_brain_{edges}.png'
            timed(f'{cv}: compose {edges}', compose, tiles, cv, key, edges, d, (a.frac_pos, a.frac_neg), out)
            print('wrote', out)
        # zoom subset (ch9_qual_matrix.zoom_regions) for the joint view: sagittal FC tile only
        sub = np.isin(d['v'], qm.zoom_regions(qm.split_data(key))[1])
        img = crop(timed(f'{cv}: render zoom sagittal', render, pv, surf, d, 'left_lateral', 'fc', tuple(a.zoom_frac), sub))
        plt.imsave(OUT / 'tiles' / f'fc_{cv}_zoom_fc_left_lateral.png', img)
    print('total', round(sum(t for _, t in TIMES), 1), 's')


if __name__ == '__main__':
    main()
