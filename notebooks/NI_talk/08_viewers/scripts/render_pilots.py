"""On-brain render pilots (sandbox for the on-brain skill), each variant timed. Runs in vformer_env (PyVista + yabplot).

  split      train / test split as a connectome on the brain: S456 nodes at their MNI centroids (train grey, test
             orange), strongest population-FC edges within train (grey) and within test (orange), train-test edges left
             out (never used); Ch4 cached split (spatial seed 42 fold 3), HCP group FC (Ch4 cache/pop_FC.npz).
             Variants: hull = fsLR midthickness (both hemispheres, translucent) | MNI152 grey-matter surface; views
             left lateral, dorsal.
  ahba       AHBA sample positions (PVALB, per-donor SRS scale) on a translucent brain. Variants: current smooth
             MNI152 brain-mask shell | gyrified MNI152 grey-matter surface (exact MNI) | fsLR midthickness left
             hemisphere with left-hemisphere samples only.
  vertex     Sydnor 2021 S-A axis at native vertex resolution (fsLR 32k, neuromaps) on midthickness / inflated /
             very inflated, next to the parcellated version.

Writes figures/brain_renders/<pilot>/*.png and figures/brain_renders/timings_pilots.csv.

  bash notebooks/NI_talk/08_viewers/scripts/render_pilots.sh [--pilots split ahba vertex]
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('PYVISTA_OFF_SCREEN', 'true')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

CH8 = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[4]
CH4 = CH8.parent / '04_connection_embeddings'
OUT = CH8 / 'figures' / 'brain_renders'
ATLAS = REPO / 'data' / 'atlases' / 'atlas-4S456Parcels_dseg_reformatted.csv'
WELLS = Path('/scratch/asr655/neuroinformatics/Seq2GeneEx/gtex_gp/out/derived/ahba_basis/wells_srs.pkl')
SA_GII = CH4 / 'cache' / 'sa_axis' / 'annotations' / 'sydnor2021' / 'SAaxis' / 'fsLR'
SA_CMAP = LinearSegmentedColormap.from_list('sa_yellow_purple', ['#E0A800', '#FFE98A', '#F2F0F7', '#9E9AC8', '#4A1486'])
TRAIN_C, TEST_C = '#9A9A9A', '#F28E2B'  # cv_split_views.py colours
TIMES = []


def timed(step, fn, *a, **k):
    t = time.perf_counter()
    out = fn(*a, **k)
    TIMES.append(dict(step=step, seconds=round(time.perf_counter() - t, 3)))
    print(f'  {step}: {TIMES[-1]["seconds"]:.2f} s', flush=True)
    return out


def crop(img, pad=10):
    a = img[..., 3] if img.shape[-1] == 4 else (img[..., :3] < 250 if img.dtype == np.uint8 else img[..., :3] < 0.99).any(-1)
    ys, xs = np.where(a > 0)
    return img[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]


def white(img):
    img = img.astype(float) / (255 if img.dtype == np.uint8 else 1)
    if img.shape[-1] == 3:
        return img
    a = img[..., 3:4]
    return img[..., :3] * a + (1 - a)


# ------------------------------------------------------------------------------------------------- surfaces
def fslr(name, hemis='LR'):
    """yabplot's fsLR 32k surfaces (midthickness / inflated / very_inflated) as PyVista meshes, per hemisphere."""
    import pyvista as pv
    import nibabel as nib
    from yabplot.data import get_surface_paths
    paths = get_surface_paths(name, 'bmesh')
    paths = paths if isinstance(paths, (list, tuple)) else list(paths.values()) if isinstance(paths, dict) else [paths]
    out = {}
    for p in paths:
        p = str(p)
        h = 'L' if '.L.' in p or '_L' in p or 'lh' in p.lower() else 'R'
        if h not in hemis:
            continue
        g = nib.load(p)
        v, f = g.agg_data('NIFTI_INTENT_POINTSET'), g.agg_data('NIFTI_INTENT_TRIANGLE')
        out[h] = pv.PolyData(v, np.c_[np.full(len(f), 3), f].ravel())
    return out


def mni_surface(pv, kind='brain', resolution=2, iters=60):
    """MNI152 surface by marching cubes: 'brain' = smooth brain mask (current AHBA shell), 'gm' = grey-matter mask
    at 1 mm (gyrified, exact MNI space)."""
    from nilearn import datasets
    from skimage import measure
    img = datasets.load_mni152_brain_mask(resolution=resolution) if kind == 'brain' else \
        datasets.load_mni152_gm_mask(resolution=resolution, threshold=0.2)
    vol = img.get_fdata()
    v, f, _, _ = measure.marching_cubes(vol, 0.5)
    v = (img.affine @ np.c_[v, np.ones(len(v))].T).T[:, :3]
    m = pv.PolyData(v, np.c_[np.full(len(f), 3), f].ravel())
    return m.smooth_taubin(n_iter=iters, pass_band=0.05)


def camera(p, view, scale=95):
    c = (0, -18, 12)
    pos = {'left_lateral': (-600, -18, 12), 'dorsal': (0, -18, 600)}[view]
    up = (0, 0, 1) if view == 'left_lateral' else (0, 1, 0)
    p.camera_position = [pos, c, up]
    p.camera.parallel_projection = True
    p.camera.parallel_scale = scale


def shot(p):
    img = p.screenshot(return_img=True, transparent_background=True)
    p.close()
    return img


# ------------------------------------------------------------------------------------------------- split
def split_data():
    z = np.load(CH4 / 'cache' / 'edges' / 'FC_s42f3.npz', allow_pickle=True)
    true_idx, split_r = z['region_true_idx'], np.asarray(z['split_region']).astype(str)
    A = pd.read_csv(ATLAS)
    xyz = A[['mni_x', 'mni_y', 'mni_z']].to_numpy()[true_idx]
    F = np.load(CH4 / 'cache' / 'pop_FC.npz')['y'].astype(float)[np.ix_(true_idx, true_idx)]
    return xyz, split_r == 'test', F


def top_edges(F, mask, frac):
    iu = np.triu_indices(len(F), 1)
    keep = mask[iu[0]] & mask[iu[1]]
    w = F[iu][keep]
    thr = np.quantile(w, 1 - frac)
    sel = w >= thr
    return np.c_[iu[0][keep][sel], iu[1][keep][sel]], w[sel]


def render_split(hull, view, xyz, test, F, frac_train=0.01, frac_test=0.04):
    import pyvista as pv
    p = pv.Plotter(off_screen=True, window_size=[1500, 1200])
    p.set_background('white')
    for m in hull:
        p.add_mesh(m, color=(0.70, 0.70, 0.73), opacity=0.28, smooth_shading=True, specular=0.25, specular_power=12,
                   ambient=0.25, diffuse=0.85)  # prominent hull
    for mask, col, frac, rad in ((~test, TRAIN_C, frac_train, 0.22), (test, TEST_C, frac_test, 0.38)):
        e, _ = top_edges(F, mask, frac)
        lines = pv.PolyData(xyz.astype(float), lines=np.c_[np.full(len(e), 2), e].ravel())
        p.add_mesh(lines.tube(radius=rad, n_sides=10), color=col, opacity=0.55 if col == TRAIN_C else 0.85, smooth_shading=True)
    for mask, col, r in ((~test, TRAIN_C, 0.8), (test, TEST_C, 1.3)):  # small nodes
        pts = pv.PolyData(xyz[mask].astype(float)).glyph(geom=pv.Sphere(radius=r, theta_resolution=16, phi_resolution=16),
                                                          scale=False, orient=False)
        p.add_mesh(pts, color=col, smooth_shading=True, specular=0.3, ambient=0.3)
    camera(p, view)
    return shot(p)


def pilot_split():
    import pyvista as pv
    d = OUT / 'split'
    d.mkdir(parents=True, exist_ok=True)
    xyz, test, F = timed('split: load split + FC', split_data)
    hulls = {'fslr_midthickness': lambda: list(fslr('midthickness').values()),
             'mni_gm': lambda: [mni_surface(pv, 'gm', resolution=1, iters=30)]}
    tiles = {}
    for hname, mk in hulls.items():
        hull = timed(f'split: build hull {hname}', mk)
        for view in ('left_lateral', 'dorsal'):
            img = timed(f'split: render {hname} {view}', render_split, hull, view, xyz, test, F)
            plt.imsave(d / f'split_{hname}_{view}.png', crop(img))
            tiles[(hname, view)] = crop(img)
    sheet(tiles, ['fslr_midthickness', 'mni_gm'], ['left_lateral', 'dorsal'],
          {'fslr_midthickness': 'Hull: fsLR midthickness', 'mni_gm': 'Hull: MNI152 grey matter'},
          {'left_lateral': 'Left lateral', 'dorsal': 'Dorsal'}, OUT / 'gallery_split.png',
          legend=[(TRAIN_C, 'Train regions / train-train edges (top 1%)'), (TEST_C, 'Test regions / test-test edges (top 4%)')])


# ------------------------------------------------------------------------------------------------- ahba
def render_ahba(shells, xyz, vals, opacity, radius=1.9):
    import pyvista as pv
    p = pv.Plotter(off_screen=True, window_size=[1500, 1150])
    p.set_background('white')
    for m in shells:
        p.add_mesh(m, color=(0.80, 0.80, 0.82), opacity=opacity, smooth_shading=True, specular=0.2, specular_power=15,
                   ambient=0.25, diffuse=0.8)
    pts = pv.PolyData(np.asarray(xyz, float))
    pts['v'] = np.asarray(vals, float)
    p.add_mesh(pts.glyph(geom=pv.Sphere(radius=radius, theta_resolution=14, phi_resolution=14), scale=False, orient=False),
               scalars='v', cmap='viridis', clim=(0, 1), show_scalar_bar=False, smooth_shading=True, ambient=0.35,
               diffuse=0.75, specular=0.2)
    camera(p, 'left_lateral', scale=92)
    return shot(p)


def pilot_ahba():
    import pyvista as pv
    d = OUT / 'ahba'
    d.mkdir(parents=True, exist_ok=True)
    w = timed('ahba: load wells', pd.read_pickle, WELLS)
    vals, xyz = w['expr']['PVALB'].to_numpy(), w['coords'][['x', 'y', 'z']].to_numpy()
    left = xyz[:, 0] < 0
    shells = {'mask_smooth': timed('ahba: build MNI brain-mask shell', lambda: [mni_surface(pv, 'brain')]),
              'mni_gm': timed('ahba: build MNI grey-matter shell (1 mm)', lambda: [mni_surface(pv, 'gm', resolution=1, iters=30)]),
              'fslr_lh': timed('ahba: load fsLR midthickness (left)', lambda: [fslr('midthickness', 'L')['L']])}
    variants = [('mask_smooth', 0.16, None, 'Current: smooth MNI brain mask, all samples'),
                ('mni_gm', 0.12, None, 'Gyrified MNI grey matter (opacity 0.12), all samples'),
                ('mni_gm', 0.22, left, 'Gyrified MNI grey matter (opacity 0.22), left samples'),
                ('fslr_lh', 0.25, left, 'fsLR midthickness left hemisphere (0.25), left samples')]
    tiles = []
    for k, (s, op, m, lab) in enumerate(variants):
        sel = np.ones(len(vals), bool) if m is None else m
        img = timed(f'ahba: render {s} op{op} {"left" if m is not None else "all"}', render_ahba, shells[s], xyz[sel], vals[sel], op)
        plt.imsave(d / f'ahba_{k}_{s}_op{op}.png', crop(img))
        tiles.append((lab + f'  (n = {sel.sum():,})', crop(img)))
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.4), facecolor='white')
    for ax, (t, img) in zip(axes.ravel(), tiles):
        ax.imshow(white(img)); ax.axis('off'); ax.set_title(t, fontsize=12)
    cax = fig.add_axes([0.37, 0.04, 0.26, 0.018])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap='viridis'), cax=cax,
                      orientation='horizontal')
    cb.set_ticks([0, 1], labels=['low', 'high']); cb.set_label('PVALB expression (per-donor SRS)')
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.08, wspace=0.03, hspace=0.12)
    fig.savefig(OUT / 'gallery_ahba.png', dpi=220, facecolor='white')
    plt.close(fig)


# ------------------------------------------------------------------------------------------------- vertex
def pilot_vertex():
    import nibabel as nib
    import yabplot as yab
    from yabplot.data import get_surface_paths
    d = OUT / 'vertex'
    d.mkdir(parents=True, exist_ok=True)
    vals = {h: nib.load(SA_GII / f'source-sydnor2021_desc-SAaxis_space-fsLR_den-32k_hemi-{h}_feature.func.gii').agg_data().astype(float)
            for h in 'LR'}
    for h in vals:  # medial wall is stored as 0 in the neuromaps file
        vals[h][vals[h] == 0] = np.nan
    lim = float(np.nanquantile(np.abs(np.r_[vals['L'], vals['R']]), 0.98))
    tiles = {}
    for bmesh in ('midthickness', 'inflated', 'very_inflated'):
        paths = get_surface_paths(bmesh, 'bmesh')
        paths = sorted(map(str, paths if isinstance(paths, (list, tuple)) else paths.values() if isinstance(paths, dict) else [paths]))
        lp = [p for p in paths if '.L.' in p or '_L' in p][0]
        rp = [p for p in paths if '.R.' in p or '_R' in p][0]

        def go():
            lh, rh = yab.load_vertexwise_mesh(lp, rp, vals['L'], vals['R'])
            fig, ax = plt.subplots(figsize=(8, 3.2))
            yab.plot_vertexwise(lh, rh, views=['left_lateral', 'left_medial'], layout=(1, 2), cmap=SA_CMAP, vminmax=[-lim, lim],
                                nan_color=(0.85, 0.85, 0.85), zoom=1.3, ax=ax, display_type='matplotlib')
            img = np.asarray(ax.images[0].get_array())
            plt.close(fig)
            return img
        img = timed(f'vertex: {bmesh} (2 views)', go)
        plt.imsave(d / f'sa_vertex_{bmesh}.png', crop(img))
        tiles[('vertex', bmesh)] = crop(img)
        par = OUT / 'renders' / f'sa__{bmesh}__sharp.png'
        if par.exists():
            tiles[('parcel', bmesh)] = crop(plt.imread(par))
    sheet(tiles, ['midthickness', 'inflated', 'very_inflated'], ['vertex', 'parcel'],
          {'midthickness': 'Gyrified', 'inflated': 'Inflated', 'very_inflated': 'Very inflated'},
          {'vertex': 'Vertex-wise (native fsLR 32k)', 'parcel': 'Schaefer-400 parcels (sharp)'}, OUT / 'gallery_sa_vertex.png',
          rows_are='bmesh', cbar=(SA_CMAP, 'S-A axis (Sydnor 2021)', ['sensorimotor', 'association']))


# ------------------------------------------------------------------------------------------------- sheet
def sheet(tiles, rows, cols, rlab, clab, out, legend=None, rows_are='first', cbar=None):
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(5.2 * len(cols), 3.6 * len(rows)), squeeze=False, facecolor='white')
    for r, rk in enumerate(rows):
        for c, ck in enumerate(cols):
            key = (rk, ck) if rows_are == 'first' else (ck, rk)
            ax = axes[r, c]
            if key in tiles:
                ax.imshow(white(tiles[key]))
            ax.axis('off')
            if r == 0:
                ax.set_title(clab[ck], fontsize=13, fontweight='bold')
            if c == 0:
                ax.text(-0.02, 0.5, rlab[rk], transform=ax.transAxes, rotation=90, ha='right', va='center', fontsize=12)
    bottom = 0.1
    if legend:
        fig.legend(handles=[matplotlib.lines.Line2D([], [], color=c, marker='o', lw=2.5, ms=9, label=l) for c, l in legend],
                   loc='lower center', ncol=len(legend), frameon=False, fontsize=11)
    if cbar:
        cax = fig.add_axes([0.35, 0.04, 0.3, 0.02])
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap=cbar[0]), cax=cax,
                          orientation='horizontal')
        cb.set_ticks([0, 1], labels=cbar[2]); cb.set_label(cbar[1])
    fig.subplots_adjust(left=0.05, right=0.99, top=0.93, bottom=bottom, wspace=0.03, hspace=0.08)
    fig.savefig(out, dpi=220, facecolor='white')
    plt.close(fig)
    print(f'wrote {out.relative_to(CH8)}', flush=True)


def main(a):
    t0 = time.perf_counter()
    timed('import yabplot + pyvista', lambda: (__import__('yabplot'), __import__('pyvista')))
    for name in a.pilots:
        {'split': pilot_split, 'ahba': pilot_ahba, 'vertex': pilot_vertex}[name]()
    TIMES.append(dict(step='total (script, after interpreter start)', seconds=round(time.perf_counter() - t0, 3)))
    f = OUT / 'timings_pilots.csv'  # one table across runs: rows of the pilots just run are replaced
    old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=['step', 'seconds'])
    keep = ~old.step.str.split(':').str[0].isin(a.pilots) & ~old.step.str.startswith(('import', 'total'))
    pd.concat([old[keep], pd.DataFrame(TIMES)]).to_csv(f, index=False)
    print(f'wrote {f.relative_to(CH8)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pilots', nargs='+', default=['vertex', 'ahba', 'split'], choices=['split', 'ahba', 'vertex'])
    main(ap.parse_args())
