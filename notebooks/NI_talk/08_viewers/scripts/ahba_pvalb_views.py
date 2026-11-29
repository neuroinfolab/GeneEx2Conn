"""AHBA sampling sites coloured by one gene (default PVALB, viridis): per donor, all donors joined, and the S456 mean.

Panels (figures/ahba/):
  ahba_<gene>_donors.png    6 donors, left sagittal view, native (corrected MNI) sample positions on a translucent
                            MNI152 brain surface
  ahba_<gene>_all.png       all 3,466 wells in one brain
  ahba_<gene>_s456.png      population mean on S456 (left lateral + medial cortex, subcortex/cerebellum)
  single renders in cache/ahba/ (transparent PNG) for re-layout

Data (reused, not rebuilt):
  wells:  gtex_gp out/derived/ahba_basis/wells_srs.pkl (abagen get_samples_in_mask, corrected MNI, per-donor scaled
          robust sigmoid, so donors share one 0-1 scale)
  S456:   gtex_gp data/raw/ahba/S456/microarray/srs/AHBA_schaefer456_mean_mirror_interpolate.csv (post-cbfix build)
  parcel rendering: 04_connection_embeddings/scripts/render_brain.py Brain (yabplot fsLR + 4S subcortical meshes)

Runs in vformer_env (PyVista off-screen); see ahba_pvalb_views.sh.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault('PYVISTA_OFF_SCREEN', 'true')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

CH8 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CH8.parent / '04_connection_embeddings' / 'scripts'))
GTEX = Path('/scratch/asr655/neuroinformatics/Seq2GeneEx/gtex_gp')
WELLS = GTEX / 'out/derived/ahba_basis/wells_srs.pkl'
S456 = GTEX / 'data/raw/ahba/S456/microarray/srs/AHBA_schaefer456_mean_mirror_interpolate.csv'
DONORS = {'9861': 'H0351.2001', '10021': 'H0351.2002', '12876': 'H0351.1009',
          '14380': 'H0351.1012', '15496': 'H0351.1015', '15697': 'H0351.1016'}
CACHE, FIG = CH8 / 'cache' / 'ahba', CH8 / 'figures' / 'ahba'
CMAP = 'viridis'


def mni_shell(pv):
    """MNI152 brain-mask surface (marching cubes, smoothed): exact MNI space, unlike the fsLR midthickness."""
    from nilearn import datasets
    from skimage import measure
    img = datasets.load_mni152_brain_mask(resolution=2)
    vol = img.get_fdata()
    v, f, _, _ = measure.marching_cubes(vol, 0.5)
    v = (img.affine @ np.c_[v, np.ones(len(v))].T).T[:, :3]
    m = pv.PolyData(v, np.hstack([np.full((len(f), 1), 3), f]).ravel())
    return m.smooth_taubin(n_iter=60, pass_band=0.05)


def camera(p, d=520):
    p.camera_position = [(-d, -18, 10), (0, -18, 10), (0, 0, 1)]  # left sagittal, centred on the brain
    p.camera.parallel_projection = True
    p.camera.parallel_scale = 92


def render_points(pv, shell, xyz, vals, clim, out, window=(1400, 1050), radius=2.2):
    p = pv.Plotter(off_screen=True, window_size=list(window))
    p.set_background('white')
    p.add_mesh(shell, color=(0.80, 0.80, 0.82), opacity=0.16, smooth_shading=True, specular=0.1)
    pts = pv.PolyData(np.asarray(xyz, float))
    pts['v'] = np.asarray(vals, float)
    p.add_mesh(pts.glyph(geom=pv.Sphere(radius=radius, theta_resolution=12, phi_resolution=12), scale=False,
                         orient=False),
               scalars='v', cmap=CMAP, clim=clim, show_scalar_bar=False, smooth_shading=True, ambient=0.35,
               diffuse=0.75, specular=0.15)
    camera(p)
    img = p.screenshot(str(out), return_img=True, transparent_background=True)
    p.close()
    return img


def crop(img, pad=8):
    a = img[..., 3] if img.shape[-1] == 4 else (img[..., :3] < 250).any(-1)
    ys, xs = np.where(a > 0)
    return img[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]


def colorbar(fig, rect, clim, label):
    cax = fig.add_axes(rect)
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(*clim))
    cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
    cb.set_ticks([clim[0], clim[1]])
    cb.set_ticklabels(['low', 'high'])
    cb.ax.tick_params(labelsize=13, length=0)
    cb.outline.set_visible(False)
    cax.set_title(label, fontsize=13, pad=4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gene', default='PVALB')
    a = ap.parse_args()
    import pyvista as pv
    pv.OFF_SCREEN = True
    CACHE.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    g = a.gene

    w = pd.read_pickle(WELLS)
    vals, xyz, donor = w['expr'][g].to_numpy(), w['coords'][['x', 'y', 'z']].to_numpy(), np.asarray(w['donor']).astype(str)
    clim = (0.0, 1.0)  # SRS scale shared by all donors
    shell = mni_shell(pv)

    # per donor
    tiles = []
    for k, (did, name) in enumerate(DONORS.items(), 1):
        m = donor == did
        img = render_points(pv, shell, xyz[m], vals[m], clim, CACHE / f'{g}_donor{k}.png')
        tiles.append((f'Donor {k}  (n = {m.sum()})', crop(img)))
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), facecolor='white')
    for ax, (t, img) in zip(axes.ravel(), tiles):
        ax.imshow(img)
        ax.set_title(t, fontsize=15)
        ax.axis('off')
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.12, wspace=0.03, hspace=0.18)
    colorbar(fig, [0.36, 0.05, 0.28, 0.025], clim, f'{g} expression')
    fig.savefig(FIG / f'ahba_{g}_donors.png', dpi=300, facecolor='white')
    plt.close(fig)

    # all donors joined
    img = crop(render_points(pv, shell, xyz, vals, clim, CACHE / f'{g}_all.png', radius=1.9))
    fig = plt.figure(figsize=(6, 5.0), facecolor='white')
    ax = fig.add_axes([0.0, 0.16, 1.0, 0.76])
    ax.imshow(img)
    ax.axis('off')
    ax.set_title(f'All donors  (n = {len(vals):,} samples)', fontsize=15)
    colorbar(fig, [0.3, 0.07, 0.4, 0.035], clim, f'{g} expression')
    fig.savefig(FIG / f'ahba_{g}_all.png', dpi=300, facecolor='white')
    plt.close(fig)

    # S456 population mean
    from render_brain import Brain
    v456 = pd.read_csv(S456, usecols=['label', g]).sort_values('label')[g].to_numpy()
    lo, hi = np.nanpercentile(v456, [2, 98])
    b = Brain()
    views = [('left_lateral', 'Lateral'), ('left_medial', 'Medial'), ('subcortex', 'Subcortex')]
    imgs = []
    for view, t in views:
        im = crop(b.render(v456, view, vmin=lo, vmax=hi, cmap=CMAP))
        plt.imsave(CACHE / f'{g}_s456_{view}.png', im)
        imgs.append((t, im))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), facecolor='white')
    for ax, (t, im) in zip(axes, imgs):
        ax.imshow(im)
        ax.set_title(t, fontsize=15, color='#555555')
        ax.axis('off')
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.2, wspace=0.03)
    colorbar(fig, [0.36, 0.08, 0.28, 0.04], (lo, hi), f'{g}, population mean (S456)')
    fig.savefig(FIG / f'ahba_{g}_s456.png', dpi=300, facecolor='white')
    plt.close(fig)
    print('wrote', *sorted(FIG.glob(f'ahba_{g}_*.png')), sep='\n  ')


if __name__ == '__main__':
    main()
