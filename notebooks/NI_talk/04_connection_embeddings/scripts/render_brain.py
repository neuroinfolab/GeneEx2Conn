"""Ch4 on-brain renders: 456-parcel maps on a 3D brain (yabplot meshes + PyVista, off-screen). Runs in vformer_env.

Each map is cache/brain/<name>.npz (vals 456 in S456 order, vmin, vmax, cmap; written by the figure scripts, e.g.
h1_smt_figures.py --maps-only); each view is rendered to cache/brain/<name>__<view>.png (skipped when newer than the map).
Cortex: yabplot's Schaefer-400 (fsLR 32k), matched to S456 by label_7network name. Subcortex / cerebellum: the 4S
meshes vendored in gtex_gp (data/brain_viz/brain_atlas_4s/subcortical; same 56 parcels in every 4S resolution;
LH-MN and RH-HN have no mesh), shown inside a translucent cortex. Renderer after gtex_gp eval_onbrain.BrainSurfaceRenderer.

A map holds either values (vals, vmin, vmax, cmap; optional lut = 256 x 3 colours for custom colormaps) or fixed per-parcel
colours (rgb, 456 x 3; e.g. networks).
Cortex default (house render): cortex_inflated = yabplot plot_cortical, Schaefer-400 on the inflated fsLR mesh, sharp parcel
boundaries (no smoothing), left lateral + left medial side by side in one image.
Other views (PyVista): left_lateral, left_medial, right_lateral, right_medial (one hemisphere), dorsal, ventral, anterior, posterior
(both hemispheres), subcortex (left subcortex + cerebellum inside a translucent left hemisphere, lateral).

  bash notebooks/NI_talk/04_connection_embeddings/scripts/render_brain.sh [--maps NAME ...] [--views ...] [--force]
"""
import argparse
import glob
import os
from pathlib import Path

os.environ.setdefault('PYVISTA_OFF_SCREEN', 'true')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CH4 = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[4]
BRAIN = CH4 / 'cache' / 'brain'
SUB_MESHES = '/scratch/asr655/neuroinformatics/Seq2GeneEx/gtex_gp/data/brain_viz/brain_atlas_4s/subcortical'
ATLAS = REPO / 'data' / 'atlases' / 'atlas-4S456Parcels_dseg_reformatted.csv'
DEFAULT_VIEWS = ['left_lateral', 'subcortex']
NAN = (0.82, 0.82, 0.82)
LIGHT = dict(show_scalar_bar=False, smooth_shading=True, lighting=True, ambient=0.45, diffuse=0.6, specular=0.08)


class Brain:
    def __init__(self, mesh='midthickness'):
        import pyvista as pv
        from yabplot.data import _resolve_resource_path, get_surface_paths
        from yabplot.utils import load_gii
        pv.OFF_SCREEN = True
        self.pv = pv
        self.hemi = {}
        for h, path in zip('LR', get_surface_paths(mesh, 'bmesh')):
            v, f = load_gii(path)
            f = np.asarray(f)
            self.hemi[h] = (np.asarray(v, np.float32), np.hstack([np.full((len(f), 1), 3, np.int64), f]).ravel())
        d = Path(_resolve_resource_path('schaefer400', 'cortical')) / 'schaefer400'
        vlab = np.loadtxt(d / 'schaefer400_conte69.csv', dtype=int)  # per vertex, LH then RH; 0 = medial wall
        lut = {}
        for line in open(d / 'schaefer400_LUT.txt'):
            p = line.split()
            if len(p) >= 2 and p[0].isdigit():
                lut[int(p[0])] = p[1]
        names = pd.read_csv(ATLAS)
        idx = {n: i for i, n in enumerate(names.label_7network.fillna(names.label))}
        idx.update({n: i for i, n in enumerate(names.label)})
        self.vert_idx = np.array([idx[lut[k]] if k in lut else -1 for k in vlab])  # vertex -> S456 index (-1 none)
        self.n_lh = len(self.hemi['L'][0])
        assert len(self.vert_idx) == self.n_lh + len(self.hemi['R'][0]), 'atlas / mesh vertex mismatch'
        self.sub, self.sub_hemi = {}, {}
        for p in sorted(glob.glob(f'{SUB_MESHES}/*.vtk')):
            n = Path(p).stem
            if n in idx:
                self.sub[idx[n]] = pv.read(p)
                self.sub_hemi[idx[n]] = names.hemisphere.iloc[idx[n]]

    def _cortex(self, p, vals, sides, kw, opacity=1.0, data=True):
        for h in sides:
            v, f = self.hemi[h]
            m = self.pv.PolyData(v, f)
            if data:
                vi = self.vert_idx[:self.n_lh] if h == 'L' else self.vert_idx[self.n_lh:]
                if vals.ndim == 2:  # fixed colours
                    m['c'] = (np.where((vi >= 0)[:, None], vals[np.clip(vi, 0, None)], NAN) * 255).astype(np.uint8)
                    p.add_mesh(m, scalars='c', rgb=True, opacity=opacity, **LIGHT)
                    continue
                m['d'] = np.where(vi >= 0, vals[np.clip(vi, 0, None)], np.nan).astype(np.float32)
                p.add_mesh(m, scalars='d', opacity=opacity, **kw)
            else:
                p.add_mesh(m, color=NAN, opacity=opacity, smooth_shading=True)

    @staticmethod
    def _camera(p, view, zoom):
        p.reset_camera()
        b = p.bounds
        c = np.array([(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2])
        d = max(b[1] - b[0], b[3] - b[2], b[5] - b[4]) * 2.5
        off, up = {'left_lateral': ((-d, 0, 0), (0, 0, 1)), 'left_medial': ((d, 0, 0), (0, 0, 1)),
                   'right_lateral': ((d, 0, 0), (0, 0, 1)), 'right_medial': ((-d, 0, 0), (0, 0, 1)),
                   'dorsal': ((0, 0, d), (0, 1, 0)), 'ventral': ((0, 0, -d), (0, 1, 0)),
                   'anterior': ((0, d, 0), (0, 0, 1)), 'posterior': ((0, -d, 0), (0, 0, 1)),
                   'subcortex': ((-d, 0, 0), (0, 0, 1))}[view]
        p.camera_position = [tuple(c + off), tuple(c), up]
        p.camera.zoom(zoom)

    def render(self, vals, view, vmin=None, vmax=None, cmap=None, window=1400, zoom=1.15):
        vals = np.asarray(vals, float)
        p = self.pv.Plotter(off_screen=True, window_size=[window, window])
        p.set_background('white')
        kw = dict(cmap=cmap, clim=(vmin, vmax), nan_color=NAN, **LIGHT)
        if view == 'subcortex':  # whole left hemisphere as a shell, so the frame matches the lateral view
            self._cortex(p, vals, 'L', kw, opacity=0.1, data=False)
            for k, m in self.sub.items():
                if self.sub_hemi[k] == 'R':
                    continue
                m = m.copy()
                if vals.ndim == 2:
                    m['c'] = np.tile((vals[k] * 255).astype(np.uint8), (m.n_points, 1))
                    p.add_mesh(m, scalars='c', rgb=True, **LIGHT)
                else:
                    m['d'] = np.full(m.n_points, vals[k], np.float32)
                    p.add_mesh(m, scalars='d', **kw)
        else:
            sides = 'L' if view.startswith('left') else 'R' if view.startswith('right') else 'LR'
            self._cortex(p, vals, sides, kw)
        self._camera(p, view, zoom)
        img = p.screenshot(return_img=True, transparent_background=True)
        p.close()
        return img


YAB_VIEWS = {'cortex_inflated': ('inflated', 'sharp')}  # view -> (yabplot bmesh, proc_vertices)


def yab_cortex(vals, cmap, vmin, vmax, bmesh='inflated', proc='sharp'):
    """Left lateral + medial of a 400-parcel map with yabplot (house cortex render); RGBA, cropped, half resolution."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import yabplot as yab
    from PIL import Image
    names = pd.read_csv(ATLAS).iloc[:400].label_7network.tolist()
    v = np.asarray(vals, float)[:400]
    v = np.where(v == 0, 1e-9, v)  # 'sharp' treats 0 as unlabelled
    data = {n: x for n, x in zip(names, v) if np.isfinite(x)}
    fig, ax = plt.subplots(figsize=(8, 3.2))
    yab.plot_cortical(data=data, atlas='schaefer400', views=['left_lateral', 'left_medial'], layout=(1, 2), bmesh=bmesh,
                      proc_vertices=proc, cmap=cmap, vminmax=[vmin, vmax], nan_color=NAN, zoom=1.3, ax=ax,
                      display_type='matplotlib')
    img = np.asarray(ax.images[0].get_array())
    plt.close(fig)
    img = (img * 255).astype(np.uint8) if img.dtype != np.uint8 else img
    if img.shape[-1] == 3:  # white background -> transparent
        img = np.dstack([img, np.where((img < 250).any(-1), 255, 0).astype(np.uint8)])
    ys, xs = np.where(img[..., 3] > 5)
    img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    im = Image.fromarray(img)
    return np.asarray(im.resize((im.width // 2, im.height // 2), Image.LANCZOS))


def colormap(z):
    from matplotlib.colors import ListedColormap
    return ListedColormap(np.asarray(z['lut'], float)) if 'lut' in z else str(z['cmap'])


def main(a):
    from PIL import Image
    files = [BRAIN / f'{m}.npz' for m in a.maps] if a.maps else sorted(BRAIN.glob('*.npz'))
    brain = None
    for f in files:
        z = np.load(f, allow_pickle=True)
        views = a.views or ([str(v) for v in z['views']] if 'views' in z else DEFAULT_VIEWS)
        for view in views:
            out = BRAIN / f'{f.stem}__{view}.png'
            if out.exists() and out.stat().st_mtime > f.stat().st_mtime and not a.force:
                continue
            if view in YAB_VIEWS:
                if 'rgb' in z:
                    raise NotImplementedError(f'{f.stem}: {view} takes values + colormap, not fixed colours')
                img = yab_cortex(z['vals'], colormap(z), float(z['vmin']), float(z['vmax']), *YAB_VIEWS[view])
                Image.fromarray(img).save(out)
                print('wrote', out.relative_to(CH4), flush=True)
                continue
            brain = brain or Brain(a.mesh)
            img = (brain.render(z['rgb'], view) if 'rgb' in z else
                   brain.render(z['vals'], view, float(z['vmin']), float(z['vmax']), colormap(z)))
            Image.fromarray(img).save(out)
            print('wrote', out.relative_to(CH4))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--maps', nargs='*', help='map names in cache/brain (default: all)')
    ap.add_argument('--views', nargs='*', help=f'default: the map\'s own list, else {DEFAULT_VIEWS}')
    ap.add_argument('--mesh', default='midthickness')
    ap.add_argument('--force', action='store_true')
    main(ap.parse_args())
