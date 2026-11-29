"""Sphere projection and spin-null renders of a parcel map (left hemisphere, fsaverage, PyVista off-screen).

fsaverage white / pial / inflated / sphere share one vertex order, so the folded brain inflates into its sphere and back.
The rotation is the exact one behind each stored spin (spin_geometry.py), applied to the true map on the sphere. Vasa then
reassigns whole parcels in its greedy order: parcel i takes the true value of parcel perm[i]. That is the null brain.

Mesh: fsaverage 164k, midpoint-subdivided once (655k vertices) with parcel labels mode-filtered on the sphere, so parcel
borders are smooth curves instead of a vertex staircase. A faint graticule turns with the data so the rotation reads.

  stills (figures/slide/sphere/<map>/):
    true_brain.png (inflated), true_brain_folded.png (midthickness), true_sphere.png
    row<r>_rotated.png          rotated true map before reassignment (the medial-wall hole rotates too)
    row<r>_null_sphere.png      parcel-reassigned null on the sphere (borders drawn)
    row<r>_null_brain.png       null on the inflated brain (+ _folded)
  animation (figures/slide/anim/<map>/spin_row<r>.{mp4,gif}):
    folded true brain -> inflate -> sphere -> rotate -> reassign parcels (Vasa order) -> deflate to the null brain

Map: any 456-value npz with vals / vmin / vmax / cmap (default cache/maps/sa_gene.npz, SST). Subcortex is not shown.
Run from the repo root in vformer_env:
  bash notebooks/NI_talk/01_distance_trends/scripts/spin_render.sh --stills --rows 0 4 8 9 9999 --anim 9
"""
import argparse
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pyvista as pv  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.spatial import cKDTree, distance_matrix  # noqa: E402
from scipy.spatial.transform import Rotation, Slerp  # noqa: E402

CH = Path(__file__).resolve().parents[1]
REPO = CH.parents[2]
SPH = CH / 'cache' / 'sphere'
SURF = SPH / 'nnt' / 'tpl-fsaverage' / 'fsaverage' / 'surf'
ANNOT = REPO / 'data/atlases/atl-schaefer2018/fsaverage/atl-Schaefer2018_space-fsaverage_hemi-L_desc-400Parcels7Networks_deterministic.annot'
NAN_RGB = np.array([0.84, 0.84, 0.84])  # house missing / medial wall grey
BORDER_RGB = np.array([0.20, 0.20, 0.20])
BORDER_MIX = 0.35
GIF_SLOW = 1.1  # same convention as the intro movies (GIF 10% slower than MP4)
T = {}  # timings


def tick(k, t0):
    T[k] = T.get(k, 0) + time.time() - t0


def ease(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------------------------------------------------- geometry
def subdivide(faces, n):
    """Midpoint subdivision: original vertices keep their indices; returns (new faces, (m, 2) parent edge per new vertex)."""
    e = np.sort(np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 1)
    edges, inv = np.unique(e, axis=0, return_inverse=True)
    inv = inv.ravel()
    m = n + inv.reshape(3, -1).T  # new vertex on edges (01, 12, 20) of each face
    a, b, c = faces.T
    ab, bc, ca = m.T
    f = np.concatenate([np.c_[a, ab, ca], np.c_[ab, b, bc], np.c_[ca, bc, c], np.c_[ab, bc, ca]])
    return f, edges


def vertex_normals(v, f):
    """Area-weighted vertex normals (PyVista's filter left stale normals after the points changed)."""
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.stack([np.bincount(f.ravel(), np.repeat(fn[:, k], 3), minlength=len(v)) for k in range(3)], 1)
    nn = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(nn > 0, n / np.where(nn > 0, nn, 1), v / np.linalg.norm(v, axis=1, keepdims=True))


def vasa_order(c, R):
    """netneurotools Vasa assignment, also returning the greedy order in which target parcels were filled."""
    d = distance_matrix(c, c @ R)
    col, order = np.zeros(len(c), int), []
    for _ in range(len(d)):
        r = d.min(1).argmax()
        col[r] = d[r].argmin()
        order.append(r)
        d[r] = -np.inf
        d[:, col[r]] = np.inf
    return col, np.array(order)


class Hemi:
    """Left-hemisphere fsaverage surfaces (shared vertex order), smooth parcel labels and per-vertex colouring."""

    def __init__(self, z, subdiv=1, k=24):
        t0 = time.time()
        read = lambda s: nib.freesurfer.read_geometry(str(SURF / f'lh.{s}'))  # noqa: E731
        sph, faces = read('sphere')
        surf = {s: read(s)[0] for s in ('inflated', 'white', 'pial')}
        lab, _, names = nib.freesurfer.read_annot(str(ANNOT))
        assert names[1].decode() == '7Networks_LH_Vis_1' and len(names) == 201  # label k = S456 row k-1
        lab = lab.astype(int) - 1  # -1 = medial wall
        unit0 = sph / np.linalg.norm(sph, axis=1, keepdims=True)
        mid = (surf['white'] + surf['pial']) / 2
        V = {'inflated': surf['inflated'], 'folded': mid, 'sphere': unit0}
        for _ in range(subdiv):
            n = len(V['sphere'])
            faces, edges = subdivide(faces, n)
            for key in V:
                V[key] = np.r_[V[key], V[key][edges].mean(1)]
        unit = V['sphere'] / np.linalg.norm(V['sphere'], axis=1, keepdims=True)
        tick('subdivide', t0)
        t0 = time.time()
        # smooth labels: weighted mode of the original vertex labels within ~1.5 original edge lengths on the sphere
        tree0 = cKDTree(unit0)
        d, idx = tree0.query(unit, k=k)
        h = np.median(d[:, 1]) * 1.2
        w = np.exp(-(d / h) ** 2)
        L = lab[idx] + 1  # 0 = medial wall
        votes = np.zeros((len(unit), 201))
        np.add.at(votes, (np.repeat(np.arange(len(unit)), k), L.ravel()), w.ravel())
        self.lab = votes.argmax(1) - 1
        tick('smooth labels', t0)
        cen = lambda x: x - x.mean(0)  # noqa: E731
        self.inf, self.fold = cen(V['inflated']), cen(V['folded'])
        r_inf = np.sqrt((self.inf ** 2).sum(1).mean())
        self.fold *= r_inf / np.sqrt((self.fold ** 2).sum(1).mean()) * 0.92  # similar on-screen size
        self.unit, self.r = unit, r_inf
        self.sph = unit * r_inf  # sphere at the inflated surface's RMS radius
        self.tri = faces
        self.faces = np.c_[np.full(len(faces), 3), faces].ravel()
        self.tree = cKDTree(unit)
        self.vals = np.asarray(z['vals'], float)[:200]
        self.cmap = plt.get_cmap(str(z['cmap']))
        self.norm = plt.Normalize(float(z['vmin']), float(z['vmax']))
        self.true_rgb = self.parcel_rgb(self.vals)
        self.border = self._border_mask()
        cz = np.load(SPH / 'schaefer400_fsaverage_sphere_centroids.npz')
        self.centroids = cz['coords'][cz['hemi'] == 0]
        print(f'mesh: {len(unit):,} vertices, {len(faces):,} faces', flush=True)

    def parcel_rgb(self, pvals):
        rgb = np.tile(NAN_RGB, (len(self.lab), 1))
        ok = self.lab >= 0
        rgb[ok] = self.cmap(self.norm(pvals[self.lab[ok]]))[:, :3]
        return rgb

    def _border_mask(self):
        L = self.lab[self.tri]
        diff = (L[:, 0] != L[:, 1]) | (L[:, 1] != L[:, 2])
        m = np.zeros(len(self.lab), bool)
        m[np.unique(self.tri[diff])] = True
        return m

    def with_border(self, rgb, a=1.0):
        out = rgb.copy()
        out[self.border] = (1 - BORDER_MIX * a) * rgb[self.border] + BORDER_MIX * a * BORDER_RGB
        return out

    def rotated_rgb(self, R):
        """True map carried by the rotation x -> x @ R: the colour at sphere point y comes from y @ R.T."""
        _, idx = self.tree.query(self.unit @ R.T)
        return self.true_rgb[idx]

    def null_rgb(self, perm):
        return self.parcel_rgb(self.vals[perm[:200]])


def graticule(r, step=30, n=181):
    """Meridians and parallels (lines) on a sphere of radius r."""
    t = np.radians(np.linspace(0, 360, n))
    lines = []
    for lon in np.radians(np.arange(0, 180, step)):  # great circles through the poles
        lines.append(np.c_[np.cos(lon) * np.cos(t), np.sin(lon) * np.cos(t), np.sin(t)])
    for lat in np.radians(np.arange(-90 + step, 90, step)):
        lines.append(np.c_[np.cos(lat) * np.cos(t), np.cos(lat) * np.sin(t), np.full(n, np.sin(lat))])
    pts = np.concatenate(lines) * r
    cells = np.concatenate([np.r_[n, np.arange(n) + k * n] for k in range(len(lines))])
    return pv.PolyData(pts, lines=cells)


# ------------------------------------------------------------------------------------------------------------- scene
class Scene:
    """One off-screen plotter; update points / colours per frame and grab screenshots."""

    def __init__(self, hemi, size=(1400, 1100), zoom=1.0, grid=True):
        t0 = time.time()
        self.h = hemi
        self._ncache = {}
        self.mesh = pv.PolyData(hemi.inf.copy(), hemi.faces)
        self.mesh.point_data['rgb'] = (hemi.true_rgb * 255).astype(np.uint8)
        self.p = pv.Plotter(off_screen=True, window_size=size)
        self.p.set_background('white')
        self.set_points(hemi.inf)
        self.actor = self.p.add_mesh(self.mesh, scalars='rgb', rgb=True, specular=0.12, specular_power=20,
                                     ambient=0.30, diffuse=0.78, show_scalar_bar=False)
        self.actor.prop.interpolation = 'gouraud'
        self.p.remove_all_lights()  # soft key light from the upper left of the camera + a weak headlight
        self.p.add_light(pv.Light(position=(-0.35, 0.55, 1.0), light_type='camera light', intensity=0.72))
        self.p.add_light(pv.Light(light_type='headlight', intensity=0.38))
        self.grid0 = graticule(hemi.r * 1.006)
        self.grid = self.grid0.copy()
        self.grid_actor = self.p.add_mesh(self.grid, color='white', line_width=3.2, opacity=0.0, lighting=False)
        self.grid_on = grid
        self.p.enable_anti_aliasing('ssaa')
        self.zoom = zoom
        tick('scene setup', t0)

    def set_points(self, pts):
        self.mesh.points = pts
        key = next((k for k in ('inf', 'fold', 'sph') if pts is getattr(self.h, k)), None)  # static surface: cache
        if key is None:
            nrm = vertex_normals(pts, self.h.tri)
        else:
            if key not in self._ncache:
                self._ncache[key] = vertex_normals(pts, self.h.tri)
            nrm = self._ncache[key]
        self.mesh.point_data['Normals'] = nrm
        self.mesh.point_data.active_normals_name = 'Normals'
        self.mesh.Modified()

    def set_rgb(self, rgb):
        self.mesh.point_data['rgb'] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

    def set_grid(self, alpha, R=np.eye(3)):
        self.grid.points = self.grid0.points @ R
        self.grid.Modified()
        self.grid_actor.prop.opacity = float(alpha) * 0.8 if self.grid_on else 0.0

    def camera(self, view='lateral'):
        d = {'lateral': (-1, 0, 0), 'medial': (1, 0, 0)}[view]
        self.p.camera_position = [tuple(600 * np.array(d)), (0, 0, 0), (0, 0, 1)]
        self.p.camera.parallel_projection = True
        # fit every surface the scene shows (lateral view: screen x = y axis, screen y = z axis), 4 % margin
        w, hgt = self.p.window_size
        P = np.r_[self.h.inf, self.h.fold, self.h.sph]
        half = max(np.abs(P[:, 1]).max() * hgt / w, np.abs(P[:, 2]).max())
        self.p.camera.parallel_scale = 1.04 * half / self.zoom

    def shot(self):
        t0 = time.time()
        self.p.render()
        img = self.p.screenshot(return_img=True)
        tick('render frames', t0)
        return img


def crop_rgba(img, pad=8):
    """White background -> transparent, cropped to content."""
    a = np.where((img < 250).any(-1), 255, 0).astype(np.uint8)
    ys, xs = np.where(a > 0)
    y0, y1, x0, x1 = max(ys.min() - pad, 0), ys.max() + pad, max(xs.min() - pad, 0), xs.max() + pad
    return np.dstack([img, a])[y0:y1, x0:x1]


def save_png(img, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(crop_rgba(img)).save(path)


def spin(spins, row):
    k = int(np.flatnonzero(spins['rows'] == row)[0])
    return spins['R_l'][k], spins['perm'][k]


# ------------------------------------------------------------------------------------------------------------ stills
def stills(sc, spins, rows, out):
    h = sc.h
    sc.camera('lateral')
    sc.set_grid(0)
    for pts, name in ((h.inf, 'true_brain'), (h.fold, 'true_brain_folded'), (h.sph, 'true_sphere')):
        sc.set_points(pts), sc.set_rgb(h.true_rgb)
        save_png(sc.shot(), out / f'{name}.png')
    for r in rows:
        R, perm = spin(spins, r)
        sc.set_points(h.sph), sc.set_rgb(h.rotated_rgb(R))
        save_png(sc.shot(), out / f'row{r}_rotated.png')
        nul = h.null_rgb(perm)
        sc.set_rgb(h.with_border(nul))
        save_png(sc.shot(), out / f'row{r}_null_sphere.png')
        for pts, sfx in ((h.inf, ''), (h.fold, '_folded')):
            sc.set_points(pts), sc.set_rgb(nul)
            save_png(sc.shot(), out / f'row{r}_null_brain{sfx}.png')
        print('stills row', r, flush=True)


# --------------------------------------------------------------------------------------------------------- animation
def animate(sc, spins, row, out, fps=30, scale=1.0, start='folded'):
    """folded -> inflated -> sphere, rotate (slerp, graticule turns with the data), reassign parcels in Vasa order,
    sphere -> inflated null brain."""
    h = sc.h
    R, perm = spin(spins, row)
    col, order = vasa_order(h.centroids, R)
    assert (col == perm[:200]).all(), 'Vasa order does not reproduce the stored spin'
    slerp = Slerp([0, 1], Rotation.from_matrix([np.eye(3), R.T]))  # column convention; row matrix = transpose
    nul = h.null_rgb(perm)
    rot_end = h.rotated_rgb(R)
    when = np.empty(200)
    when[order] = np.linspace(0, 1, 200)  # time at which each target parcel is filled
    vlab = h.lab
    n = lambda s: max(int(round(s * fps)), 2)  # noqa: E731
    seg = lambda name, s: [(name, i / (n(s) - 1)) for i in range(n(s))]  # noqa: E731
    plan = (seg('hold_start', 0.8) + (seg('unfold', 1.3) if start == 'folded' else []) + seg('to_sphere', 1.4)
            + seg('grid_in', 0.5) + seg('rotate', 2.4) + seg('hold_rot', 0.4) + seg('reassign', 2.2)
            + seg('hold_null', 0.6) + seg('to_brain', 1.5) + seg('hold_end', 1.4))
    start_pts = h.fold if start == 'folded' else h.inf
    sc.camera('lateral')
    frames = []
    for stage, t in plan:
        t0 = time.time()
        e, g, Rt = ease(t), 0.0, np.eye(3)
        if stage == 'hold_start':
            pts, rgb = start_pts, h.true_rgb
        elif stage == 'unfold':
            pts, rgb = (1 - e) * h.fold + e * h.inf, h.true_rgb
        elif stage == 'to_sphere':
            pts, rgb = (1 - e) * h.inf + e * h.sph, h.true_rgb
        elif stage == 'grid_in':
            pts, rgb, g = h.sph, h.true_rgb, e
        elif stage == 'rotate':
            Rt = slerp([e]).as_matrix()[0].T
            pts, rgb, g = h.sph, h.rotated_rgb(Rt), 1
        elif stage == 'hold_rot':
            pts, rgb, g, Rt = h.sph, rot_end, 1 - e, R
        elif stage == 'reassign':  # borders fade in, then each parcel takes its Vasa source value in greedy order
            a = ease(np.clip((t - 0.12 - 0.76 * when) / 0.12, 0, 1))  # parcel k switches at t = 0.12 + 0.76 when[k]
            av = np.where(vlab >= 0, a[np.maximum(vlab, 0)], 1.0)[:, None]
            pts, rgb = h.sph, h.with_border((1 - av) * rot_end + av * nul, ease(t / 0.12))
        elif stage == 'hold_null':
            pts, rgb = h.sph, h.with_border(nul)
        elif stage == 'to_brain':
            pts, rgb = (1 - e) * h.sph + e * h.inf, h.with_border(nul, 1 - e)
        else:
            pts, rgb = h.inf, nul
        sc.set_points(pts), sc.set_rgb(rgb), sc.set_grid(g, Rt)
        tick('frame prep', t0)
        img = Image.fromarray(sc.shot())
        frames.append(img.resize((int(img.width * scale) // 2 * 2, int(img.height * scale) // 2 * 2), Image.LANCZOS)
                      if scale != 1 else img)
    write_movie(frames, out / f'spin_row{row}', fps)


def write_movie(frames, stem, fps):
    t0 = time.time()
    stem.parent.mkdir(parents=True, exist_ok=True)
    w, h = frames[0].size
    p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
                          '-r', str(fps), '-i', '-', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264',
                          '-pix_fmt', 'yuv420p', '-crf', '16', str(stem.with_suffix('.mp4'))], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.asarray(f.convert('RGB')).tobytes())
    p.stdin.close()
    p.wait()
    g = [f.resize((f.width * 2 // 3, f.height * 2 // 3), Image.LANCZOS).convert('P', palette=Image.ADAPTIVE, colors=192)
         for f in frames[::2]]  # GIF: half the frame rate, 2/3 size
    g[0].save(stem.with_suffix('.gif'), save_all=True, append_images=g[1:], duration=int(round(2000 * GIF_SLOW / fps)),
              loop=0, optimize=True)
    tick('encode', t0)
    for s in ('.mp4', '.gif'):
        print('wrote', stem.with_suffix(s), f'({stem.with_suffix(s).stat().st_size / 1e6:.1f} MB)', flush=True)


def main(a):
    t0 = time.time()
    z = np.load(a.map, allow_pickle=True)
    spins = np.load(SPH / 'spins.npz')
    h = Hemi(z, subdiv=a.subdiv)
    sc = Scene(h, zoom=a.zoom, grid=not a.no_grid)
    name = Path(a.map).stem
    if a.stills:
        stills(sc, spins, a.rows, CH / 'figures' / 'slide' / 'sphere' / name)
    for r in (a.anim or []):
        animate(sc, spins, r, CH / 'figures' / 'slide' / 'anim' / name, fps=a.fps, scale=a.scale, start=a.start)
    T['total'] = time.time() - t0
    print('timings (s): ' + ', '.join(f'{k} {v:.1f}' for k, v in T.items()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--map', default=str(CH / 'cache' / 'maps' / 'sa_gene.npz'))
    ap.add_argument('--stills', action='store_true')
    ap.add_argument('--rows', type=int, nargs='+', default=[0, 4, 8, 9, 9999])
    ap.add_argument('--anim', type=int, nargs='*', help='spin rows to animate')
    ap.add_argument('--start', choices=['folded', 'inflated'], default='folded')
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--scale', type=float, default=1.0, help='frame downscale (1.0 = 1400 x 1100 window)')
    ap.add_argument('--zoom', type=float, default=1.0)
    ap.add_argument('--subdiv', type=int, default=1, help='midpoint subdivisions of fsaverage 164k (0 = native)')
    ap.add_argument('--no-grid', action='store_true')
    main(ap.parse_args())
