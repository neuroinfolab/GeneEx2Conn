"""On-brain views for Ch7 homology figures: paint per-region colours (categorical or continuous) on both species.

  human_surface(fig, ax_lat, ax_med, colors)   S456 right-hemisphere cortex on fsaverage5 (inflated, sulcal shading);
                                               each vertex takes the label of the nearest RH cortical voxel (<= 4 mm)
  human_slices(axes, colors, cuts)            S456 RH cortex + subcortex + cerebellum on MNI152 2 mm slices
  mouse_slices(axes, colors, views)           Oh 213 regions on CCFv3 25 um slices (right hemisphere coloured, left
                                               hemisphere grey), as Hansen et al. 2026 Fig 1C-D (axial/coronal/sagittal)
colors: {region index: RGB(A)} with S456 row indices (human) or Oh indices (mouse); regions not in the dict are drawn
NONE_COLOR (in the atlas but uncoloured).
"""
import sys
from functools import lru_cache
from pathlib import Path

HOM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOM.parents[1]))
sys.path.insert(0, str(HOM.parents[1] / '06_mouse_prediction/scripts'))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap, to_rgba  # noqa: E402

from _shared import paths  # noqa: E402

NONE_COLOR = (0.82, 0.82, 0.82, 1.0)
OUTSIDE = (1, 1, 1, 0)
LEFT_HEMI = (0.93, 0.93, 0.93, 1.0)
S456_NII = paths.DATA_ROOT / 'atlas_info/atlas-4S456Parcels_space-MNI152NLin6Asym_dseg.nii.gz'
CCF_RES_UM, CCF_MIDLINE_UM = 25, 5700  # as build_region_tables.py
# default mouse views: (axis, slice in um); AP = x, DV = y, LR = z (CCFv3)
MOUSE_VIEWS = (('axial', 4700), ('coronal', 4300), ('coronal', 7100), ('sagittal', 7500))  # most groups (best_mouse_views)
ANNOTATE = False
HUMAN_CUTS = (('z', 4), ('z', -12), ('y', -18), ('y', -60))


# ------------------------------------------------------------------------------------------------ human
@lru_cache(maxsize=1)
def _s456():
    import nibabel as nib
    img = nib.load(S456_NII)
    S = np.asarray(img.dataobj).reshape(img.shape[:3]).astype(int)  # value = S456 row index + 1
    return S, img.affine


@lru_cache(maxsize=1)
def _surface_labels(max_mm=4.0):
    """S456 row index (or -1) per fsaverage5 right-hemisphere vertex: nearest RH cortical voxel within max_mm."""
    from nilearn import datasets, surface
    from scipy.spatial import cKDTree
    fs = datasets.fetch_surf_fsaverage('fsaverage5')
    S, aff = _s456()
    vox = np.argwhere((S >= 201) & (S <= 400))
    xyz = vox @ aff[:3, :3].T + aff[:3, 3]
    verts = surface.load_surf_mesh(fs.pial_right)[0]
    d, k = cKDTree(xyz).query(verts)
    lab = S[tuple(vox[k].T)] - 1
    lab[d > max_mm] = -1  # medial wall
    return fs, lab


def _paint_ids(ids, colors):
    """Integer roi map (1..K, 0 = none) and a ListedColormap for per-region colours."""
    uniq = [i for i in np.unique(ids) if i >= 0]
    pal = [to_rgba(colors.get(int(i), NONE_COLOR)) for i in uniq]
    lut = {i: k + 1 for k, i in enumerate(uniq)}
    roi = np.array([lut.get(i, 0) for i in ids])
    return roi, ListedColormap(pal), len(pal)


def human_surface(fig, ax_lat, ax_med, colors, title=None, dist=8.0):
    from nilearn import plotting
    fs, lab = _surface_labels()
    roi, cmap, n = _paint_ids(lab, colors)
    for ax, view in ((ax_lat, 'lateral'), (ax_med, 'medial')):
        plotting.plot_surf_roi(fs.infl_right, roi_map=roi, hemi='right', view=view, bg_map=fs.sulc_right,
                               bg_on_data=True, darkness=0.35, cmap=cmap, vmin=0.5, vmax=n + 0.5, colorbar=False,
                               axes=ax, figure=fig)
        ax.dist = dist  # camera distance; < ~8 crops the frontal / occipital poles
        ax.set_title(f'{title} ({view})' if title else view, fontsize='medium', y=0.95)


def human_slices(axes, colors, cuts=HUMAN_CUTS, structures=('cortex', 'subcortex', 'cerebellum')):
    """S456 right-hemisphere parcels (default: cortex + subcortex + cerebellum) on MNI slices."""
    import nibabel as nib
    from nilearn import plotting
    from nilearn.datasets import load_mni152_template
    import pandas as pd
    S, aff = _s456()
    lab = pd.read_csv(paths.DATA_ROOT / 'atlas_info/atlas-4S456Parcels_dseg_reformatted_cbfix.csv')
    keep = lab.index[lab.structure.isin(structures) & lab.hemisphere.isin(['R', 'B'])].to_numpy()
    ids = np.where(np.isin(S - 1, keep), S - 1, -1)
    roi, cmap, n = _paint_ids(ids.ravel(), colors)
    img = nib.Nifti1Image(roi.reshape(S.shape).astype(np.int16), aff)
    bg = load_mni152_template(resolution=2)
    for ax, (mode, c) in zip(axes, cuts):
        plotting.plot_roi(img, bg_img=bg, display_mode=mode, cut_coords=[c], axes=ax, cmap=cmap, vmin=0.5,
                          vmax=n + 0.5, colorbar=False, draw_cross=False, annotate=ANNOTATE, black_bg=False, alpha=1.0)
        ax.set_title(f'{ {"x": "sagittal", "y": "coronal", "z": "axial"}[mode] } {mode} = {c:g} mm'.replace('-', '\u2212'),
                     fontsize='medium')


# ------------------------------------------------------------------------------------------------ mouse
@lru_cache(maxsize=1)
def _ccf_oh():
    """(Oh index per CCF voxel or -1, brain mask), 25 um."""
    import build_region_tables as brt
    import mouse_data as md
    annot = brt.read_nrrd(brt.ANNOT)
    desc = brt.descendants(brt.GRAPH)
    reg = md.load(verbose=False)['regions']
    lut = {}
    for i, sid in zip(reg.oh213_index, reg.allen_id):
        for d in desc.get(int(sid), {int(sid)}):
            lut.setdefault(d, int(i))  # Oh regions are disjoint; first claim wins if not
    keys = np.array(sorted(lut))
    vals = np.array([lut[k] for k in keys])
    flat = annot.ravel()
    pos = np.searchsorted(keys, flat)
    pos[pos >= len(keys)] = 0
    hit = keys[pos] == flat
    oh = np.where(hit, vals[pos], -1).reshape(annot.shape)
    return oh, annot > 0


def mouse_slices(axes, colors, views=MOUSE_VIEWS, outline=True):
    oh, brain = _ccf_oh()
    nz = oh.shape[2]
    right = np.arange(nz) * CCF_RES_UM >= CCF_MIDLINE_UM
    for ax, (axis, um) in zip(axes, views):
        k = int(round(um / CCF_RES_UM))
        if axis == 'coronal':
            O, B, R = oh[k], brain[k], np.broadcast_to(right, oh[k].shape)            # DV x LR
        elif axis == 'axial':
            O, B, R = oh[:, k, :], brain[:, k, :], np.broadcast_to(right, oh[:, k, :].shape)  # AP x LR
        else:
            O, B = oh[:, :, k].T, brain[:, :, k].T                                     # DV x AP
            R = np.ones_like(B)
        rgba = np.zeros(O.shape + (4,))
        rgba[B] = LEFT_HEMI
        m = B & R
        rgba[m] = NONE_COLOR
        for i in np.unique(O[m]):
            if i >= 0 and int(i) in colors:
                rgba[m & (O == i)] = to_rgba(colors[int(i)])
        ax.imshow(rgba, interpolation='nearest')
        if outline:  # region boundaries
            E = np.zeros(O.shape, bool)
            E[:-1] |= O[:-1] != O[1:]
            E[:, :-1] |= O[:, :-1] != O[:, 1:]
            E &= B
            ax.imshow(np.where(E[..., None], np.array([[[0.25, 0.25, 0.25, 0.5]]]), 0), interpolation='nearest')
        ax.set_axis_off()
        ax.set_title(f'{axis} {um / 1000:.1f} mm', fontsize='medium')


def best_mouse_views(groups, n_per_axis=None):
    """Helper for choosing slices: for each axis, the slice (um) showing the most distinct matched groups.
    groups: {Oh index: group}. Returns {axis: (um, n_groups)}."""
    oh, brain = _ccf_oh()
    g = np.full(oh.max() + 2, -1)
    names = sorted(set(groups.values()))
    for i, gr in groups.items():
        g[i] = names.index(gr)
    G = np.where(oh >= 0, g[oh], -1)
    right = (np.arange(oh.shape[2]) * CCF_RES_UM >= CCF_MIDLINE_UM)
    out = {}
    for axis, ax_i in (('coronal', 0), ('axial', 1), ('sagittal', 2)):
        best = (0, -1)
        for k in range(0, G.shape[ax_i], 4):
            sl = np.take(G, k, axis=ax_i)
            if axis != 'sagittal':
                sl = sl[..., right]
            elif not right[k]:
                continue
            n = len(np.unique(sl[sl >= 0]))
            best = max(best, (n, k))
        out[axis] = (best[1] * CCF_RES_UM, best[0])
    return out
