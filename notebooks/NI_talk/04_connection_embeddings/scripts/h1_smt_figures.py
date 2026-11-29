"""Ch4 H1, SMT story: publication figures (CPU, ~2 min per target; first run also caches the population matrices).

Same statistics as h1_variability.py (reads its tables and reuses load / spins), focused on the SMT, drawn on the brain.
Layouts follow ref/SMT_h1_unexplained.png; regional panel styled after S-A axis figures (Bagautdinova 2025, Zotero
S468VCTC; Vogel 2024, SWB66PBX); framing cf. Ng 2024 (J7SW933Z, molecular correlates of person-to-person connectivity
variability).

  Every figure comes in two views, V = cortex (cortex-cortex edges) | full (cortex + subcortex + cerebellum); the S-A
  axis is computed on cortex and subcortex is embedded on it (edge_attributes.py). Run h1_variability.py first.

  figures/h1_unexplained/smt/<V>/  (GIF: smt/)
    ch4_h1_smt_overview_<T>_<V>.png      A  3D brain, sagittal + subcortex / cerebellum (render_brain.py): parcels coloured
                                          by network (top) and by regional population variability, the mean across-
                                          subject SD of each region's connections (bottom)
                                       B  population connectome, full and symmetric (base layer for the variability-
                                          waves overlay, variability_waves.py); C  population variability matrix
                                       D  SMT error vs variability quintiles (random, spatial; 95% region-bootstrap
                                          CIs)  E  commonality: % of explained error variance from variability alone,
                                          shared with strength / S-A / distance / 3+ groups, and without variability
    ch4_h1_smt_regional_<TAG>_<V>.png  S-A axis (FC G1) and regional mean variability on the cortical surface; regions
                                       (cortex) as S-A position vs variability, held-out regions sized and coloured by
                                       the SMT's regional error; the SMT's regional error on the surface; spin tests
    ch4_h1_smt_controls_<T>_<V>.png  matched curves (within distance, |dG1|, strength), commonality, null gain: SMT only
    ch4_h1_smt_variable_edges_<T>.gif  glass brain cycling through variability bands (top two quintiles)
  cache/pop_<T>.npz                    population target and across-subject SD, 456 x 456 (parcellation order)

Surfaces: nilearn (matplotlib engine; no OpenGL) on fsaverage5 inflated, Schaefer-400 labels from enigmatoolbox
(schaefer_400_fsa5.csv; S456 cortex is Schaefer-400 7-network order).

On-brain 3D views (panel A) are rendered in vformer_env from maps this script writes to cache/brain/:
  python .../h1_smt_figures.py --maps-only && bash .../render_brain.sh && python .../h1_smt_figures.py

  python notebooks/NI_talk/04_connection_embeddings/scripts/h1_smt_figures.py [--targets FC SC] [--no-gif] [--maps-only]
"""
import argparse
import io
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import paths  # noqa: E402
import runs  # noqa: E402
paths.enter_repo()


class _LazyH1:
    """h1_variability imported on first use: it pulls data.data_load (torch, umap, tensorflow; ~3 min on a login node),
    which the drawing-only callers (h1_story.py) never need."""
    def __getattr__(self, k):
        import h1_variability
        return getattr(h1_variability, k)


h1 = _LazyH1()

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from _shared.connectome import add_group_bars, add_small_colorbar  # noqa: E402
from _shared.style import NEUTRAL, use_style  # noqa: E402

CH4 = paths.chapter_dir(4)
OUT = CH4 / 'figures' / 'h1_unexplained' / 'smt'
TAB = CH4 / 'tables'
IND_FC = '/scratch/asr655/neuroinformatics/GeneEx2Conn_data/HCP1200/HCP1200_fMRI/npy'
NET_COLORS = {'Vis': '#781286', 'SomMot': '#4682B4', 'DorsAttn': '#00760E', 'SalVentAttn': '#C43AFA', 'Limbic': '#DCF8A4',
              'Cont': '#E69422', 'Default': '#CD3E4E', 'Subcortical': '#8C8C8C', 'Cerebellum': '#3D3D3D'}  # Ch3 / Yeo
NET_ORDER = list(NET_COLORS)
SMT, SMT_NULL = '#B64342', '#B64342'
SPLIT_LABEL = {'r42f0': 'Random split', 's42f3': 'Spatial split'}
PRED_LABEL = {'variability': 'Population variability', 'distance': 'Distance', 'interhemispheric': 'Interhemispheric',
              'hierarchy mean': 'Hierarchy (mean G1)', 'hierarchy |Δ|': 'Hierarchy (|ΔG1|)', 'strength |y|': 'Strength |y|',
              'consensus': 'SC consensus'}
UNIT = {'FC': 'FC', 'SC': 'SC'}
N_EDGES_BRAIN = 200


# ----------------------------------------------------------------------------------------------- data
def population(target):
    """Group target and across-subject SD for every region pair (456 x 456, parcellation order); cached."""
    out = CH4 / 'cache' / f'pop_{target}.npz'
    if out.exists():
        z = np.load(out)
        return z['y'], z['sd']
    from data.data_load import load_connectome, qsirecon_sc_dir
    measure = runs.measure(target)
    Y = load_connectome(parcellation='S456', dataset=runs.dataset(target), measure=measure, omit_subcortical=False, hemisphere='both')
    base = {'FC': IND_FC, 'UKBB': '/scratch/asr655/neuroinformatics/GeneEx2Conn_data/Penn_UKBB_data/npy/S456'}.get(target) \
        or qsirecon_sc_dir('S456', measure)
    tri = np.load(f'{base}/upper_triangle_index_map.npy', allow_pickle=True).item()
    ind = np.load(f'{base}/connectomes_upper.npy', mmap_mode='r')
    sd_col = np.empty(ind.shape[1], np.float32)
    for s in range(0, ind.shape[1], 16384):
        sd_col[s:s + 16384] = np.nanstd(np.asarray(ind[:, s:s + 16384], dtype=np.float32), axis=0)
    SD = np.full(Y.shape, np.nan, np.float32)
    for (p, q), c in tri.items():
        SD[p, q] = SD[q, p] = sd_col[c]
    np.savez_compressed(out, y=Y.astype(np.float32), sd=SD)
    return Y, SD


def region_info():
    """Per parcel (456, parcellation order): label, network, MNI coords."""
    from data.data_load import load_coords, load_network_labels
    L, N = load_network_labels(parcellation='S456', omit_subcortical=False, dataset='HCP', hemisphere='both')
    C = load_coords(parcellation='S456', omit_subcortical=False, hemisphere='both')
    return np.asarray(L, dtype=object), np.asarray(N, dtype=object), C


def network_order(N):
    return np.lexsort((np.arange(len(N)), [NET_ORDER.index(n) for n in N]))


# ------------------------------------------------------------------------------------------- surfaces
_FS, _LAB = {}, None


def _surf():
    global _LAB
    if not _FS:
        import enigmatoolbox
        from nilearn import datasets
        _FS.update(datasets.fetch_surf_fsaverage('fsaverage5'))
        _LAB = np.loadtxt(os.path.join(os.path.dirname(enigmatoolbox.__file__), 'datasets', 'parcellations', 'schaefer_400_fsa5.csv')).astype(int)
    return _FS, _LAB


def _crop(img, pad=4):
    rgb = img[..., :3]
    keep = (rgb < 0.985).any(-1) & (img[..., 3] > 0.02 if img.shape[-1] == 4 else True)
    ys, xs = np.where(keep)
    return img[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]


def surf_image(vals400, hemi, view, cmap, vmin, vmax, dpi=300, name='map'):
    """One hemisphere view of a 400-parcel map (NaN = grey) as a cropped RGBA array (nilearn matplotlib engine, inflated
    fsaverage5 + sulc). Cached in cache/brain/surf/ by content, so maps can be swapped between figures for free."""
    import hashlib
    cm = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap  # key on the colours, not the name (custom maps share names)
    key = hashlib.md5(np.asarray(vals400, np.float32).tobytes() + np.asarray(cm(np.linspace(0, 1, 64))).tobytes() +
                      f'{hemi}{view}{vmin:.6g}{vmax:.6g}{dpi}'.encode()).hexdigest()[:10]
    f = BRAIN / 'surf' / f'{name}__{hemi}_{view}__{key}.png'
    if f.exists():
        return plt.imread(f)
    from nilearn import plotting
    fs, lab = _surf()
    sl = slice(0, len(lab) // 2) if hemi == 'left' else slice(len(lab) // 2, None)
    lv = lab[sl]
    v = np.full(len(lv), np.nan)
    ok = lv > 0
    v[ok] = vals400[lv[ok] - 1]
    fig = plt.figure(figsize=(2.6, 2.2))
    ax = fig.add_subplot(projection='3d')
    plotting.plot_surf(fs[f'infl_{hemi}'], v, bg_map=fs[f'sulc_{hemi}'], hemi=hemi, view=view, cmap=cmap, vmin=vmin, vmax=vmax,
                       axes=ax, figure=fig, bg_on_data=True, darkness=0.35, colorbar=False, avg_method='median')
    buf = io.BytesIO()
    fig.savefig(buf, dpi=dpi, transparent=True, bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    img = _crop(plt.imread(buf))
    f.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(f, img)
    return img


VAR_CMAP = 'GnBu'  # population variability (teal -> blue; distinct from S-A purple / yellow and error red)
ERR_CMAP = 'Reds'  # SMT |error|
SA_CMAP = mpl.colors.LinearSegmentedColormap.from_list('sa_yellow_purple', ['#E0A800', '#FFE98A', '#F2F0F7', '#9E9AC8', '#4A1486'])  # sensorimotor yellow, association purple (Sydnor 2021)


def cortex_map(kind, target=None, SD=None, E=None, G1=None):
    """Value map for the cortical surface views: (vals400, cmap, vmin, vmax, colourbar label); limits fit on cortex.
    kind: 'variability' (needs SD), 'error' (E, regional SMT |error|), 'sa' (G1; yellow = sensorimotor, purple = association)."""
    if kind == 'variability':
        v = regional_variability(SD)[:400]
        return (v, VAR_CMAP, *np.nanquantile(v, [0.02, 0.98]), 'SD')
    if kind == 'error':
        e = np.asarray(E, float)[:400]
        return (e, ERR_CMAP, *np.nanquantile(e, [0.02, 0.98]), '|error|')
    if kind == 'sa':
        g = np.asarray(G1, float)[:400]
        lim = float(np.nanquantile(np.abs(g), 0.98))
        return (g, SA_CMAP, -lim, lim, 'G1')
    raise ValueError(kind)


def brain_strip(ax, vals400, cmap, vmin, vmax, views=(('left', 'lateral'), ('left', 'medial'), ('right', 'lateral')), title=None,
                cbar_label=None, gap=12, name='map'):
    """Several surface views side by side in one axes, with a small colorbar."""
    imgs = [surf_image(vals400, h, v, cmap, vmin, vmax, name=name) for h, v in views]
    H = max(i.shape[0] for i in imgs)
    canvas = [np.pad(i, (((H - i.shape[0]) // 2, H - i.shape[0] - (H - i.shape[0]) // 2), (0, 0), (0, 0))) for i in imgs]
    sep = np.zeros((H, gap, 4))
    ax.imshow(np.concatenate(sum([[c, sep] for c in canvas], [])[:-1], axis=1))
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize='medium')
    sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin, vmax), cmap=cmap)
    cax = ax.inset_axes([1.01, 0.2, 0.02, 0.6])
    cb = ax.figure.colorbar(sm, cax=cax)
    cb.ax.tick_params(labelsize='x-small', length=2)
    cb.set_ticks([vmin, vmax])
    cb.ax.set_yticklabels([f'{vmin:.2g}', f'{vmax:.2g}'])
    if cbar_label:
        cb.set_label(cbar_label, fontsize='x-small', labelpad=-4)


BRAIN = CH4 / 'cache' / 'brain'
VIEWS_3D = ['left_lateral', 'subcortex']
SUB_COLORS = {'Basal ganglia / midbrain': '#8C6D46', 'Thalamus': '#2E8B8B', 'Hippocampus': '#D4A017', 'Amygdala': '#A0522D',
              'Cerebellum': '#4D4D4D'}
VIEW_LABEL = {'left_lateral': 'Sagittal (lateral)', 'left_medial': 'Sagittal (medial)', 'dorsal': 'Axial (dorsal)',
              'ventral': 'Axial (ventral)', 'anterior': 'Coronal (anterior)', 'posterior': 'Coronal (posterior)',
              'subcortex': 'Subcortex + cerebellum', 'right_lateral': 'Sagittal (right)', 'right_medial': 'Sagittal (right medial)'}


def regional_variability(SD):
    """Per region (456): mean across-subject SD over its connections."""
    V = np.array(SD, float)
    np.fill_diagonal(V, np.nan)
    return np.nanmean(V, axis=1)


def write_map(name, vals=None, cmap=None, vmin=None, vmax=None, rgb=None, views=VIEWS_3D):
    """cache/brain/<name>.npz for render_brain.py: values + colour scale, or fixed colours (rgb); rewritten only when
    the content changes, so renders stay cached."""
    BRAIN.mkdir(parents=True, exist_ok=True)
    f = BRAIN / f'{name}.npz'
    new = (dict(rgb=np.asarray(rgb, np.float32), views=np.array(views)) if rgb is not None else
           dict(vals=np.asarray(vals, np.float32), cmap=cmap, vmin=float(vmin), vmax=float(vmax), views=np.array(views)))
    if f.exists():
        z = np.load(f, allow_pickle=True)
        if set(z.files) == set(new) and all(np.array_equal(z[k], v) for k, v in new.items()):
            return
    np.savez(f, **new)


def network_rgb():
    """Per parcel (456) colour: Yeo-7 network (cortex), structure group (subcortex, cerebellum)."""
    A = pd.read_csv(Path(h1.REPO if hasattr(h1, 'REPO') else '.') / 'data' / 'atlases' / 'atlas-4S456Parcels_dseg_reformatted.csv') \
        if hasattr(h1, 'REPO') else pd.read_csv('data/atlases/atlas-4S456Parcels_dseg_reformatted.csv')
    group = np.where(A.structure == 'cortex', A.network_label,
                     np.select([A.atlas_name == 'ThalamusHCP', A.label.str.contains('Hippocampus'), A.label.str.contains('Amygdala'),
                                A.atlas_name == 'Cerebellum'], ['Thalamus', 'Hippocampus', 'Amygdala', 'Cerebellum'],
                               'Basal ganglia / midbrain'))
    cols = {**NET_COLORS, **SUB_COLORS}
    return np.array([mpl.colors.to_rgb(cols[g]) for g in group])


def _rescale(img, H):
    from PIL import Image
    if img.shape[0] == H:
        return img
    w = round(img.shape[1] * H / img.shape[0])
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((w, H), Image.LANCZOS)
    return np.asarray(im, float) / 255


def brain_tiles(ax, name, views=VIEWS_3D, cbar_label=None, gap=30, labels=True, cortex=None):
    """Rendered 3D views of a map side by side in one axes (view labels above) with a small colorbar (value maps).
    cortex: optional cortex_map() tuple; the 'left_lateral' view is then the nilearn inflated surface instead of yabplot."""
    z = np.load(BRAIN / f'{name}.npz', allow_pickle=True)
    missing = [v for v in views if not (BRAIN / f'{name}__{v}.png').exists() and not (cortex and v == 'left_lateral')]
    if missing:
        ax.text(0.5, 0.5, f'run render_brain.sh ({name})', ha='center', va='center', transform=ax.transAxes)
        ax.axis('off')
        return
    imgs = [surf_image(cortex[0], 'left', 'lateral', *cortex[1:4], name=name) if cortex and v == 'left_lateral'
            else _crop(plt.imread(BRAIN / f'{name}__{v}.png'), pad=8) for v in views]
    imgs = [i[..., :4] if i.shape[-1] == 4 else np.dstack([i, np.ones(i.shape[:2])]) for i in imgs]
    H = max(i.shape[0] for i in imgs)
    imgs = [_rescale(i, H) for i in imgs]  # equal heights, so the nilearn and yabplot views share one scale
    canvas, x0, centers = [], 0, []
    for k, i in enumerate(imgs):
        top = (H - i.shape[0]) // 2
        canvas.append(np.pad(i, ((top, H - i.shape[0] - top), (0, 0), (0, 0))))
        centers.append(x0 + i.shape[1] / 2)
        x0 += i.shape[1] + gap
        if k < len(imgs) - 1:
            canvas.append(np.zeros((H, gap, 4)))
    ax.imshow(np.concatenate(canvas, axis=1))
    if labels:
        for c, v in zip(centers, views):
            ax.text(c, -H * 0.03, VIEW_LABEL[v], ha='center', va='bottom', fontsize='xx-small', color='0.3')
    ax.axis('off')
    if 'rgb' in z:
        return
    vmin, vmax = float(z['vmin']), float(z['vmax'])
    sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin, vmax), cmap=str(z['cmap']))
    cax = ax.inset_axes([1.02, 0.15, 0.03, 0.7])
    cb = ax.figure.colorbar(sm, cax=cax)
    cb.ax.tick_params(labelsize='x-small', length=2)
    cb.set_ticks([vmin, vmax])
    cb.ax.set_yticklabels([f'{vmin:.2g}', f'{vmax:.2g}'])
    if cbar_label:
        cb.set_label(cbar_label, fontsize='x-small', labelpad=-4)


def glass_edges(fig_or_ax, Y, SD, N, C, sel, display_mode='lzr', title=None):
    """Glass brain of the selected edges (index pairs), coloured by network when both ends share it, grey otherwise."""
    from nilearn import plotting
    disp = plotting.plot_glass_brain(None, display_mode=display_mode, axes=fig_or_ax, alpha=0.25, annotate=False,
                                     black_bg=False, plot_abs=False)
    groups = {}
    for i, j in sel:
        key = N[i] if N[i] == N[j] else 'between'
        groups.setdefault(key, []).append((i, j))
    order = ['between'] + [n for n in NET_ORDER if n in groups]
    for key in order:
        if key not in groups:
            continue
        A = np.zeros((len(N), len(N)))
        for i, j in groups[key]:
            A[i, j] = A[j, i] = 1
        col = '#9A9A9A' if key == 'between' else NET_COLORS[key]
        disp.add_graph(A, C, edge_cmap=ListedColormap([col, col]), edge_vmin=0, edge_vmax=1, node_size=0,
                       edge_kwargs={'linewidth': 0.6 if key != 'between' else 0.35, 'alpha': 0.85 if key != 'between' else 0.4})
    used = np.unique(np.array(sel).ravel())
    disp.add_markers(C[used], marker_color=[NET_COLORS[N[k]] for k in used], marker_size=2.5)
    if title:
        disp.title(title, size=7, color='k', bgcolor='w', alpha=0)
    return disp


# ---------------------------------------------------------------------------------------------- panels
def tables(tag, view):
    vt = f'{tag}_{view}'
    return (pd.read_csv(TAB / f'h1_bins_{vt}.csv'), pd.read_csv(TAB / f'h1_coefs_{vt}.csv'),
            pd.read_csv(TAB / f'h1_commonality_{vt}.csv'))


def have_tables(tag, view):
    return (TAB / f'h1_commonality_{tag}_{view}.csv').exists()


def panel_curve(ax, tag, target, view):
    B, _, _ = tables(tag, view)
    s = B[(B.outcome == 'smt_true') & (B.stratum == 'all')].sort_values('q')
    ax.plot(s.v_mid, s['mean'], '-', color=SMT, marker='o', ms=3)
    ax.fill_between(s.v_mid, s.lo, s.hi, color=SMT, alpha=0.15, lw=0)
    ax.set_xlabel('Population variability (across-subject SD)')
    ax.set_ylabel(f'SMT |error| ({UNIT[target]})')
    ax.set_title(SPLIT_LABEL[tag.split('_')[1]], fontsize='medium')


_V = mpl.colormaps[VAR_CMAP]
# commonality segments of variability's own R2 (variability colour family = attributable to variability; S-A purple and
# distance grey mark what it shares with those), then what only the other features explain
COMM_E = [('unique variability', 'only variability', _V(0.95)),
          ('variability & strength', 'shared with strength', _V(0.6)),
          ('variability & hierarchy', 'shared with S-A axis', '#9E9AC8'),
          ('variability & distance', 'shared with distance', '#6B6B6B'),
          ('variability & 3+ groups', 'shared with 2+ others', _V(0.3))]
COMM_REST = ('without variability', 'other features only', NEUTRAL)


def panel_comm(ax, tag, view):
    """R2 of SMT |error|. Top: variability alone (its zero-order R2), split by commonality analysis into the part only
    variability explains and the parts it shares with the other features. Bottom: all features (the same segments plus
    what only the other features explain). The rest (1 - R2) is not explained by any feature."""
    K = tables(tag, view)[2]
    K = K[K.outcome == 'smt_true'].set_index('component')
    r2 = K.r2.clip(lower=0)  # shared pieces can be slightly negative (suppression); drawn as 0
    for y, segs in ((0, COMM_E), (1, COMM_E + [COMM_REST])):
        left = 0.0
        for c, _, col in segs:
            ax.barh(y, r2[c], left=left, color=col, height=0.62, lw=0)
            left += r2[c]
    vt, tot = K.loc['variability total'], K.loc['total R2']
    for y, row in ((0, vt), (1, tot)):
        ax.errorbar(row.r2, y, xerr=[[row.r2 - row.lo], [row.hi - row.r2]], fmt='none', ecolor='k', elinewidth=0.6, capsize=1.5)
    uniq = 100 * K.loc['unique variability', 'r2'] / vt.r2
    ax.text(vt.hi + 0.01, 0, f'R² {vt.r2:.2f}\n{uniq:.0f}% unique', va='center', fontsize='xx-small')
    ax.text(tot.hi + 0.01, 1, f'R² {tot.r2:.2f}', va='center', fontsize='xx-small')
    ax.text(0.01, 1.62, f'Not explained by any feature: {100 * (1 - tot.r2):.0f}%\n(noise, individual differences, model misses)',
            va='center', fontsize=5, color='0.35', linespacing=1.3)
    ax.set_yticks([0, 1], ['Variability\nalone', 'All\nfeatures'], fontsize='x-small')
    ax.set_ylim(1.95, -0.6)
    ax.set_xlim(0, max(tot.hi, vt.hi) * 1.35)
    ax.set_xlabel('R² of SMT |error|')
    ax.set_title(SPLIT_LABEL[tag.split('_')[1]], fontsize='medium')


def matrix_pair(ax_y, ax_v, Y, SD, N, target):
    """B: the full symmetric population connectome (FC RdBu_r [-0.8, 0.8]; SC viridis [0, q99], as _shared.connectome);
    C: population variability. B doubles as the base layer for the variability-waves animation overlay."""
    o = network_order(N)
    Yo, Vo, No = Y[np.ix_(o, o)], SD[np.ix_(o, o)], N[o]
    iu = np.triu_indices(len(o), 1)
    M = np.array(Yo, float)
    np.fill_diagonal(M, 0)
    cmap = 'RdBu_r' if target == 'FC' else 'viridis'
    vmin, vmax = (-0.8, 0.8) if target == 'FC' else (0, float(np.nanquantile(Yo[iu], 0.99)))
    im = ax_y.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
    add_small_colorbar(ax_y.figure, ax_y, im, ticks=[vmin, vmax], fmt='{:.2g}')
    ax_y.set_title(f'Population {target} (HCP)', fontsize='medium')
    V = np.array(Vo, float)
    np.fill_diagonal(V, np.nan)
    vlo, vhi = np.nanquantile(Vo[iu], [0.01, 0.99])
    cm2 = mpl.colormaps[VAR_CMAP].copy(); cm2.set_bad('white')
    im2 = ax_v.imshow(V, cmap=cm2, vmin=vlo, vmax=vhi, interpolation='nearest')
    add_small_colorbar(ax_v.figure, ax_v, im2, ticks=[vlo, vhi], fmt='{:.2g}')
    ax_v.set_title('Population variability (SD)', fontsize='medium')
    for ax in (ax_y, ax_v):
        ax.set_xticks([]); ax.set_yticks([])
        add_group_bars(ax, No, NET_COLORS, sides=('left', 'top'), width=0.03)


def top_edges(SD, n, lo_q=None, hi_q=None, seed=0):
    iu = np.triu_indices(len(SD), 1)
    v = SD[iu]
    ok = np.isfinite(v)
    if lo_q is None:
        k = np.argsort(np.where(ok, v, -np.inf))[::-1][:n]
    else:
        lo, hi = np.nanquantile(v, [lo_q, hi_q])
        cand = np.flatnonzero(ok & (v >= lo) & (v < hi))
        k = np.random.default_rng(seed).choice(cand, min(n, len(cand)), replace=False)
    return list(zip(iu[0][k], iu[1][k]))


# --------------------------------------------------------------------------------------------- figures
def fig_overview(target, Y, SD, N, C, view):
    fig = plt.figure(figsize=(7.2, 8.6))
    gs = fig.add_gridspec(3, 3, width_ratios=[1.25, 1, 1], height_ratios=[1, 1, 1], wspace=0.75, hspace=0.5)
    ga = gs[0, 0].subgridspec(2, 1, hspace=1.0)
    axb, axv = fig.add_subplot(ga[0]), fig.add_subplot(ga[1])
    brain_tiles(axb, 'networks')  # network parcels: yabplot (Schaefer-400 on fsLR)
    brain_tiles(axv, f'variability_{target}', cbar_label='SD', labels=False, cortex=cortex_map('variability', SD=SD))
    for ax, lab in ((axb, 'Network'), (axv, 'Variability')):
        ax.text(-0.03, 0.5, lab, transform=ax.transAxes, rotation=90, ha='right', va='center', fontsize='x-small')
    axb.set_title('Regional population variability', fontsize='medium', pad=9)
    axv.legend(handles=[Line2D([], [], color=c, marker='s', ls='', ms=4, label=n)
                        for n, c in list(NET_COLORS.items())[:7] + list(SUB_COLORS.items())],
               loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=4.5, handletextpad=0.2, columnspacing=0.6,
               borderaxespad=0, frameon=False)
    ax_y, ax_v = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[2, 0])
    keep = np.arange(len(N)) if view == 'full' else np.flatnonzero(~np.isin(N, ('Subcortical', 'Cerebellum')))
    matrix_pair(ax_y, ax_v, Y[np.ix_(keep, keep)], SD[np.ix_(keep, keep)], N[keep], target)
    letters = [(axb, 'A'), (ax_y, 'B'), (ax_v, 'C')]
    for r, split in enumerate(runs.SPLITS):
        tag = runs.tag(target, split)
        if not have_tables(tag, view):
            continue
        axc, axf = fig.add_subplot(gs[r, 1]), fig.add_subplot(gs[r, 2])
        panel_curve(axc, tag, target, view)
        panel_comm(axf, tag, view)
        if r == 0:
            letters += [(axc, 'D'), (axf, 'E')]
    axn = fig.add_subplot(gs[2, 1:])
    axn.axis('off')
    head = {'FC': 'FC: SMT error rises with population variability;\nmost of that signal is shared with strength and other edge properties',
            'SC': 'SC: SMT error rises with population variability,\nbut almost all of it is shared with strength and other edge properties'}[target]
    axn.text(0, 0.95, head, fontsize='medium', fontweight='bold', va='top')
    edges = ('Held-out cortex-cortex edges (HCP)' if view == 'cortex' else
             'Held-out edges, cortex + subcortex + cerebellum (HCP; S-A axis computed on cortex, subcortex embedded on it)')
    axn.legend(handles=[mpl.patches.Patch(color=c, label=lab) for _, lab, c in COMM_E + [COMM_REST]], loc='upper left',
               bbox_to_anchor=(0, 0.72), ncol=3, fontsize=5.5, frameon=False, handlelength=1.2, columnspacing=1.0,
               title='E: segments of R²', title_fontsize=5.5, alignment='left')
    axn.text(0, 0.42, edges + '.\nError = |y − ŷ| after a 2-parameter recalibration on test edges.\n'
             'D: mean error per variability quintile (x = quintile median); 95% CIs from resampling test regions.\n'
             'E: R² of error. Variability alone explains the top bar; commonality analysis splits it into the part only variability\n'
             'explains and the parts it shares with strength' + (' (+ SC consensus)' if target == 'SC' else '') + ', the S-A axis (G1 mean, |ΔG1|), '
             'distance (+ interhemispheric) or several of these.\nShared variance cannot be assigned to either feature. Bottom bar: '
             'all features together; 95% CIs from resampling test regions.',
             fontsize='xx-small', va='top', linespacing=1.4)
    for ax, lab in letters:
        ax.text({'D': -0.12, 'E': -0.3}.get(lab, -0.2), 1.06, lab, transform=ax.transAxes, fontweight='bold', fontsize='large', va='bottom', ha='right')
    return fig


def regional(target, tag, SD, N, C, spin_idx, view):
    """Regional SMT error (held-out regions) and regional mean variability (all partners), parcellation order."""
    A = h1.load(tag, view)
    true_idx = np.load(CH4 / 'cache' / 'edges' / f'{tag}.npz', allow_pickle=True)['region_true_idx']
    E, _, _, _ = h1.where(A, true_idx, spin_idx)
    Vreg = regional_variability(SD)
    ax_csv = pd.read_csv(TAB / f'ch4_region_axes_{tag}.csv')
    G1 = np.full(456, np.nan)
    G1[true_idx] = ax_csv['fc_g1'].values
    rho, p = spin_corr(E[:400], Vreg[:400], spin_idx)
    rho_g, p_g = spin_corr(G1[:400], Vreg[:400], spin_idx)
    return E, Vreg, G1, (rho, p), (rho_g, p_g)


def spin_corr(a, b, spin_idx):
    ok = np.isfinite(a) & np.isfinite(b)
    rho = spearmanr(a[ok], b[ok])[0]
    null = []
    for s in spin_idx:
        x = a[s]
        m = np.isfinite(x) & np.isfinite(b)
        null.append(spearmanr(x[m], b[m])[0])
    null = np.array(null)
    return rho, (1 + np.sum(np.abs(null) >= abs(rho))) / (1 + len(null))


def fig_regional(target, tag, SD, N, C, spin_idx, view):
    E, Vreg, G1, (rho, p), (rho_g, p_g) = regional(target, tag, SD, N, C, spin_idx, view)
    fig = plt.figure(figsize=(7.2, 4.3))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.25, 1], height_ratios=[1, 1, 1], wspace=0.6, hspace=0.12)
    g, *sa = cortex_map('sa', G1=G1)
    brain_strip(fig.add_subplot(gs[0, 0]), g, *sa[:3], title='Sensorimotor–association axis (FC G1)', cbar_label=sa[3], name='sa')
    v, *vm = cortex_map('variability', SD=SD)
    brain_strip(fig.add_subplot(gs[1, 0]), v, *vm[:3], title='Regional mean population variability', cbar_label=vm[3],
                name=f'variability_{target}')
    e, *em = cortex_map('error', E=E)
    elo, ehi = em[1:3]
    brain_strip(fig.add_subplot(gs[2, 0]), e, *em[:3], title=f'SMT regional |error| (held-out regions, {SPLIT_LABEL[tag.split("_")[1]].lower()})',
                cbar_label=em[3], name=f'error_{tag}_{view}')
    ax = fig.add_subplot(gs[:, 1])
    test = np.isfinite(e)
    ax.scatter(g[~test], v[~test], s=4, color='0.75', lw=0, label='training regions')
    sz = 8 + 70 * (e[test] - np.nanmin(e)) / (np.nanmax(e) - np.nanmin(e))
    sc = ax.scatter(g[test], v[test], s=sz, c=e[test], cmap=ERR_CMAP, vmin=elo, vmax=ehi, edgecolor='k', lw=0.4, label='held-out regions')
    ax.set_xlabel('S-A axis (FC G1; association →)')
    ax.set_ylabel('Regional mean variability (SD)')
    ax.set_title(f'{target}, {SPLIT_LABEL[tag.split("_")[1]].lower()} ({h1.VIEW_LABEL[view]})', fontsize='medium')
    ps = lambda pv: rf'$p_{{\mathrm{{spin}}}}$ = {pv:.3f}'  # noqa: E731
    ax.text(0.03, 0.97, f'ρ(G1, variability) = {rho_g:.2f}, {ps(p_g)}\n'
            f'ρ(variability, SMT error) = {rho:.2f}, {ps(p)}\n400 cortical regions, 1,000 spins',
            transform=ax.transAxes, va='top', fontsize='x-small', linespacing=1.35,
            bbox=dict(facecolor='white', alpha=0.85, lw=0, pad=1.5))
    ax.set_ylim(top=ax.get_ylim()[1] + 0.2 * np.ptp(ax.get_ylim()))
    cax = ax.inset_axes([1.03, 0.2, 0.035, 0.45])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label('SMT |error|\n(size, colour)', fontsize='x-small')
    cb.ax.tick_params(labelsize='x-small', length=2)
    ax.legend(fontsize='x-small', loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, markerscale=0.8,
              handletextpad=0.3, columnspacing=1.0)
    return fig


def fig_controls(target, view):
    """SMT |error| vs variability within terciles of each confound (rows: splits; one y-range per row) and the SMT's
    error reduction over its spin null. The commonality partition lives in overview panel E."""
    splits = [s for s in runs.SPLITS if have_tables(runs.tag(target, s), view)]
    if not splits:
        return None
    strata = [('distance', 'Distance'), ('hierarchy |Δ|', 'S-A distance |ΔG1|'), ('strength |y|', 'Strength |y|')]
    fig, axes = plt.subplots(len(splits), 4, figsize=(7.2, 1.85 * len(splits) + 0.45), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1, 1, 1, 1.05]), constrained_layout=True)
    alphas = {'low': 0.3, 'mid': 0.6, 'high': 1.0}
    for r, split in enumerate(splits):
        B = tables(runs.tag(target, split), view)[0]
        row = axes[r, :3]
        for ax, (strat, lab) in zip(row, strata):
            for lev, al in alphas.items():
                d = B[(B.outcome == 'smt_true') & (B.stratum == strat) & (B.level == lev)].sort_values('q')
                ax.plot(d.q + 1, d['mean'], '-o', color=SMT, alpha=al, ms=2.2, lw=1.0)
            if r == 0:
                ax.set_title(f'Within {lab} terciles', fontsize='small')
        lo = min(a.get_ylim()[0] for a in row); hi = max(a.get_ylim()[1] for a in row)
        for k, ax in enumerate(row):
            ax.set_ylim(lo, hi)
            if k:
                ax.tick_params(labelleft=False)
        row[0].set_ylabel(f'{SPLIT_LABEL[split]}\nSMT |error|')
        ax = axes[r, 3]
        d = B[(B.outcome == 'gain_smt') & (B.stratum == 'all')].sort_values('q')
        ax.plot(d.q + 1, d['mean'], '-o', color=SMT, ms=2.5, lw=1.1)
        ax.fill_between(d.q + 1, d.lo, d.hi, color=SMT, alpha=0.15, lw=0)
        ax.axhline(0, color='0.4', lw=0.6, ls='--')
        ax.set_ylabel('|error| reduction\nvs spin null')
        if r == 0:
            ax.set_title('Gain over spin null', fontsize='small')
        for ax in axes[r]:
            ax.set_xticks(range(1, 6), ['low', '', '', '', 'high'])
            ax.set_xlabel('Variability quintile' if r == len(splits) - 1 else '', fontsize='small')
    fig.legend(handles=[Line2D([], [], color=SMT, alpha=al, marker='o', ms=2.5, lw=1.0, label=f'{lev} tercile')
                        for lev, al in alphas.items()], loc='outside upper center', ncol=3, fontsize='x-small')
    for ax, lab in zip(axes[0], 'ABCD'):
        ax.text(-0.08, 1.12, lab, transform=ax.transAxes, fontweight='bold', fontsize='large', va='bottom', ha='right')
    return fig


def gif_edges(target, Y, SD, N, C, out, bands=8):
    from PIL import Image
    frames = []
    edges = np.linspace(0.6, 1.0, bands + 1)
    for k in range(bands):
        fig = plt.figure(figsize=(4.2, 2.2))
        ax = fig.add_axes([0, 0, 1, 0.88])
        glass_edges(ax, Y, SD, N, C, top_edges(SD, 120, edges[k], edges[k + 1], seed=k), display_mode='xz')
        fig.suptitle(f'{target} variability percentile {int(edges[k] * 100)}–{int(edges[k + 1] * 100)} (120 edges)', fontsize=8)
        buf = io.BytesIO(); fig.savefig(buf, dpi=160, facecolor='white'); plt.close(fig); buf.seek(0)
        frames.append(Image.open(buf).convert('RGB'))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=900, loop=0)


def main(a):
    use_style('print')
    for v in h1.VIEWS:
        (OUT / v).mkdir(parents=True, exist_ok=True)
    L, N, C = region_info()
    spin_idx = h1.spins()
    for target in a.targets:
        Y, SD = population(target)
        v = regional_variability(SD)
        write_map(f'variability_{target}', v, VAR_CMAP, *np.nanquantile(v[:400], [0.02, 0.98]))  # limits: cortex
        write_map('networks', rgb=network_rgb())
        if a.maps_only:
            continue
        for view in a.views:
            f = fig_overview(target, Y, SD, N, C, view)
            f.savefig(OUT / view / f'ch4_h1_smt_overview_{target}_{view}.png', dpi=400, bbox_inches='tight'); plt.close(f)
            for split in runs.SPLITS:
                tag = runs.tag(target, split)
                if have_tables(tag, view):
                    f = fig_regional(target, tag, SD, N, C, spin_idx, view)
                    f.savefig(OUT / view / f'ch4_h1_smt_regional_{tag}_{view}.png', dpi=400, bbox_inches='tight'); plt.close(f)
            f = fig_controls(target, view)
            if f is not None:
                f.savefig(OUT / view / f'ch4_h1_smt_controls_{target}_{view}.png', dpi=300); plt.close(f)
        if not a.no_gif:
            gif_edges(target, Y, SD, N, C, OUT / f'ch4_h1_smt_variable_edges_{target}.gif')
        print(f'{target}: done', flush=True)
    print(f'wrote {OUT}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--targets', nargs='+', default=list(runs.TARGETS))
    p.add_argument('--no-gif', action='store_true')
    p.add_argument('--views', nargs='+', default=list(h1.VIEWS), choices=h1.VIEWS)
    p.add_argument('--maps-only', action='store_true', help='write cache/brain maps for render_brain.sh and stop')
    main(p.parse_args())
