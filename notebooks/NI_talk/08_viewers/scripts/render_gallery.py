"""On-brain renderer gallery (sandbox for the on-brain skill): the same parcel maps on every yabplot surface style.

Maps (Schaefer-400, S456 cortical order = yabplot 'schaefer400' via the atlas label_7network names):
  schaefer   Yeo-7 networks (categorical, house NET_COLORS); subcortex / cerebellum by structure group
  sa         Sydnor 2021 S-A axis rank (neuromaps sydnor2021, parcellated in Ch4 cache/sa_axis/); subcortex embedded on it
             as the FC-weighted mean rank of each region's top-10% cortical partners (as in h1_story_stats.sa_axis).
             The S-A gallery adds Sydnor's native vertex-wise map (figures/brain_renders/vertex/, render_pilots.py) as a column.
Variants: surface bmesh in {midthickness (gyrified), inflated, very_inflated} x boundary proc in {sharp, blur};
views left lateral + left medial; plus the subcortex view (render_brain.Brain: 4S meshes in a translucent hemisphere).

Writes figures/brain_renders/renders/<map>__<bmesh>__<proc>.png (one per variant, both views, no colourbar),
figures/brain_renders/renders/<map>__subcortex.png, and figures/brain_renders/gallery_<map>.png (all variants side by side).
Renders are skipped when they exist (--force to redo).

  bash notebooks/NI_talk/08_viewers/scripts/render_gallery.sh [--maps schaefer sa] [--force]
"""
import argparse
import os
import time
import sys
from pathlib import Path

os.environ.setdefault('PYVISTA_OFF_SCREEN', 'true')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap, LinearSegmentedColormap  # noqa: E402

CH8 = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[4]
CH4 = CH8.parent / '04_connection_embeddings'
sys.path.insert(0, str(CH4 / 'scripts'))
OUT = CH8 / 'figures' / 'brain_renders'
REND = OUT / 'renders'
ATLAS = REPO / 'data' / 'atlases' / 'atlas-4S456Parcels_dseg_reformatted.csv'

# house colours (h1_smt_figures.NET_COLORS / SUB_COLORS / SA_CMAP)
NET_COLORS = {'Vis': '#781286', 'SomMot': '#4682B4', 'DorsAttn': '#00760E', 'SalVentAttn': '#C43AFA', 'Limbic': '#DCF8A4',
              'Cont': '#E69422', 'Default': '#CD3E4E'}
SUB_COLORS = {'Basal ganglia / midbrain': '#8C6D46', 'Thalamus': '#2E8B8B', 'Hippocampus': '#D4A017', 'Amygdala': '#A0522D',
              'Cerebellum': '#4D4D4D'}
SA_CMAP = LinearSegmentedColormap.from_list('sa_yellow_purple', ['#E0A800', '#FFE98A', '#F2F0F7', '#9E9AC8', '#4A1486'])
BMESHES = [('midthickness', 'Gyrified (midthickness)'), ('inflated', 'Inflated'), ('very_inflated', 'Very inflated')]
PROCS = [('sharp', 'sharp boundaries'), ('blur', 'blurred boundaries')]
VIEWS = ['left_lateral', 'left_medial']


def atlas():
    A = pd.read_csv(ATLAS)
    return A, A.iloc[:400].label_7network.tolist()


def map_schaefer(A):
    """Network index per cortical parcel (categorical) + per-parcel RGB for all 456 (subcortex by structure group)."""
    nets = list(NET_COLORS)
    idx = np.array([nets.index(n) + 1 for n in A.network_label.iloc[:400]], float)  # 1..7: yabplot 'sharp' treats 0 as unlabelled
    group = np.where(A.structure == 'cortex', A.network_label,
                     np.select([A.atlas_name == 'ThalamusHCP', A.label.str.contains('Hippocampus'), A.label.str.contains('Amygdala'),
                                A.atlas_name == 'Cerebellum'], ['Thalamus', 'Hippocampus', 'Amygdala', 'Cerebellum'],
                               'Basal ganglia / midbrain'))
    rgb = np.array([matplotlib.colors.to_rgb({**NET_COLORS, **SUB_COLORS}[g]) for g in group])
    return dict(cortex=idx, cmap=ListedColormap([NET_COLORS[n] for n in nets], name='yeo7'), vminmax=[0.5, len(nets) + 0.5],
                rgb456=rgb, label='Yeo-7 network')


def map_sa(A):
    """Sydnor rank per cortical parcel; subcortex embedded by FC weighting (group FC from the Ch4 population cache)."""
    from scipy.stats import rankdata
    s = rankdata(pd.read_csv(CH4 / 'cache' / 'sa_axis' / 'sydnor2021_SAaxis_schaefer400.csv').sydnor_sa_rank.values)
    S = np.full(456, np.nan)
    S[:400] = s
    F = np.load(CH4 / 'cache' / 'pop_FC.npz')['y'].astype(float)
    for r in range(400, 456):
        w = F[r, :400].copy()
        w[w < max(np.quantile(w, 0.9), 0)] = 0
        S[r] = np.sum(w * s) / np.sum(w) if w.sum() > 0 else np.nan
    rgb = SA_CMAP(matplotlib.colors.Normalize(1, 400, clip=True)(np.nan_to_num(S, nan=200)))[:, :3]
    return dict(cortex=s, cmap=SA_CMAP, vminmax=[1, 400], rgb456=rgb, label='S-A rank (Sydnor 2021)')


def crop(img, pad=10):
    a = img[..., 3] if img.shape[-1] == 4 else (img[..., :3] < 0.99).any(-1)
    ys, xs = np.where(a > 0.02 if img.shape[-1] == 4 else a)
    return img[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]


def whiten(img):
    """Composite RGBA on white -> RGB, so yabplot (white bg) and PyVista (transparent) renders tile the same."""
    if img.shape[-1] == 3:
        return img
    a = img[..., 3:4]
    return img[..., :3] * a + (1 - a)


def render_cortex(name, m, bmesh, proc, force):
    import yabplot as yab
    f = REND / f'{name}__{bmesh}__{proc}.png'
    if f.exists() and not force:
        return f
    names = atlas()[1]
    data = {n: v for n, v in zip(names, m['cortex'])}
    fig, ax = plt.subplots(figsize=(8, 3.2))
    yab.plot_cortical(data=data, atlas='schaefer400', views=VIEWS, layout=(1, 2), bmesh=bmesh, proc_vertices=proc,
                      cmap=m['cmap'], vminmax=m['vminmax'], nan_color=(0.85, 0.85, 0.85), zoom=1.3, ax=ax,
                      display_type='matplotlib')
    img = np.asarray(ax.images[0].get_array())  # the raw 3D screenshot (yabplot's colourbar axes are dropped)
    plt.close(fig)
    plt.imsave(f, crop(img))
    return f


def render_subcortex(name, m, force):
    f = REND / f'{name}__subcortex.png'
    if f.exists() and not force:
        return f
    from render_brain import Brain
    img = Brain().render(np.asarray(m['rgb456'], float), 'subcortex')  # (456, 3) rgb -> fixed per-parcel colours
    plt.imsave(f, crop(img))
    return f


VERTEX = OUT / 'vertex'  # native vertex-wise renders (render_pilots.py --pilots vertex): S-A only


def gallery(name, m, files, sub):
    cols = list(PROCS)
    if name == 'sa' and all((VERTEX / f'sa_vertex_{b}.png').exists() for b, _ in BMESHES):
        cols.append(('vertex', 'vertex-wise (native fsLR 32k)'))
        for b, _ in BMESHES:
            files[(b, 'vertex')] = VERTEX / f'sa_vertex_{b}.png'
    imgs = {k: crop(whiten(plt.imread(v))) for k, v in files.items()}
    fig = plt.figure(figsize=(6.4 * len(cols) + 3.5, 2.15 * len(BMESHES) + 0.8), facecolor='white')
    gs = fig.add_gridspec(len(BMESHES), len(cols) + 1, width_ratios=[1] * len(cols) + [0.55], hspace=0.12, wspace=0.04)
    for r, (b, blab) in enumerate(BMESHES):
        for c, (p, plab) in enumerate(cols):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(imgs[(b, p)])
            ax.axis('off')
            if r == 0:
                ax.set_title(plab, fontsize=13, fontweight='bold', pad=8)
            if c == 0:
                ax.text(-0.02, 0.5, blab, transform=ax.transAxes, rotation=90, ha='right', va='center', fontsize=12)
    ax = fig.add_subplot(gs[:, -1])
    if sub is not None:
        ax.imshow(crop(whiten(plt.imread(sub))))
        ax.set_title('Subcortex + cerebellum', fontsize=13, fontweight='bold', pad=8)
    ax.axis('off')
    cax = fig.add_axes([0.36, 0.035, 0.28, 0.018])
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(*m['vminmax']), cmap=m['cmap'])
    cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
    if name == 'schaefer':
        cb.set_ticks(range(1, len(NET_COLORS) + 1), labels=list(NET_COLORS), fontsize=9, rotation=30, ha='right')
    else:
        cb.set_ticks(m['vminmax'], labels=['sensorimotor', 'association'], fontsize=10)
    cb.set_label(m['label'], fontsize=11)
    out = OUT / f'gallery_{name}.png'
    fig.savefig(out, dpi=250, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'wrote {out.relative_to(CH8)}', flush=True)


TIMES = []


def timed(step, fn, *args, **kw):
    t = time.perf_counter()
    out = fn(*args, **kw)
    TIMES.append(dict(step=step, seconds=round(time.perf_counter() - t, 3)))
    print(f'  {step}: {TIMES[-1]["seconds"]:.2f} s', flush=True)
    return out


def main(a):
    REND.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    timed('import yabplot + pyvista', lambda: (__import__('yabplot'), __import__('pyvista')))
    A, _ = atlas()
    for name in a.maps:
        m = timed(f'{name}: build map', {'schaefer': map_schaefer, 'sa': map_sa}[name], A)
        files = {}
        for b, _ in BMESHES:
            for p, _ in PROCS:
                files[(b, p)] = timed(f'{name}: cortex {b} / {p} (2 views)', render_cortex, name, m, b, p, a.force)
        try:
            sub = timed(f'{name}: subcortex (incl. Brain init)', render_subcortex, name, m, a.force)
        except Exception as e:  # noqa: BLE001
            print(f'{name}: subcortex skipped ({e})', flush=True)
            sub = None
        timed(f'{name}: compose gallery', gallery, name, m, files, sub)
    TIMES.append(dict(step='total (script, after interpreter start)', seconds=round(time.perf_counter() - t0, 3)))
    pd.DataFrame(TIMES).to_csv(OUT / 'timings.csv', index=False)
    print(f'wrote {(OUT / "timings.csv").relative_to(CH8)}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--maps', nargs='+', default=['schaefer', 'sa'], choices=['schaefer', 'sa'])
    ap.add_argument('--force', action='store_true')
    main(ap.parse_args())
