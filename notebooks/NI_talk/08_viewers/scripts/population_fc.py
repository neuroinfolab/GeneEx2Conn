"""Population-average FC matrices for HCP-YA and UK Biobank (S456, network order), per BRAIN_RENDERS.md.

  per cohort  Schaefer-400 Yeo-7 networks on the inflated fsLR surface (yabplot, sharp parcels): left lateral, left medial
              and superior views stacked vertically, spanning exactly the matrix height | population FC (diagonal blocks
              outline the within-network connections; Yeo colour strip with network names on top) | colourbar -0.8 to 0.8
  cohorts     UK Biobank and HCP-YA side by side on one scale, edge-wise correlation between them written between

Data: data/UKBB/UKBB_S456_FC_mu.csv, data/HCP1200/HCP1200_S456_FC_mu.csv (what load_connectome reads; diagonal set to 0).
Outputs: figures/intro_fc/<HCP|UKBB>/matrix_views/population_fc_mean.png, figures/intro_fc/cohorts_fc.png
(400 dpi). Brain tiles are cached in cache/population_fc/.

  bash notebooks/NI_talk/08_viewers/scripts/population_fc.sh [--force-brain]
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
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

CH8 = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[4]
FIG = CH8 / 'figures' / 'intro_fc'
CACHE = CH8 / 'cache' / 'population_fc'
ATLAS = REPO / 'data' / 'atlases' / 'atlas-4S456Parcels_dseg_reformatted.csv'
COHORTS = {'UKBB': dict(name='UK Biobank', n=1814, age=63, file=REPO / 'data' / 'UKBB' / 'UKBB_S456_FC_mu.csv', header=0),
           'HCP': dict(name='HCP-YA', n=1090, age=29, file=REPO / 'data' / 'HCP1200' / 'HCP1200_S456_FC_mu.csv', header=None)}
# BRAIN_RENDERS.md house colours
NET_COLORS = {'Vis': '#781286', 'SomMot': '#4682B4', 'DorsAttn': '#00760E', 'SalVentAttn': '#C43AFA', 'Limbic': '#DCF8A4',
              'Cont': '#E69422', 'Default': '#CD3E4E', 'Subcortical': '#8C8C8C', 'Cerebellum': '#3D3D3D'}
NET_SHORT = {'Vis': 'Vis', 'SomMot': 'SomMot', 'DorsAttn': 'DAN', 'SalVentAttn': 'SAL', 'Limbic': 'Lim', 'Cont': 'Cont',
             'Default': 'DMN', 'Subcortical': 'Sub', 'Cerebellum': 'Cb'}
FC_CMAP, FC_LIM = 'RdBu_r', 0.8
COHORT_FS = 23  # cohort titles
VIEWS = ['left_lateral', 'left_medial', 'superior']
RC = {'font.family': 'Nimbus Sans',  # Helvetica metric clone (Arial / Helvetica are not installed; DejaVu was the silent fallback)
      'font.size': 13, 'axes.titlesize': 17, 'axes.labelsize': 13, 'xtick.labelsize': 12, 'ytick.labelsize': 12,
      'axes.linewidth': 0.8, 'savefig.dpi': 400}
DATA = Path('/scratch/asr655/neuroinformatics/GeneEx2Conn_data')
TIMES = []


def timed(step, fn, *a, **k):
    t = time.perf_counter()
    out = fn(*a, **k)
    TIMES.append((step, time.perf_counter() - t))
    print(f'  {step}: {TIMES[-1][1]:.2f} s', flush=True)
    return out


# ------------------------------------------------------------------------------------------------- data
def networks():
    A = pd.read_csv(ATLAS)
    net = np.where(A.structure == 'cortex', A.network_label, np.where(A.atlas_name == 'Cerebellum', 'Cerebellum', 'Subcortical'))
    order = np.lexsort((np.arange(len(net)), [list(NET_COLORS).index(n) for n in net]))
    return A, np.asarray(net), order


def population(k):
    c = COHORTS[k]
    M = np.array(pd.read_csv(c['file'], header=c['header']), float) if c['header'] == 0 else np.loadtxt(c['file'], delimiter=',')
    assert M.shape == (456, 456), M.shape
    np.fill_diagonal(M, 0)
    return M


def demographics():
    """Measured n, age and sex of the subjects behind each population FC (cached in cache/population_fc/demographics.json).
    HCP-YA: individual FC subjects (HCP1200_fMRI/npy/subject_ids.npy), age from the restricted table, sex from the
    unrestricted one. UK Biobank: the individual FC subjects (Penn_UKBB_data/npy/S456/subject_ids.npy) matched to the Penn demographics (MRID prefix)."""
    import json
    f = CACHE / 'demographics.json'
    if f.exists():
        return json.loads(f.read_text())
    out = {}
    ids = np.load(DATA / 'HCP1200' / 'HCP1200_fMRI' / 'npy' / 'subject_ids.npy', allow_pickle=True).astype(str)
    U = pd.read_csv(DATA / 'HCP1200' / 'HCP1200_UNRESTRICTED.csv', usecols=['Subject', 'Gender']).astype({'Subject': str})
    R = pd.read_csv(DATA / 'HCP1200' / 'HCP1200_RESTRICTED.csv', usecols=['Subject', 'Age_in_Yrs']).astype({'Subject': str})
    d = pd.DataFrame({'Subject': [i.replace('sub-', '') for i in ids]}).merge(U, on='Subject').merge(R, on='Subject')
    out['HCP'] = dict(n=len(ids), matched=len(d), age_mean=d.Age_in_Yrs.mean(), age_sd=d.Age_in_Yrs.std(),
                      age_min=int(d.Age_in_Yrs.min()), age_max=int(d.Age_in_Yrs.max()), female=100 * (d.Gender == 'F').mean())
    sub = np.load(DATA / 'Penn_UKBB_data' / 'npy' / 'S456' / 'subject_ids.npy', allow_pickle=True).astype(str).tolist()  # 1,814 FC subjects
    D = pd.read_csv(DATA / 'Penn_UKBB_data' / 'metadata' / 'UKBB_MasterList_DemogInfo_part.csv')
    D['id'] = D.MRID.str.split('_').str[0]
    d = D[D.id.isin(sub)].drop_duplicates('id')
    out['UKBB'] = dict(n=len(sub), matched=len(d), age_mean=d.Age.mean(), age_sd=d.Age.std(), age_min=int(np.floor(d.Age.min())),
                       age_max=int(np.ceil(d.Age.max())), female=100 * d.IsF.mean())
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    return out


def subject_demographics(k):
    """Per-subject (age in years, 'female'/'male'/'') in the order of the individual FC arrays (npy subject_ids); same
    sources as demographics(). Unmatched subjects get age NaN and ''."""
    if k == 'HCP':
        ids = [i.replace('sub-', '') for i in np.load(DATA / 'HCP1200' / 'HCP1200_fMRI' / 'npy' / 'subject_ids.npy', allow_pickle=True).astype(str)]
        U = pd.read_csv(DATA / 'HCP1200' / 'HCP1200_UNRESTRICTED.csv', usecols=['Subject', 'Gender']).astype({'Subject': str})
        R = pd.read_csv(DATA / 'HCP1200' / 'HCP1200_RESTRICTED.csv', usecols=['Subject', 'Age_in_Yrs']).astype({'Subject': str})
        d = pd.DataFrame({'Subject': ids}).merge(U, on='Subject', how='left').merge(R, on='Subject', how='left')
        return d.Age_in_Yrs.to_numpy(float), d.Gender.map({'F': 'female', 'M': 'male'}).fillna('').to_numpy()
    ids = np.load(DATA / 'Penn_UKBB_data' / 'npy' / 'S456' / 'subject_ids.npy', allow_pickle=True).astype(str).tolist()
    D = pd.read_csv(DATA / 'Penn_UKBB_data' / 'metadata' / 'UKBB_MasterList_DemogInfo_part.csv')
    D['id'] = D.MRID.str.split('_').str[0]
    d = pd.DataFrame({'id': ids}).merge(D.drop_duplicates('id')[['id', 'Age', 'IsF']], on='id', how='left')
    return d.Age.to_numpy(float), d.IsF.map({1: 'female', 0: 'male', True: 'female', False: 'male'}).fillna('').to_numpy()


def sex_counts(d):
    f = round(d['female'] / 100 * d['matched'])
    return f, d['matched'] - f


def demo_line(d):
    f, m = sex_counts(d)
    return (f'n = {d["n"]:,} ({f:,} F / {m:,} M) · age {d["age_mean"]:.0f} ± {d["age_sd"]:.0f}, range {d["age_min"]}–'
            f'{d["age_max"]}')


# ------------------------------------------------------------------------------------------------- brain
def brain_tiles(A, force):
    """Yeo-7 networks on the inflated surface, one RGBA tile per view (cached)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    files = {v: CACHE / f'networks_inflated_{v}.png' for v in VIEWS}
    if all(f.exists() for f in files.values()) and not force:
        out = {}
        for v, f in files.items():
            img = plt.imread(f)
            if img.shape[1] > 900:  # old full-size cache: shrink once and rewrite
                img = shrink(img)
                plt.imsave(f, img)
            out[v] = img
        return out
    import yabplot as yab
    nets = list(NET_COLORS)[:7]
    data = {n: nets.index(net) + 1 for n, net in zip(A.label_7network.iloc[:400], A.network_label.iloc[:400])}  # 1..7
    cmap = ListedColormap([NET_COLORS[n] for n in nets])
    out = {}
    for v in VIEWS:
        fig, ax = plt.subplots(figsize=(4, 4))
        yab.plot_cortical(data=data, atlas='schaefer400', views=[v], layout=(1, 1), bmesh='inflated', proc_vertices='sharp',
                          cmap=cmap, vminmax=[0.5, 7.5], nan_color=(0.85, 0.85, 0.85), zoom=1.25, ax=ax, display_type='matplotlib')
        img = np.asarray(ax.images[0].get_array())
        plt.close(fig)
        img = img.astype(float) / 255 if img.dtype == np.uint8 else img.astype(float)
        if img.shape[-1] == 3:
            img = np.dstack([img, (img < 0.985).any(-1).astype(float)])
        ys, xs = np.where(img[..., 3] > 0.02)
        img = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        img = shrink(img)
        plt.imsave(files[v], img)
        out[v] = img
    return out


def shrink(img, width=900):
    """Downsample a tile to `width` px (yabplot screenshots at 5x; full size makes drawing / saving ~10x slower)."""
    if img.shape[1] <= width:
        return img
    from PIL import Image
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    im = im.resize((width, round(img.shape[0] * width / img.shape[1])), Image.LANCZOS)
    return np.asarray(im, float) / 255


# ------------------------------------------------------------------------------------------------- panels
def draw_matrix(ax, M, net, order, top_labels=True):
    Mo = M[np.ix_(order, order)]
    no = net[order]
    im = ax.imshow(Mo, cmap=FC_CMAP, vmin=-FC_LIM, vmax=FC_LIM, interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(1.6); s.set_color('k')
    # within-network blocks on the diagonal
    edges = np.flatnonzero(np.r_[True, no[1:] != no[:-1], True])
    blocks = [(no[a], a, b) for a, b in zip(edges[:-1], edges[1:])]
    for n, a, b in blocks:
        ax.add_patch(Rectangle((a - 0.5, a - 0.5), b - a, b - a, fill=False, lw=1.6, ec='k', zorder=3))
    # Yeo colour strip on top, names above
    strip = ax.inset_axes([0, 1.012, 1, 0.032], transform=ax.transAxes)
    for n, a, b in blocks:
        strip.add_patch(Rectangle((a - 0.5, 0), b - a, 1, color=NET_COLORS[n], lw=0))
        if top_labels and b - a >= 15:  # tiny blocks (cerebellum, 10 parcels) keep their colour only
            strip.text((a + b - 1) / 2, 1.35, NET_SHORT[n], ha='center', va='bottom', fontsize=11)
    strip.set_xlim(-0.5, len(no) - 0.5); strip.set_ylim(0, 1)
    strip.axis('off')
    return im


def colorbar(fig, ax, im):
    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + 0.015, pos.y0 + 0.2 * pos.height, 0.013, 0.6 * pos.height])
    cb = fig.colorbar(im, cax=cax, ticks=[-FC_LIM, -0.4, 0, 0.4, FC_LIM])
    cb.ax.tick_params(length=3, width=0.8, labelsize=12)
    cb.outline.set_linewidth(0.8)
    cb.set_label('Functional connectivity (r)', fontsize=13, labelpad=8)


def fig_cohort(k, M, net, order, tiles):
    c = COHORTS[k]
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(8.6, 6.0), facecolor='white')
        demo = demographics()
        # matrix: square, fixed position; brain column spans exactly its height
        W, H = 8.6, 6.0
        my, mh = 0.09, 0.74
        mw = mh * H / W
        # brain views at one physical scale: lateral / medial width = superior height = the brain's A-P length (L, inches)
        hw = {v: tiles[v].shape[0] / tiles[v].shape[1] for v in VIEWS}  # tile height / width
        gap = 0.1  # inches between views
        L = (mh * H - gap * (len(VIEWS) - 1)) / (hw['left_lateral'] + hw['left_medial'] + 1.0)
        size = {v: (L, L * hw[v]) if v != 'superior' else (L / hw[v], L) for v in VIEWS}  # (w, h) inches
        bw_fig = L / W
        mx = 0.03 + bw_fig + 0.05
        ax = fig.add_axes([mx, my, mw, mh])
        im = draw_matrix(ax, M, net, order)
        ax.set_title(f'{c["name"]} population FC', fontweight='bold', fontsize=COHORT_FS, pad=40)
        ax.text(0.5, -0.03, demo_line(demo[k]), transform=ax.transAxes, ha='center', va='top',
                fontsize=12, color='0.3')
        colorbar(fig, ax, im)
        y = my + mh
        for v in VIEWS:
            w, h = size[v]
            y -= h / H
            bx = fig.add_axes([0.03 + (bw_fig - w / W) / 2, y, w / W, h / H])
            bx.imshow(tiles[v]); bx.axis('off')
            y -= gap / H
        fig.text(0.03 + bw_fig / 2, my + mh + 0.05, 'Schaefer-400\nYeo-7 networks', ha='center', va='bottom', fontsize=13,
                 fontweight='bold', linespacing=1.2)
    return fig


def fig_cohorts(mats, net, order):
    iu = np.triu_indices(456, 1)
    a, b = mats['UKBB'][iu], mats['HCP'][iu]
    ok = np.isfinite(a) & np.isfinite(b)
    r = np.corrcoef(a[ok], b[ok])[0, 1]
    demo = demographics()
    with plt.rc_context(RC):
        W, H = 12.4, 6.2
        fig = plt.figure(figsize=(W, H), facecolor='white')
        my, mh = 0.13, 0.70
        mw = mh * H / W
        xs = [0.03, 0.03 + mw + 0.17]
        for x, k in zip(xs, ['HCP', 'UKBB']):
            c = COHORTS[k]
            ax = fig.add_axes([x, my, mw, mh])
            im = draw_matrix(ax, mats[k], net, order)
            ax.set_title(c['name'], fontweight='bold', fontsize=COHORT_FS, pad=40)
            d = demo[k]
            f_, m_ = sex_counts(d)
            ax.text(0.5, -0.035, f'n = {d["n"]:,}  ·  {f_:,} female / {m_:,} male ({d["female"]:.0f}% female)',
                    transform=ax.transAxes, ha='center', va='top',
                    fontsize=13, color='0.2')
            ax.text(0.5, -0.11, f'age {d["age_mean"]:.0f} ± {d["age_sd"]:.0f} years (range {d["age_min"]}–{d["age_max"]})',
                    transform=ax.transAxes, ha='center', va='top', fontsize=13, color='0.2')
        x0, x1 = xs[0] + mw + 0.012, xs[1] - 0.012
        mid, yc = (x0 + x1) / 2, my + mh / 2
        fig.add_artist(matplotlib.patches.FancyArrowPatch((x0, yc), (x1, yc), transform=fig.transFigure, arrowstyle='<|-|>',
                                                          mutation_scale=26, color='0.25', lw=2.4, shrinkA=0, shrinkB=0))
        fig.text(mid, yc + 0.03, f'r = {r:.2f}', ha='center', va='bottom', fontsize=24, fontweight='bold')
        fig.text(mid, yc - 0.03, 'edge-wise\ncorrelation', ha='center', va='top', fontsize=13, color='0.3', linespacing=1.2)
        colorbar(fig, ax, im)
    return fig, r


def main(a):
    t0 = time.perf_counter()
    A, net, order = networks()
    mats = timed('load population FC (UKBB, HCP)', lambda: {k: population(k) for k in COHORTS})
    tiles = timed('brain tiles (yabplot inflated, 3 views)', brain_tiles, A, a.force_brain)
    # per-cohort population_fc_mean.png now comes from cohort_panels.py (matched to the subject GIF)
    # cohorts_fc.png (cross-cohort) now comes from cohort_panels.py (matched to cohorts_fc_subjects.gif)
    print(f'  total: {time.perf_counter() - t0:.2f} s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--force-brain', action='store_true', help='re-render the brain tiles')
    main(ap.parse_args())
