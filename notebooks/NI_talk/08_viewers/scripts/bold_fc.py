"""Resting-state BOLD -> functional connectivity: two slide GIFs (one HCP-YA participant, sliding-window correlation).

  expected    'Functional connectivity follows space and networks': A, B two close left visual parcels (correlated);
              C a far right prefrontal control parcel with population FC near 0 (uncorrelated)
  unexpected  'Connections that proximity cannot explain': A left dorsal attention PrCv_2 with B the adjacent left
              somatomotor 14 (close but uncorrelated) and C the far dorsal attention parcel most correlated with A

Each frame: left and right lateral views (mid-inflated fsLR, crisp Schaefer-400 parcels in their Yeo colours, others
slightly faded, selected parcels saturated with a black outline and letter badges) | the two BOLD trace pairs with the
current 60 s window and its correlation | population FC vs distance with the Ch1 decay fit and both pairs marked.
Parcels are chosen automatically (population FC, residuals from the Ch1 decay fit, lateral visibility). The participant
(same for both forms) is the one whose individual rsFC correlates most with the population average; the pairs' r in
that participant is reported but never used for choosing. Selections are cached in cache/bold_fc/.

Outputs: figures/intro_fc/HCP/BOLD_views/bold_fc_<form>.gif (+ _still.png). Runs in vformer_env:

  bash notebooks/NI_talk/08_viewers/scripts/bold_fc.sh [--forms expected unexpected] [--force-select]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault('PYVISTA_OFF_SCREEN', 'true')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

CH8 = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[4]
CH4 = CH8.parent / '04_connection_embeddings'
sys.path.insert(0, str(CH4 / 'scripts'))
OUT = CH8 / 'figures' / 'intro_fc' / 'HCP' / 'BOLD_views'
CACHE = CH8 / 'cache' / 'bold_fc'
DECAY_TABLE = CH8.parent / '01_distance_trends' / 'tables' / 'decay_params.csv'
POP_CSV = REPO / 'data' / 'HCP1200' / 'HCP1200_S456_FC_mu.csv'  # the population average shown in the matrix views
ATLAS = REPO / 'data' / 'atlases' / 'atlas-4S456Parcels_dseg_reformatted.csv'
DATA = Path('/scratch/asr655/neuroinformatics/GeneEx2Conn_data/HCP1200/HCP1200_fMRI')
TS = str(DATA / 'xcpd-0-9-1' / 'sub-{s}' / 'func' / 'sub-{s}_task-rest_dir-LR_run-1_space-fsLR_seg-4S456Parcels_stat-mean_timeseries.tsv')
TR = 0.72
NET_COLORS = {'Vis': '#781286', 'SomMot': '#4682B4', 'DorsAttn': '#00760E', 'SalVentAttn': '#C43AFA', 'Limbic': '#DCF8A4',
              'Cont': '#E69422', 'Default': '#CD3E4E'}
NET_NAME = dict(Vis='visual', SomMot='somatomotor', DorsAttn='dorsal attention', SalVentAttn='salience', Limbic='limbic',
                Cont='control', Default='default mode')
# legend matches the matrix-view network strip (population_fc.NET_COLORS), so the brains relate to the connectomes
LEGEND_COLORS = dict(NET_COLORS, Subcortical='#8C8C8C', Cerebellum='#3D3D3D')
LEGEND_NAME = {**{k: v.capitalize() for k, v in NET_NAME.items()}, 'Subcortical': 'Subcortex', 'Cerebellum': 'Cerebellum'}
ROI = {'A': '#111111', 'B': '#1F77B4', 'C': '#D62728'}  # trace / badge colours (off the Yeo palette)
FORMS = {
    'expected': dict(title='Functional connectivity follows space and networks',
                     pairs=[('B', 'Close and correlated'), ('C', 'Far and uncorrelated')]),
    'unexpected': dict(title='Connections that proximity cannot explain',
                       pairs=[('B', 'Close but uncorrelated'), ('C', 'Far but correlated')]),
}
FS = dict(title=30, sub=17, panel=21, info=16, label=17, tick=15, r=19, net=16)
TIMES = []


def timed(step, fn, *a, **k):
    t = time.perf_counter()
    out = fn(*a, **k)
    TIMES.append((step, time.perf_counter() - t))
    print(f'  {step}: {TIMES[-1][1]:.2f} s', flush=True)
    return out


# ------------------------------------------------------------------------------------------------- data
def atlas():
    A = pd.read_csv(ATLAS)
    C = A[['mni_x', 'mni_y', 'mni_z']].to_numpy(float)
    return A, C, np.linalg.norm(C[:, None] - C[None], axis=-1)


def decay(d, lam, inf):
    """Ch1 'exp' form: inf + (1 - inf) exp(-d / lam), value 1 at d = 0."""
    return inf + (1 - inf) * np.exp(-d / lam)


def load_decay():
    """The Ch1 population FC decay (HCP, cortex, all pairs, fit to 2.5 mm bin means; 01_distance_trends/fit_decay.py)."""
    t = pd.read_csv(DECAY_TABLE)
    r = t[(t.modality == 'FC') & (t['mask'] == 'full') & (t.regions == 'cortex') & (t.fit == 'global_exp')].iloc[0]
    return float(r.SA_lambda), float(r.SA_inf)


def representative_subject(P):
    """The HCP-YA participant whose individual rsFC (HCP1200_fMRI/npy) correlates most with the population average P
    across all S456 edges, among those with the rest LR run-1 time series. Cached."""
    f = CACHE / 'representative_subject.json'
    if f.exists():
        return json.loads(f.read_text())
    d = DATA / 'npy'
    X = np.load(d / 'connectomes_upper.npy', mmap_mode='r')
    Mk = np.load(d / 'masks.npy', mmap_mode='r')
    ids = [str(s).replace('sub-', '') for s in np.load(d / 'subject_ids.npy', allow_pickle=True)]
    tri = np.load(d / 'upper_triangle_index_map.npy', allow_pickle=True).item()
    pairs = np.array(list(tri.keys())); cols = np.array(list(tri.values()))
    pv = P[pairs[:, 0], pairs[:, 1]].astype(np.float64)
    rs = np.full(len(ids), np.nan)
    for s0 in range(0, len(ids), 100):
        V = np.asarray(X[s0:s0 + 100], np.float64)[:, cols]
        ok = np.asarray(Mk[s0:s0 + 100], bool)[:, cols] & np.isfinite(V) & np.isfinite(pv)
        for j in range(len(V)):
            rs[s0 + j] = np.corrcoef(V[j][ok[j]], pv[ok[j]])[0, 1]
    for i in np.argsort(-np.nan_to_num(rs, nan=-9)):
        if os.path.exists(TS.format(s=ids[i])):
            out = dict(subject=ids[i], r_population=float(rs[i]), rank=int((rs > rs[i]).sum()) + 1,
                       n=int(np.isfinite(rs).sum()), r_median=float(np.nanmedian(rs)))
            break
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    return out


def lateral_visibility(brain):
    """Per cortical parcel: share of its inflated-surface vertices facing the lateral camera of its hemisphere."""
    vis = np.zeros(400)
    for h in 'LR':
        v, f = brain.hemi[h]
        m = brain.pv.PolyData(v, f).compute_normals(point_normals=True, cell_normals=False, auto_orient_normals=True)
        nx = np.asarray(m.point_normals)[:, 0]
        face = -nx if h == 'L' else nx
        vi = brain.vert_idx[:brain.n_lh] if h == 'L' else brain.vert_idx[brain.n_lh:]
        for k in np.unique(vi[(vi >= 0) & (vi < 400)]):
            vis[k] = np.mean(face[vi == k] > 0.25)
    return vis


def select(form, F, D, A, vis, par):
    """Anchor A and partners B, C for one form (cortex, lateral-visible parcels only; rules set with the user 2026-11-27).

    expected    A, B: two left visual parcels, < 25 mm apart, most correlated pair.
                C: right lateral/ventral/medial-posterior PFC control parcel, > 80 mm from A, population FC closest to 0.
    unexpected  A: left dorsal attention PrCv_2, B: left somatomotor 14 (close but uncorrelated: adjacent parcels of
                different functional systems). C: the distant (> 90 mm) posterior dorsal attention parcel
                correlated with A (population FC >= 0.30) that lies closest to the visual system.
    """
    lab = A.label_7network.str.replace('7Networks_', '').to_numpy()
    net = A.network_label.to_numpy()
    idx = np.arange(456)
    ok = np.zeros(456, bool)
    ok[:400] = vis > 0.6
    res = F - decay(D, *par)
    if form == 'expected':
        vis_l = ok & np.char.startswith(lab.astype(str), 'LH_Vis_')
        pfc_r = ok & np.char.startswith(lab.astype(str), 'RH_Cont_PFC')
        best = None
        for a in np.flatnonzero(vis_l):
            cb = np.flatnonzero(vis_l & (D[a] < 25) & (idx != a))
            cc = np.flatnonzero(pfc_r & (D[a] > 80))
            if not len(cb) or not len(cc):
                continue
            b, c = cb[np.argmax(F[a, cb])], cc[np.argmin(np.abs(F[a, cc]))]
            score = F[a, b] - abs(F[a, c])
            if best is None or score > best[0]:
                best = (score, int(a), int(b), int(c))
    else:
        a = int(np.flatnonzero(lab == 'LH_DorsAttn_PrCv_2')[0]); b = int(np.flatnonzero(lab == 'LH_SomMot_14')[0])
        cc = np.flatnonzero(ok & (np.char.find(lab.astype(str), 'DorsAttn_Post') >= 0) & (D[a] > 90) & (F[a] >= 0.3))
        vis_r = np.flatnonzero(np.char.startswith(lab.astype(str), 'RH_Vis_') | np.char.startswith(lab.astype(str), 'LH_Vis_'))
        near_vis = np.array([D[i, vis_r].min() + D[i, vis_r].mean() for i in cc])  # close to the visual system
        c = int(cc[np.argmin(near_vis)])
        best = (float(res[a, c] - res[a, b]), a, b, c)
    return dict(zip(('score', 'A', 'B', 'C'), best), rule='2026-11-27d')


def load_ts(s):
    return pd.read_csv(TS.format(s=s), sep='\t').to_numpy(float)


def subject_r(sel, s):
    """Whole-run r(A,B), r(A,C) of participant s (reported, not used for choosing)."""
    r = np.corrcoef(load_ts(s)[:, [sel['A'], sel['B'], sel['C']]].T)
    return dict(subject=s, r_AB=float(r[0, 1]), r_AC=float(r[0, 2]))


def selection(form, F, D, A, brain, par, subj, force):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f'selection_{form}.json'
    if f.exists() and not force:
        sel = json.loads(f.read_text())
        if sel.get('subject') == subj['subject'] and sel.get('decay') == list(par) and sel.get('rule') == '2026-11-27d':
            return sel
    vis = lateral_visibility(brain)
    sel = select(form, F, D, A, vis, par)
    sel.update(subject_r(sel, subj['subject']), decay=list(par))
    for k in 'ABC':
        i = sel[k]
        sel[f'{k}_label'] = str(A.label_7network.iloc[i]); sel[f'{k}_net'] = str(A.network_label.iloc[i])
    for k in 'BC':
        sel[f'fc_A{k}'] = float(F[sel['A'], sel[k]]); sel[f'd_A{k}'] = float(D[sel['A'], sel[k]])
        sel[f'res_A{k}'] = float(F[sel['A'], sel[k]] - decay(D[sel['A'], sel[k]], *par))
    f.write_text(json.dumps(sel, indent=1))
    return sel


# ------------------------------------------------------------------------------------------------- brain
def parcel_name(label, net):
    side = 'Left' if '_LH_' in label or label.startswith('LH') else 'Right'
    return f'{side} {NET_NAME.get(net, net)}'


def render_brain(brain, sel, A, view, window=1300):
    """Mid-inflated hemisphere: crisp per-face Yeo colours (non-selected parcels lightly faded), selected parcels saturated
    with a black outline. Returns (RGBA image cropped, {letter: (x, y) pixel of the parcel's visible centre}); the letter
    badges are drawn beside the parcel in matplotlib, not on the surface."""
    pv = brain.pv
    h = 'L' if view == 'left_lateral' else 'R'
    v, f = brain.hemi[h]
    vi = brain.vert_idx[:brain.n_lh] if h == 'L' else brain.vert_idx[brain.n_lh:]
    base = np.array([matplotlib.colors.to_rgb(NET_COLORS.get(n, '#BBBBBB')) for n in A.network_label.iloc[:400]])
    chosen = {sel[k]: k for k in 'ABC'}
    col = 0.8 * base + 0.2  # other parcels only lightly faded; selected parcels keep their full Yeo colour
    for i in chosen:
        col[i] = base[i]
    faces = np.asarray(f).reshape(-1, 4)[:, 1:]
    fi = vi[faces[:, 0]]  # per-face parcel (no colour interpolation across boundaries -> crisp edges)
    rgb = np.where(((fi >= 0) & (fi < 400))[:, None], col[np.clip(fi, 0, 399)], 0.85)
    m = pv.PolyData(v, f)
    m.cell_data['c'] = (rgb * 255).astype(np.uint8)
    p = pv.Plotter(off_screen=True, window_size=[window, window])
    p.set_background('white')
    p.add_mesh(m, scalars='c', rgb=True, preference='cell', smooth_shading=True, ambient=0.3, diffuse=0.75, specular=0.08)
    marks = {}
    for i, k in chosen.items():
        inside = vi == i
        if not inside.any():
            continue
        # boundary: triangle edges with exactly one end inside the parcel -> segment between the two edge midpoints
        e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        cut = inside[e[:, 0]] != inside[e[:, 1]]
        tri = np.tile(np.arange(len(faces)), 3)[cut]
        mids = (v[e[cut, 0]] + v[e[cut, 1]]) / 2
        segs = []
        order = np.argsort(tri, kind='stable')
        tri, mids = tri[order], mids[order]
        for t in np.unique(tri):
            q = mids[tri == t]
            if len(q) == 2:
                segs.append(q)
        if segs:
            pts = np.vstack(segs).astype(float)
            lines = np.c_[np.full(len(segs), 2), np.arange(0, 2 * len(segs), 2), np.arange(1, 2 * len(segs), 2)].ravel()
            p.add_mesh(pv.PolyData(pts, lines=lines), color='black', line_width=10, render_lines_as_tubes=True)
        # leader target: centroid of the parcel's camera-facing half
        out = np.array([-1.0 if h == 'L' else 1.0, 0, 0])
        pv_ = v[inside]
        marks[k] = pv_[pv_ @ out >= np.median(pv_ @ out)].mean(0)
    brain._camera(p, view, 1.2)
    img = p.screenshot(return_img=True, transparent_background=True)
    import vtk
    co = vtk.vtkCoordinate(); co.SetCoordinateSystemToWorld()
    sx, sy = img.shape[1] / p.window_size[0], img.shape[0] / p.window_size[1]
    px = {}
    for k, w in marks.items():
        co.SetValue(*map(float, w))
        x, y = co.GetComputedDoubleDisplayValue(p.renderer)
        px[k] = (x * sx, img.shape[0] - y * sy)
    p.close()
    ys, xs = np.where(img[..., 3] > 5)
    y0, x0 = max(ys.min() - 6, 0), max(xs.min() - 6, 0)  # clamp: no negative-index wrap
    return img[y0:ys.max() + 6, x0:xs.max() + 6], {k: (x - x0, y - y0) for k, (x, y) in px.items()}


# ------------------------------------------------------------------------------------------------- figure
def badge_positions(img, pts, bounds, half):
    """Place each letter badge fully off the brain: for each parcel, try directions fanning out (0, +-10, ... +-90 deg) from
    the outward radial through the parcel; walk out of the silhouette and put the badge just beyond it. A placement is
    valid if the badge box touches no brain pixel, stays inside `bounds` (x0, x1, y0, y1 in image pixels; may extend past
    the image into the figure margins) and clears badges already placed. Leader lines that cross are then swapped.
    half: badge half-size in image pixels."""
    hgt, wid = img.shape[:2]
    mask = img[..., 3] > 5
    c = np.array([wid / 2, hgt * 0.55])
    x0b, x1b, y0b, y1b = bounds

    def clear(q):
        if not (x0b + half <= q[0] <= x1b - half and y0b + half <= q[1] <= y1b - half):
            return False
        xa, xb = int(max(q[0] - half * 1.15, 0)), int(min(q[0] + half * 1.15, wid))
        ya, yb = int(max(q[1] - half * 1.15, 0)), int(min(q[1] + half * 1.15, hgt))
        return xa >= xb or ya >= yb or not mask[ya:yb, xa:xb].any()

    pos = {}
    for k in sorted(pts, key=lambda k: pts[k][1]):  # top-most parcel first
        p0 = np.array(pts[k], float)
        base = np.arctan2(*(p0 - c)[::-1])
        found = None
        for off in [0] + [sgn * d for d in range(10, 100, 10) for sgn in (1, -1)]:
            u = np.array([np.cos(base + np.radians(off)), np.sin(base + np.radians(off))])
            r = 0.0
            while True:  # walk out of the silhouette
                q = p0 + u * r
                x, y = int(q[0]), int(q[1])
                if not (0 <= x < wid and 0 <= y < hgt) or not mask[y, x]:
                    break
                r += 3
            for extra in np.arange(half * 1.3, half * 4, half * 0.25):
                q = p0 + u * (r + extra)
                if clear(q) and all(np.max(np.abs(q - o)) > 2.3 * half for o in pos.values()):
                    found = q
                    break
            if found is not None:
                break
        pos[k] = found if found is not None else p0 + np.array([0, -3 * half])

    def cross(p1, p2, q1, q2):
        o = lambda a, b, c: np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        return o(p1, p2, q1) != o(p1, p2, q2) and o(q1, q2, p1) != o(q1, q2, p2)
    ks = list(pos)
    for i_, a_ in enumerate(ks):  # swap badges whose leader lines cross
        for b_ in ks[i_ + 1:]:
            if cross(np.array(pts[a_]), pos[a_], np.array(pts[b_]), pos[b_]):
                pos[a_], pos[b_] = pos[b_], pos[a_]
    return pos


def sgn2(x):
    """+0.73 / -0.51 / 0.00 (no sign on a value that rounds to zero)."""
    return '0.00' if abs(x) < 0.005 else f'{x:+.2f}'


def sliding_r(X, win):
    r = np.full((len(X), 2), np.nan)
    for t in range(win, len(X) + 1):
        w = X[t - win:t]
        c = np.corrcoef(w.T)
        r[t - 1] = c[0, 1], c[0, 2]
    return r


def choose_segment(X, R, view, step, n):
    """Start index of the shown stretch (2026-11-27): the n-frame stretch whose sliding-window r best matches each pair's
    whole-run r (RMS over frames and both pairs). Never looks at how strong r is. The loop point is not hidden: no stretch of a
    scrolling trace naturally loops, and the user preferred a plain jump to a fade."""
    r_run = np.corrcoef(X.T)[0, 1:]
    best = None
    for s0 in range(0, len(X) - (n - 1) * step - view + 1, step):
        ends = s0 + view - 1 + step * np.arange(n)
        match = np.sqrt(np.mean((R[ends] - r_run) ** 2))
        if best is None or match < best[0]:
            best = (match, s0)
    print(f'    segment: start {best[1] * TR:.0f} s, window-r vs whole-run r RMS {best[0]:.3f} (whole-run r {np.round(r_run, 2)})')
    return best[1]


def make_gif(form, sel, F, D, par, brains, fps=10, win_s=90, view_s=130, step=2, n_frames=118):
    cfg = FORMS[form]
    X = load_ts(sel['subject'])[:, [sel['A'], sel['B'], sel['C']]]
    X = (X - X.mean(0)) / X.std(0)
    win, view = int(round(win_s / TR)), int(round(view_s / TR))
    R = sliding_r(X, win)
    t = np.arange(len(X)) * TR
    s_first = choose_segment(X, R, view, step, n_frames)
    s_last = s_first + step * (n_frames - 1) + view - 1
    W, H, dpi = 13.333, 7.5, 120
    rc = {'font.family': 'Nimbus Sans', 'font.size': FS['label'], 'axes.linewidth': 1.2, 'xtick.labelsize': FS['tick'],
          'ytick.labelsize': FS['tick'], 'axes.spines.top': False, 'axes.spines.right': False}
    frames_dir = None
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(W, H), dpi=dpi, facecolor='white')
        fig.text(0.02, 0.965, cfg['title'], ha='left', va='top', fontsize=FS['title'], fontweight='bold')
        fig.text(0.02, 0.895, f'Resting-state BOLD of one Human Connectome Project-YA participant · {win_s} s sliding-window correlation',
                 ha='left', va='top', fontsize=FS['sub'], color='0.35')
        # brains: left lateral over right lateral, each scaled to the column width
        bx0, bw = 0.06, 0.2
        hb = {v: brains[v][0].shape[0] / brains[v][0].shape[1] * bw * W / H for v in brains}
        y, gap = 0.79, 0.07
        # free area for badges (figure fractions): left margin to the trace column, subtitle to the other brain / legend
        tops = {'left_lateral': 0.865, 'right_lateral': 0.79 - hb['left_lateral'] - 0.005}
        bots = {'left_lateral': 0.79 - hb['left_lateral'] - gap + 0.005, 'right_lateral': 0.135}
        for v in ('left_lateral', 'right_lateral'):
            img, pts = brains[v]
            y -= hb[v]
            ax = fig.add_axes([bx0, y, bw, hb[v]]); ax.imshow(img); ax.axis('off')
            hgt_, wid_ = img.shape[:2]
            fx = lambda f: (f - bx0) / bw * wid_
            fy = lambda f: (y + hb[v] - f) / hb[v] * hgt_
            half = 0.22 * wid_ / (bw * W)  # badge half-size: ~0.22 in at 21 pt
            bounds = (fx(0.005), fx(0.315), fy(tops[v]), fy(bots[v]))
            for k, (bx, by) in badge_positions(img, pts, bounds, half).items():
                ax.annotate(k, xy=pts[k], xytext=(bx, by), ha='center', va='center', fontsize=FS['panel'], fontweight='bold',
                            color='white', annotation_clip=False, zorder=6,
                            bbox=dict(boxstyle='square,pad=0.25', facecolor=ROI[k], edgecolor='none'),
                            arrowprops=dict(arrowstyle='-', color='black', lw=1.6, shrinkA=0, shrinkB=2))
            y -= gap
        # Schaefer-400 / Yeo-7 legend along the bottom (two rows of up to five), aligned with the brains
        nets, ncol, ly = list(LEGEND_COLORS), 5, 0.115
        fig.text(bx0, ly, 'Schaefer 400, Yeo 7 Networks', ha='left', va='top', fontsize=FS['net'],
                 fontweight='bold', color='0.25')
        fig.canvas.draw()
        rend0 = fig.canvas.get_renderer()
        tw = []  # measured label widths (figure fraction) -> column positions sized to the longest label in each column
        for n in nets:
            t_ = fig.text(0, 0, LEGEND_NAME[n], fontsize=FS['net'])
            tw.append(t_.get_window_extent(rend0).width / fig.bbox.width); t_.remove()
        sq, colx = 0.011, [bx0]
        for c_ in range(ncol - 1):
            colx.append(colx[-1] + sq + 0.006 + max(tw[j] for j in range(c_, len(nets), ncol)) + 0.02)
        for j, n in enumerate(nets):
            cx, cy = colx[j % ncol], ly - 0.06 - (j // ncol) * 0.038
            fig.patches.append(matplotlib.patches.Rectangle((cx, cy - sq * W / H / 2), sq, sq * W / H, transform=fig.transFigure,
                                                            facecolor=LEGEND_COLORS[n], edgecolor='black', lw=0.8))
            fig.text(cx + sq + 0.006, cy, LEGEND_NAME[n], ha='left', va='center', fontsize=FS['net'])
        names = {k: parcel_name(sel[f'{k}_label'], sel[f'{k}_net']) for k in 'ABC'}
        # trace panels with two-line headings and r inside
        axes, lines, rtxt, shades = [], [], [], []
        for row, (k, kind) in enumerate(cfg['pairs']):
            ax = fig.add_axes([0.33, 0.52 - row * 0.315, 0.335, 0.19])
            la, = ax.plot([], [], color=ROI['A'], lw=1.8)
            lk, = ax.plot([], [], color=ROI[k], lw=1.8)
            seg = X[s_first:s_last + 1][:, [0, 'ABC'.index(k)]]  # everything shown
            ax.set_ylim(min(-3.2, seg.min() - 0.2), max(4.1, seg.max() + 1.4)); ax.set_yticks([])  # headroom for r
            ax.spines['left'].set_visible(False)
            # no 'Close and correlated'-style heading: the file name (expected / unexpected) and the talk carry it
            ax.text(0.0, 1.05, f'A–{k}  ·  {sel[f"d_A{k}"]:.0f} mm apart  ·  population FC {sgn2(sel[f"fc_A{k}"])}',
                    transform=ax.transAxes, ha='left', va='bottom', fontsize=FS['info'], color='0.3')
            shades.append(ax.axvspan(0, 1, color='0.9', zorder=0, lw=0))
            rtxt.append(ax.text(0.985, 0.96, '', transform=ax.transAxes, ha='right', va='top', fontsize=FS['r'],
                                fontweight='bold', color='black', zorder=5,
                                bbox=dict(facecolor='0.9', edgecolor='none', alpha=0.9, pad=1.5)))
            axes.append(ax); lines.append((la, lk))
        axes[-1].set_xlabel(f'Time (s) in a {len(X) * TR / 60:.1f}-min run', fontsize=FS['label'])
        axes[0].tick_params(labelbottom=False)  # shared time axis
        # decay curve: distance on x, population FC on y
        axd = fig.add_axes([0.755, 0.2, 0.225, 0.5])
        iu = np.triu_indices(400, 1)
        dd, ff = D[:400, :400][iu], F[:400, :400][iu]
        sub = np.random.default_rng(0).choice(len(dd), 5000, replace=False)
        axd.scatter(dd[sub], ff[sub], s=4, color='0.8', lw=0, rasterized=True)
        g = np.linspace(0, dd.max(), 200)
        axd.plot(g, decay(g, *par), color='0.15', lw=2.4)
        for k in 'BC':
            axd.scatter(sel[f'd_A{k}'], sel[f'fc_A{k}'], s=220, color=ROI[k], edgecolor='k', lw=1.5, zorder=5)
            fc, dk = sel[f'fc_A{k}'], sel[f'd_A{k}']
            # label on the side away from the curve: above if the point is above it, below otherwise; beside it near the
            # top/bottom of the axes (right of the point near the y-axis, left elsewhere)
            side = ((14, 0), 'left', 'center') if dk < 40 else ((-14, 0), 'right', 'center')
            above = fc - decay(dk, *par) > 0.05
            off, ha, va = side if (fc > 0.7 or fc < -0.4) else ((0, 14), 'center', 'bottom') if above \
                else ((0, -14), 'center', 'top')
            axd.annotate(f'A–{k}', (sel[f'd_A{k}'], fc), xytext=off, textcoords='offset points', ha=ha, va=va,
                         fontsize=FS['label'], fontweight='bold', color=ROI[k])
        axd.set_xlabel('Distance (mm)', fontsize=FS['label']); axd.set_ylabel('Population FC (r)', fontsize=FS['label'])
        axd.text(0.5, 1.06, 'Distance decay', transform=axd.transAxes, ha='center', va='bottom', fontsize=FS['panel'])
        axd.text(0.5, 1.0, f'λ = {par[0]:.0f} mm', transform=axd.transAxes, ha='center', va='bottom',
                 fontsize=FS['info'] - 2, color='0.35')
        axd.set_ylim(-0.65, 1.0)
        axd.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4)); axd.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        # frames
        starts = [s_first + step * i for i in range(n_frames)]
        fig.canvas.draw()
        Wp, Hp = fig.canvas.get_width_height()
        out = OUT / f'bold_fc_{form}.gif'
        OUT.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{Wp}x{Hp}',
                                 '-r', str(fps), '-i', '-', '-filter_complex',
                                 'split[a][b];[a]palettegen=max_colors=192:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle',
                                 '-loop', '0', str(out)], stdin=subprocess.PIPE)
        still = None

        def draw(s0, alpha=1.0):
            s1 = s0 + view
            for ax, (la, lk), (k, _), txt, sh in zip(axes, lines, cfg['pairs'], rtxt, shades):
                j = 'ABC'.index(k)
                la.set_data(t[s0:s1], X[s0:s1, 0]); lk.set_data(t[s0:s1], X[s0:s1, j])
                ax.set_xlim(t[s0], t[s1 - 1])
                sh.set_x(t[s1 - win]); sh.set_width(t[s1 - 1] - t[s1 - win])  # current correlation window
                r = R[s1 - 1, j - 1]
                txt.set_text(f'r = {r:+.2f}')
                for o in (la, lk, txt):
                    o.set_alpha(alpha)
            fig.canvas.draw()
            return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()

        still = draw(starts[0])
        for s0 in starts:
            proc.stdin.write(draw(s0).tobytes())
        proc.stdin.close(); proc.wait()
        plt.close(fig)
    plt.imsave(OUT / f'bold_fc_{form}_still.png', still)
    print(f'wrote {out.relative_to(CH8)} ({len(starts)} frames, {Wp}x{Hp} px, {out.stat().st_size / 1e6:.1f} MB)', flush=True)


def main(a):
    t0 = time.perf_counter()
    from render_brain import Brain
    brain = timed('load inflated mesh + Schaefer labels', Brain, 'inflated')
    A, C, D = atlas()
    F = np.load(CH4 / 'cache' / 'pop_FC.npz')['y'].astype(float)
    np.fill_diagonal(F, np.nan)
    par = load_decay()
    print(f'  Ch1 decay: lambda {par[0]:.2f} mm, inf {par[1]:.4f}')
    P = np.loadtxt(POP_CSV, delimiter=',')
    iu = np.triu_indices(456, 1)
    print(f'    pop_FC vs matrix-view population: r = {np.corrcoef(np.nan_to_num(F[iu]), P[iu])[0, 1]:.4f}')
    subj = timed('representative participant (rsFC most like the population average)', representative_subject, P)
    print('   ', subj)
    for form in a.forms:
        sel = timed(f'{form}: select parcels', selection, form, F, D, A, brain, par, subj, a.force_select)
        print('   ', {k: sel[k] for k in sel if k.endswith(('_label', 'subject')) or k.startswith(('fc_', 'd_', 'r_', 'res_'))})
        brains = {v: timed(f'{form}: render {v}', render_brain, brain, sel, A, v) for v in ('left_lateral', 'right_lateral')}
        timed(f'{form}: frames + GIF', make_gif, form, sel, F, D, par, brains)
    print(f'  total: {time.perf_counter() - t0:.2f} s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--forms', nargs='+', default=list(FORMS), choices=list(FORMS))
    ap.add_argument('--force-select', action='store_true')
    main(ap.parse_args())
