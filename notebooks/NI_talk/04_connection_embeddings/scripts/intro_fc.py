"""Intro slide 'Intrinsic FC as a canonical view of the human brain': BOLD -> FC -> stable population connectome (CPU, ~5 min).

  regions     two strongly connected visual parcels (highest population FC among Vis-Vis pairs, left-right) and the
              cortical parcel outside the visual network most anticorrelated with the first; a subject whose rest run shows both clearly (tables/intro_fc_regions.json)
  bold        GIF + MP4: the three z-scored rest BOLD traces scrolling, with sliding-window FC (correlated pair on top,
              anticorrelated pair below) and the three parcels on a light background map; two ROI sets: 'schaefer'
              (visual pair + the most anticorrelated non-visual parcel, light Schaefer networks behind) and 'sa' (a default-mode
              parcel, its long-range partner and a sensorimotor-end anticorrelate, chosen along the S-A axis; strong
              Schaefer networks behind)
  population  GIF + MP4: HCP-YA subject FC matrices (network order, all edges, native r) flowing through the cohort
              (subjects on a closed PC1/PC2 path, Gaussian blend of neighbours, as variability_waves.py), crossfading
              into the population average and holding there
  waves       slide movie (MP4 1920x1080 + 1280x720 GIF + still): top-20% variable edges fluctuating in the connectome
              and on a glass brain, the subject path, and a static S-A axis / regional variability strip below
  mean        static PNG: the population FC next to the Schaefer networks (3D render)
  cohorts     UK Biobank and HCP-YA population FC side by side (network order, one colour scale, r between them)
  backbone    static PNG: the stable backbone on a glass brain (sagittal | axial): the strongest edges among the
              less-variable half (SD <= median; same selection as the grey lines in 'waves'), coloured by population FC

Outputs: figures/intro_fc/ (canonical) and a copy in NI_talk/slides/intrinsic_fc_as_a_canonical_view_of_the_human_brain/.
  python notebooks/NI_talk/04_connection_embeddings/scripts/intro_fc.py [--parts regions bold population cohorts]
"""
import argparse
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import paths  # noqa: E402
import h1_smt_figures as hf  # noqa: E402  (population, region_info, network_order, NET_COLORS, surf_image)
import variability_waves as vw  # noqa: E402  (individual connectomes)

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from _shared.style import use_style  # noqa: E402
from data.data_load import load_connectome  # noqa: E402

CH4 = paths.chapter_dir(4)
OUT = CH4 / 'figures' / 'intro_fc'
SLIDE = CH4.parent / 'slides' / 'intrinsic_fc_as_a_canonical_view_of_the_human_brain'
TS = '/scratch/asr655/neuroinformatics/GeneEx2Conn_data/HCP1200/HCP1200_fMRI/xcpd-0-9-1/sub-{s}/func/' \
     'sub-{s}_task-rest_dir-LR_run-1_space-fsLR_seg-4S456Parcels_stat-mean_timeseries.tsv'
TR = 0.72
COHORTS = {'UKBB': ('UK Biobank', 1814, 63), 'HCP': ('HCP-YA', 1090, 29)}  # n, mean age (deck)
ROI_COLORS = {'schaefer': ['#3775BA', '#2E9BB5', '#B64342'],  # A, B (correlated pair), C (anticorrelated with A)
              'sa': ['#111111', '#00B7FF', '#F0A000']}  # off the Yeo palette: readable on a strong network background
FC_CMAP, FC_LIM = 'RdBu_r', 0.8
GIF_SLOW = 1.1  # GIF frame durations x1.1 (10% slower than the MP4s)


def save(fig_or_path, name):
    OUT.mkdir(parents=True, exist_ok=True)
    SLIDE.mkdir(parents=True, exist_ok=True)
    out = OUT / name
    if hasattr(fig_or_path, 'savefig'):
        fig_or_path.savefig(out, dpi=200)
        plt.close(fig_or_path)
    shutil.copy2(out, SLIDE / name)
    print('wrote', out.relative_to(CH4), f'({out.stat().st_size / 1e6:.1f} MB)', flush=True)


def write_gif(frames, name, fps, mp4=True, gif=True):
    """Palette GIF (looping) and / or H.264 MP4 of the same RGB frames."""
    OUT.mkdir(parents=True, exist_ok=True)
    if gif:
        pal = [f.convert('P', palette=Image.ADAPTIVE, colors=128) for f in frames]
        pal[0].save(OUT / name, save_all=True, append_images=pal[1:], duration=int(round(1000 * GIF_SLOW / fps)), loop=0, optimize=True)
        save(OUT / name, name)
    if mp4:
        mp4n = name.replace('.gif', '.mp4')
        w, h = frames[0].size
        p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
                              '-r', str(fps), '-i', '-', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264',
                              '-pix_fmt', 'yuv420p', '-crf', '18', str(OUT / mp4n)], stdin=subprocess.PIPE)
        for f in frames:
            p.stdin.write(np.asarray(f.convert('RGB')).tobytes())
        p.stdin.close()
        p.wait()
        save(OUT / mp4n, mp4n)


def fig_to_image(fig, dpi):
    buf = io.BytesIO()
    with mpl.rc_context({'savefig.bbox': 'standard'}):  # fixed frame size (the house style crops tight)
        fig.savefig(buf, dpi=dpi, facecolor='white')
    buf.seek(0)
    return Image.open(buf).convert('RGB')


# ------------------------------------------------------------------------------------------------- regions
def subject_ids():
    return [str(s) for s in np.load(f'{hf.IND_FC}/subject_ids.npy', allow_pickle=True)]


def load_ts(s):
    import pandas as pd
    return pd.read_csv(TS.format(s=s), sep='\t').to_numpy(float)


def sa_axis():
    """FC principal gradient (S-A axis) of the HCP population FC, cortex, association positive (edge_attributes)."""
    from edge_attributes import fc_gradient, orient
    Y, _ = hf.population('FC')
    L, N, _ = hf.region_info()
    g = np.full(len(N), np.nan)
    g[:400] = orient(fc_gradient(np.nan_to_num(Y[:400, :400])), N[:400])
    return g


def choose_regions(variant='schaefer', n_scan=120):
    """schaefer: two strongly connected visual parcels (left-right) + the most anticorrelated cortical parcel outside the
    visual network. sa: a default-mode parcel at the association end of the S-A axis, its strongest partner >= 60 mm away
    (long-range, same end of the axis), and its most anticorrelated parcel in the sensorimotor fifth of the axis."""
    f = CH4 / 'tables' / f'intro_fc_regions_{variant}.json'
    if f.exists():
        return json.loads(f.read_text())
    Y, _ = hf.population('FC')
    L, N, C = hf.region_info()
    ctx = np.arange(len(N)) < 400
    if variant == 'schaefer':
        lh = [k for k in range(400) if N[k] == 'Vis' and L[k].startswith('LH')]
        rh = [k for k in range(400) if N[k] == 'Vis' and L[k].startswith('RH')]
        M = Y[np.ix_(lh, rh)]
        p, q = np.unravel_index(np.nanargmax(M), M.shape)
        a, b = lh[p], rh[q]
        other = np.flatnonzero((N != 'Vis') & ctx)  # outside the visual network, clearer on a slide
        c = int(other[np.nanargmin(Y[a, other])])
    else:
        g = sa_axis()
        dm = np.flatnonzero((N == 'Default') & ctx)
        a = int(dm[np.nanargmax(g[dm])])
        far = np.flatnonzero(ctx & (np.linalg.norm(C - C[a], axis=1) >= 60))
        b = int(far[np.nanargmax(Y[a, far])])
        sm = np.flatnonzero(ctx & (g <= np.nanquantile(g[:400], 0.2)))
        c = int(sm[np.nanargmin(Y[a, sm])])
    best = None
    for s in subject_ids()[:n_scan]:
        try:
            X = load_ts(s)
        except FileNotFoundError:
            continue
        if np.isnan(X[:, [a, b, c]]).any():
            continue
        r = np.corrcoef(X[:, [a, b, c]].T)
        score = r[0, 1] - r[0, 2]
        if best is None or score > best[0]:
            best = (score, s, float(r[0, 1]), float(r[0, 2]))
    out = dict(variant=variant, a=int(a), b=int(b), c=int(c), labels=[str(L[k]) for k in (a, b, c)],
               networks=[str(N[k]) for k in (a, b, c)], pop_fc_ab=float(Y[a, b]), pop_fc_ac=float(Y[a, c]),
               dist_ab=float(np.linalg.norm(C[a] - C[b])), subject=best[1], subj_r_ab=best[2], subj_r_ac=best[3])
    f.write_text(json.dumps(out, indent=1))
    return out


BG_ALPHA = {'schaefer': 0.15, 'sa': 0.62}  # share of the Schaefer network colour in the background (rest white)


def roi_brain(R):
    """Schaefer networks as the background (light for 'schaefer', near full colour for 'sa'), with the three parcels in their
    ROI colours; lateral, medial and posterior (schaefer: visual parcels at the occipital pole) or dorsal (sa) views per
    hemisphere, as one RGBA image."""
    L, N, _ = hf.region_info()
    base = np.array([mpl.colors.to_rgb(hf.NET_COLORS[n]) for n in hf.NET_ORDER[:7]])
    v = np.array([hf.NET_ORDER.index(N[k]) for k in range(400)], float)
    nb = 7
    al = BG_ALPHA[R['variant']]
    faded = [tuple(al * np.array(c) + (1 - al)) for c in base] + [mpl.colors.to_rgb(c) for c in ROI_COLORS[R['variant']]]
    cmap = mpl.colors.ListedColormap(faded)
    for i, k in enumerate((R['a'], R['b'], R['c'])):
        v[k] = nb + i
    rows = []
    for hemi in ('left', 'right'):
        views = ('lateral', 'medial', 'posterior' if R['variant'] == 'schaefer' else 'dorsal')
        imgs = [hf.surf_image(v, hemi, w, cmap, -0.5, nb + 2.5, name=f"intro_rois_{R['variant']}") for w in views]
        imgs = [np.rot90(i, 1 if hemi == 'left' else -1) if w == 'dorsal' else i for i, w in zip(imgs, views)]  # anterior up
        H = max(i.shape[0] for i in imgs)
        imgs = [hf._rescale(i[..., :4] if i.shape[-1] == 4 else np.dstack([i, np.ones(i.shape[:2])]), H) for i in imgs]
        rows.append(np.concatenate(sum([[i, np.zeros((H, 16, 4))] for i in imgs], [])[:-1], axis=1))
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), ((w - r.shape[1]) // 2, w - r.shape[1] - (w - r.shape[1]) // 2), (0, 0))) for r in rows]
    return np.concatenate([rows[0], np.zeros((16, w, 4)), rows[1]], axis=0)


NET_NAME = dict(Vis='visual', SomMot='somatomotor', DorsAttn='dorsal attention', SalVentAttn='salience / ventral attention',
                Limbic='limbic', Cont='control', Default='default mode')


PART_NAME = dict(Par='parietal', PFC='prefrontal', Temp='temporal', pCunPCC='precuneus / PCC', PFCv='ventral prefrontal',
                 PFCl='lateral prefrontal', PFCm='medial prefrontal', PFCd='dorsal prefrontal', Med='medial', Post='posterior')


def short(lbl, net):
    side = 'Left' if lbl.startswith('LH') else 'Right'
    parts = lbl.split('_')
    sub = PART_NAME.get(parts[-2]) if len(parts) >= 4 and parts[-2] != net else None
    return f"{side} {NET_NAME.get(net, net)}" + (f", {sub}" if sub else f" ({parts[-1]})")


# ---------------------------------------------------------------------------------------------------- bold
def part_bold(R, start=200, n_tr=300, win_view=90, win_r=40, step=3, fps=10):
    tag = '' if R['variant'] == 'schaefer' else '_sa'
    X = load_ts(R['subject'])[:, [R['a'], R['b'], R['c']]]
    X = (X - X.mean(0)) / X.std(0)
    brain = roi_brain(R)
    names = [short(l, n) for l, n in zip(R['labels'], R['networks'])]
    use_style('slides')
    frames = []
    t_all = np.arange(len(X)) * TR
    r_ab = np.full(len(X), np.nan)
    r_ac = np.full(len(X), np.nan)
    for t in range(win_r, len(X)):
        w = X[t - win_r:t]
        r_ab[t] = np.corrcoef(w[:, 0], w[:, 1])[0, 1]
        r_ac[t] = np.corrcoef(w[:, 0], w[:, 2])[0, 1]
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.6], wspace=0.12, hspace=0.42, left=0.02, right=0.97, top=0.9, bottom=0.1)
    axb = fig.add_subplot(gs[:, 0])
    axb.imshow(brain)
    axb.axis('off')
    from matplotlib.lines import Line2D
    RC = ROI_COLORS[R['variant']]
    leg = axb.legend(handles=[Line2D([], [], ls='', marker='o', ms=12, color=c, label=nm) for nm, c in zip(names, RC)],
                     loc='upper left', bbox_to_anchor=(0.0, -0.02), fontsize=19, frameon=False, handletextpad=0.4, labelspacing=0.5)
    for t, c in zip(leg.get_texts(), RC):
        t.set_color(c)
    axb.set_title('Background: Schaefer-400 networks (Yeo 7)', fontsize=15, color='0.35', loc='left')
    if R['variant'] == 'sa':  # the network colours are strong here, so name them
        axb.add_artist(leg)
        axb.legend(handles=[mpl.patches.Patch(color=hf.NET_COLORS[n], label=n) for n in hf.NET_ORDER[:7]], loc='upper left',
                   bbox_to_anchor=(0.0, -0.36), ncol=4, fontsize=12, frameon=False, handlelength=1.0, columnspacing=0.8)
    axes = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])]
    pairs = [(0, 1, r_ab, 'correlated'), (0, 2, r_ac, 'anticorrelated')]
    lines, rtxt, shade = [], [], []
    for ax, (i, j, rr, kind) in zip(axes, pairs):
        li, = ax.plot([], [], color=RC[i], lw=2.4)
        lj, = ax.plot([], [], color=RC[j], lw=2.4)
        lines.append((li, lj))
        ax.set_ylim(-3.2, 3.2)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.set_xlabel('Time (s)')
        shade.append(ax.axvspan(0, 1, color='0.9', zorder=0))
        rtxt.append(ax.text(0.99, 1.04, '', transform=ax.transAxes, ha='right', va='bottom', fontsize=24, fontweight='bold'))
        ax.set_title(f'{kind.capitalize()} pair', loc='left', fontsize=22)
    fig.suptitle('Resting-state BOLD → functional connectivity (sliding-window correlation)', fontsize=26, x=0.02, ha='left')
    for t in range(start, start + n_tr - win_view, step):
        t1 = t + win_view
        for ax, (li, lj), (i, j, rr, kind), txt, sh in zip(axes, lines, pairs, rtxt, shade):
            sl = slice(t, t1)
            li.set_data(t_all[sl], X[sl, i])
            lj.set_data(t_all[sl], X[sl, j])
            ax.set_xlim(t_all[t], t_all[t1 - 1])
            sh.set_xy([[t_all[t1 - win_r], -9], [t_all[t1 - win_r], 9], [t_all[t1 - 1], 9], [t_all[t1 - 1], -9]])
            r = rr[t1 - 1]
            txt.set_text(f'r = {r:+.2f}')
            txt.set_color('#B64342' if r > 0 else '#2166AC')
        frames.append(fig_to_image(fig, dpi=100))
    plt.close(fig)
    write_gif(frames, f'intro_bold_sliding_fc{tag}.gif', fps)
    return frames[0]


# ---------------------------------------------------------------------------------------------- population
def matrix_rgb(M, o, cmap=FC_CMAP, lim=FC_LIM):
    lut = (mpl.colormaps[cmap](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    Mo = np.array(M, float)[np.ix_(o, o)]
    np.fill_diagonal(Mo, 0)
    return lut[np.clip(np.round((Mo + lim) / (2 * lim) * 255), 0, 255).astype(int)]


def matrix_frame(rgb, No, title, sub, scale=1, bar=10):
    """Matrix image (nearest upsampling) with network bars on top/left and a title, as a PIL image."""
    n = rgb.shape[0]
    big = np.repeat(np.repeat(rgb, scale, 0), scale, 1)
    canvas = np.full((n * scale + bar + 4, n * scale + bar + 4, 3), 255, np.uint8)
    canvas[bar + 4:, bar + 4:] = big
    for net in hf.NET_ORDER:
        idx = np.flatnonzero(No == net)
        if len(idx):
            c = (np.array(mpl.colors.to_rgb(hf.NET_COLORS[net])) * 255).astype(np.uint8)
            s0, s1 = idx[0] * scale + bar + 4, (idx[-1] + 1) * scale + bar + 4
            canvas[1:bar, s0:s1] = c
            canvas[s0:s1, 1:bar] = c
    head = 64
    Ht = canvas.shape[0] + head
    fig = plt.figure(figsize=(canvas.shape[1] / 100, Ht / 100))
    ax = fig.add_axes([0, 0, 1, canvas.shape[0] / Ht])
    ax.imshow(canvas, interpolation='nearest')
    ax.axis('off')
    fig.text(0.02, 1 - 6 / Ht, title, fontsize=13, fontweight='bold', va='top')
    fig.text(0.02, 1 - 34 / Ht, sub, fontsize=8.5, va='top', color='0.35')
    img = fig_to_image(fig, dpi=100)
    plt.close(fig)
    return img


def cohort_path():
    """HCP-YA subject FC (subjects x all edges), edge mean / SD, the top-20% variable-edge mask, and the subjects' closed
    path (angle on PC1/PC2 of the variable edges' deviations; PCs only order subjects, as variability_waves.py)."""
    ind, tri = vw.individual('FC')
    pairs = np.array(list(tri.keys()))
    cols = np.array(list(tri.values()))
    X = vw.load_cols(ind, cols).astype(np.float32)
    X = X[np.isfinite(X).all(1)]
    mu, sd = X.mean(0), X.std(0)
    top = sd >= np.quantile(sd, 0.8)
    Z = (X[:, top] - mu[top]) / sd[top]
    U, S, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    pc = U[:, :2] * S[:2]
    path = np.argsort(np.arctan2(pc[:, 1], pc[:, 0]))
    return X, pairs, mu, sd, top, pc, path


def part_population(sigma=8.0, step=9, fade=20, hold=30, fps=12):
    Y, SD = hf.population('FC')
    L, N, C = hf.region_info()
    o = hf.network_order(N)
    No = N[o]
    X, pairs, mu, sd, top, pc, path = cohort_path()
    X = X[path]
    nS = len(X)
    M = np.zeros((len(N), len(N)), np.float32)
    frames = []
    use_style('slides')
    sub = 'HCP-YA, 456 regions by Schaefer network; frames blend neighbouring subjects'
    centers = np.arange(0, nS, step)
    for t in centers:
        d = (np.arange(nS) - t + nS / 2) % nS - nS / 2
        w = np.exp(-0.5 * (d / sigma) ** 2)
        w /= w.sum()
        v = w @ X
        M[pairs[:, 0], pairs[:, 1]] = M[pairs[:, 1], pairs[:, 0]] = v
        frames.append(matrix_frame(matrix_rgb(M, o), No, f'Individual FC, subject {t + 1:,} / {nS:,}', sub))
    last = M.copy()
    Mu = np.zeros_like(M)
    Mu[pairs[:, 0], pairs[:, 1]] = Mu[pairs[:, 1], pairs[:, 0]] = mu
    for k in range(1, fade + 1):
        a = k / fade
        frames.append(matrix_frame(matrix_rgb((1 - a) * last + a * Mu, o), No, 'Converging on the population average', sub))
    end = matrix_frame(matrix_rgb(Mu, o), No, f'Population average FC (n = {nS:,})', 'HCP-YA, 456 regions by Schaefer network')
    frames += [end] * hold
    write_gif(frames, 'intro_population_fc.gif', fps)
    end.save(OUT / 'intro_population_fc_mean.png')
    save(OUT / 'intro_population_fc_mean.png', 'intro_population_fc_mean.png')


def part_mean():
    """Static: Schaefer networks (3D render, cache/brain) next to the HCP-YA population FC (network order)."""
    Mu, _ = hf.population('FC')
    L, N, _ = hf.region_info()
    o = hf.network_order(N)
    No = N[o]
    nS = COHORTS['HCP'][1]
    use_style('slides')
    net_png = CH4 / 'cache' / 'brain' / 'networks__left_lateral.png'
    fig = plt.figure(figsize=(12, 6))
    ax1 = fig.add_axes([0.0, 0.24, 0.4, 0.62])
    ax1.imshow(hf._crop(plt.imread(net_png), pad=8))
    ax1.axis('off')
    ax1.set_title('Schaefer-400 networks (Yeo 7)', fontsize=18)
    hand = [mpl.patches.Patch(color=hf.NET_COLORS[n], label=n) for n in hf.NET_ORDER]
    fig.legend(handles=hand, loc='lower left', bbox_to_anchor=(0.02, 0.02), ncol=3, fontsize=12, frameon=False,
               handlelength=1.2, columnspacing=1.2)
    ax2 = fig.add_axes([0.45, 0.06, 0.44, 0.84])
    Mo = np.array(Mu, float)[np.ix_(o, o)]
    im = ax2.imshow(Mo, cmap=FC_CMAP, vmin=-FC_LIM, vmax=FC_LIM, interpolation='nearest')
    ax2.set_xticks([]); ax2.set_yticks([])
    hf.add_group_bars(ax2, No, hf.NET_COLORS, sides=('left', 'top'), width=0.03)
    ax2.set_title(f'Population average FC (HCP-YA, n = {nS:,})', fontsize=18)
    cb = fig.colorbar(im, cax=fig.add_axes([0.91, 0.3, 0.014, 0.36]), ticks=[-FC_LIM, 0, FC_LIM])
    cb.ax.tick_params(labelsize=13)
    cb.set_label('FC (r)', fontsize=14)
    save(fig, 'intro_schaefer_mean_fc.png')




# --------------------------------------------------------------------------------------------------- waves
def part_waves(sigma=6.0, step=8, n_lines=350, fps=12):
    """Slide movie of the top-20% most variable edges across HCP-YA: connectome (muted population base, variable edges
    coloured by the blended subjects' deviation), glass brain (grey backbone of strong stable edges, the most variable
    edges coloured by the same deviation) and the subject path, with a static strip below: the S-A axis and regional
    population variability on the cortex (where variability lives)."""
    from matplotlib.collections import LineCollection
    Y, SDm = hf.population('FC')
    L, N, C = hf.region_info()
    o = hf.network_order(N)
    No = N[o]
    pos = np.empty(len(o), int)
    pos[o] = np.arange(len(o))
    X, pairs, mu, sd, top, pc, path = cohort_path()
    X = X[path]
    pcp = pc[path] / np.abs(pc).max()
    nS = len(X)
    vi = np.flatnonzero(top)
    lim = float(round(6 * np.quantile(sd, 0.8), 1))  # blends are scaled by 1/sqrt(sum w^2), so shared modes are large
    # matrix base: muted greyscale of the population FC
    Mo = np.array(Y, float)[np.ix_(o, o)]
    np.fill_diagonal(Mo, 0)
    base = np.repeat((255 - 70 * np.clip(np.abs(Mo) / FC_LIM, 0, 1))[..., None], 3, axis=2).astype(np.uint8)
    lut = (mpl.colormaps['RdBu_r'](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    ra, rb = pos[pairs[vi, 0]], pos[pairs[vi, 1]]
    # glass brain geometry
    Co = np.asarray(C, float)
    sil = vw.silhouettes(Co[o])
    lines_v = vi[np.argsort(sd[vi])[::-1][:n_lines]]
    stab = np.flatnonzero(sd <= np.quantile(sd, 0.5))
    lines_s = stab[np.argsort(mu[stab])[::-1][:n_lines]]
    def seg(idx, view):
        h, v = (1, 2) if view == 'sag' else (0, 1)
        P, Q = Co[pairs[idx, 0]], Co[pairs[idx, 1]]
        return np.stack([np.c_[P[:, h], P[:, v]], np.c_[Q[:, h], Q[:, v]]], axis=1)
    # static strip: S-A axis and regional variability (cortex)
    g, *sa = hf.cortex_map('sa', G1=sa_axis())
    v, *vm = hf.cortex_map('variability', SD=SDm)
    use_style('slides')
    fig = plt.figure(figsize=(19.2, 10.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.36], width_ratios=[1, 0.9, 0.62], left=0.03, right=0.98, top=0.84,
                          bottom=0.03, wspace=0.1, hspace=0.18)
    axm = fig.add_subplot(gs[0, 0])
    gsb = gs[0, 1].subgridspec(2, 1, hspace=0.05, height_ratios=[sil['sag']['h'], sil['axi']['h']])
    axs, axa = fig.add_subplot(gsb[0]), fig.add_subplot(gsb[1])
    gsp = gs[0, 2].subgridspec(3, 3, height_ratios=[1, 0.07, 0.25], width_ratios=[0.12, 1, 0.12], hspace=0.6)
    axp = fig.add_subplot(gsp[0, :])
    axc = fig.add_subplot(gsp[1, 1])
    fig.suptitle('Highly variable connections fluctuate across people; the rest of the connectome holds still',
                 fontsize=27, x=0.03, ha='left', y=0.97)
    # static strip
    strip = fig.add_subplot(gs[1, :])
    strip.axis('off')
    for k, (vals, cm_, lo_, hi_, lab, ttl) in enumerate(((g, *sa, 'S-A axis: yellow sensorimotor → purple association'),
                                                          (v, *vm, 'Regional population variability (mean SD)'))):
        ax = strip.inset_axes([0.02 + 0.5 * k, 0.0, 0.4, 0.86])
        hf.brain_strip(ax, vals, cm_, lo_, hi_, views=(('left', 'lateral'), ('left', 'medial')), cbar_label=None,
                       name=f'intro_waves_{k}')
        ax.set_title(ttl, fontsize=17)
    # matrix
    im = axm.imshow(base, interpolation='nearest')
    axm.set_xticks([]); axm.set_yticks([])
    hf.add_group_bars(axm, No, hf.NET_COLORS, sides=('left', 'top'), width=0.03)
    axm.set_title('Connectome: top 20% most variable edges in colour', fontsize=18, pad=26)
    # brains
    for ax, view in ((axs, 'sag'), (axa, 'axi')):
        S_ = sil[view]
        ext = (S_['h0'], S_['h0'] + S_['w'], S_['v1'] - S_['h'], S_['v1'])
        m = S_['mask']
        rgba = np.zeros(m.shape + (4,)); rgba[m == 1] = (0.955, 0.955, 0.955, 1); rgba[m == 2] = (0.67, 0.67, 0.67, 1)
        ax.imshow(rgba, extent=ext, interpolation='bilinear')
        ax.add_collection(LineCollection(seg(lines_s, view), colors=[(0.35, 0.35, 0.35, 0.1)], linewidths=0.5))
        h, vv = (1, 2) if view == 'sag' else (0, 1)
        ax.scatter(Co[:, h], Co[:, vv], s=4, c=[hf.NET_COLORS.get(n, '#888') for n in N], alpha=0.6, lw=0)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect('equal'); ax.axis('off')
    axs.set_title('Same edges on the brain (grey: stable backbone)', fontsize=18)
    lc = {k: ax.add_collection(LineCollection(seg(lines_v, k), linewidths=1)) for k, ax in (('sag', axs), ('axi', axa))}
    axa.text(0.0, 0.5, 'L', transform=axa.transAxes, fontsize=14, color='0.4'); axa.text(0.97, 0.5, 'R', transform=axa.transAxes, fontsize=14, color='0.4')
    # path
    axp.scatter(pcp[:, 0], pcp[:, 1], s=6, color='0.75', lw=0)
    win = axp.scatter([], [], s=10, color='#B64342', lw=0)
    cur = axp.scatter([], [], s=60, color='#B64342', edgecolor='k', lw=0.8, zorder=3)
    axp.set_aspect('equal'); axp.set_xticks([]); axp.set_yticks([])
    for sp in axp.spines.values():
        sp.set_visible(False)
    axp.set_title('Scanning through 1,090 people', fontsize=18)
    ptxt = axp.text(0.5, -0.06, '', transform=axp.transAxes, ha='center', va='top', fontsize=15, color='0.3')
    sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-lim, lim), cmap='RdBu_r')
    cb = fig.colorbar(sm, cax=axc, orientation='horizontal', ticks=[-lim, 0, lim])
    cb.set_label('Deviation from population FC\n(blended neighbours, scaled)', fontsize=14)
    cb.ax.tick_params(labelsize=13)
    frames = []
    for t in np.arange(0, nS, step):
        d = (np.arange(nS) - t + nS / 2) % nS - nS / 2
        w = np.exp(-0.5 * (d / sigma) ** 2)
        w /= w.sum()
        dev = (w @ X[:, vi] - mu[vi]) / np.sqrt((w ** 2).sum())  # effective blend: shared modes stay visible
        rgb = base.copy()
        c = lut[np.clip(np.round((dev / lim + 1) * 127.5), 0, 255).astype(int)]
        rgb[ra, rb] = c
        rgb[rb, ra] = c
        im.set_data(rgb)
        dl = (w @ X[:, lines_v] - mu[lines_v]) / np.sqrt((w ** 2).sum())
        a = np.clip(np.abs(dl) / lim, 0, 1)
        cols = mpl.colormaps['RdBu_r'](np.clip(dl / lim / 2 + 0.5, 0, 1))
        cols[:, 3] = 0.1 + 0.8 * a
        order = np.argsort(a)
        for k in ('sag', 'axi'):
            lc[k].set_segments(seg(lines_v[order], k))
            lc[k].set_color(cols[order])
            lc[k].set_linewidth(0.5 + 2.4 * a[order])
        idx = np.flatnonzero(np.abs(d) <= 2 * sigma)
        win.set_offsets(pcp[idx])
        cur.set_offsets(pcp[[int(t)]])
        ptxt.set_text(f'subjects {max(1, int(t - 2 * sigma)) :,}–{min(nS, int(t + 2 * sigma)):,} of {nS:,} (blended)')
        frames.append(fig_to_image(fig, dpi=100))
    plt.close(fig)
    write_gif([f.resize((1280, 720), Image.LANCZOS) for f in frames], 'intro_variable_edges.gif', fps, mp4=False)
    write_gif(frames, 'intro_variable_edges.gif', fps, gif=False)  # MP4 at full 1920x1080
    frames[len(frames) // 3].save(OUT / 'intro_variable_edges_still.png')
    save(OUT / 'intro_variable_edges_still.png', 'intro_variable_edges_still.png')


def part_backbone(n_lines=350):
    """Static companion to the top-20% panel: the stable backbone (strongest low-variability edges) on a glass brain."""
    from matplotlib.collections import LineCollection
    L, N, C = hf.region_info()
    X, pairs, mu, sd, top, pc, path = cohort_path()
    del X
    Co = np.asarray(C, float)
    o = hf.network_order(N)
    sil = vw.silhouettes(Co[o])
    stab = np.flatnonzero(sd <= np.quantile(sd, 0.5))
    lines = stab[np.argsort(mu[stab])[::-1][:n_lines]]
    lines = lines[np.argsort(mu[lines])]  # strongest drawn last
    use_style('slides')
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 3.3), gridspec_kw=dict(wspace=0.02, width_ratios=[sil['sag']['w'] / sil['sag']['h'],
                                                                                    sil['axi']['w'] / sil['axi']['h']]))
    norm = mpl.colors.Normalize(float(mu[lines].min()), float(mu[lines].max()))
    cmap = mpl.colormaps['Reds']
    for ax, view in zip(axes, ('sag', 'axi')):
        S_ = sil[view]
        ext = (S_['h0'], S_['h0'] + S_['w'], S_['v1'] - S_['h'], S_['v1'])
        m = S_['mask']
        rgba = np.zeros(m.shape + (4,)); rgba[m == 1] = (0.955, 0.955, 0.955, 1); rgba[m == 2] = (0.67, 0.67, 0.67, 1)
        ax.imshow(rgba, extent=ext, interpolation='bilinear')
        h, v = (1, 2) if view == 'sag' else (0, 1)
        P, Q = Co[pairs[lines, 0]], Co[pairs[lines, 1]]
        segs = np.stack([np.c_[P[:, h], P[:, v]], np.c_[Q[:, h], Q[:, v]]], axis=1)
        cols = cmap(0.35 + 0.65 * norm(mu[lines]))
        cols[:, 3] = 0.55
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=0.9))
        ax.scatter(Co[:, h], Co[:, v], s=5, c=[hf.NET_COLORS.get(n, '#888') for n in N], alpha=0.7, lw=0)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect('equal'); ax.axis('off')
    axes[1].text(0.0, 0.5, 'L', transform=axes[1].transAxes, fontsize=14, color='0.4')
    axes[1].text(0.95, 0.5, 'R', transform=axes[1].transAxes, fontsize=14, color='0.4')
    fig.suptitle(f'Stable backbone: {n_lines} strongest low-variability edges', fontsize=16, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, 'intro_stable_backbone.png')
    plt.close(fig)


# ------------------------------------------------------------------------------------------------- cohorts
def part_cohorts():
    L, N, _ = hf.region_info()
    o = hf.network_order(N)
    No = N[o]
    mats = {k: load_connectome(parcellation='S456', dataset=k, measure='FC', omit_subcortical=False, hemisphere='both') for k in COHORTS}
    iu = np.triu_indices(len(N), 1)
    ok = np.isfinite(mats['UKBB'][iu]) & np.isfinite(mats['HCP'][iu])
    r = np.corrcoef(mats['UKBB'][iu][ok], mats['HCP'][iu][ok])[0, 1]
    use_style('slides')
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2))
    for ax, (k, (name, n, age)) in zip(axes, COHORTS.items()):
        Mo = np.array(mats[k], float)[np.ix_(o, o)]
        np.fill_diagonal(Mo, 0)
        im = ax.imshow(Mo, cmap=FC_CMAP, vmin=-FC_LIM, vmax=FC_LIM, interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        hf.add_group_bars(ax, No, hf.NET_COLORS, sides=('left', 'top'), width=0.03)
        ax.set_title(name, fontsize=20, fontweight='bold', pad=18)
        ax.text(0.5, -0.06, f'n = {n:,}, mean age {age}', transform=ax.transAxes, ha='center', va='top', fontsize=15, color='0.3')
    cax = fig.add_axes([0.93, 0.3, 0.012, 0.4])
    cb = fig.colorbar(im, cax=cax, ticks=[-FC_LIM, 0, FC_LIM])
    cb.set_label('FC (r)', fontsize=14)
    fig.suptitle(f'Population FC replicates across cohorts (edge-wise r = {r:.2f})', fontsize=21, y=0.99)
    fig.subplots_adjust(left=0.03, right=0.91, top=0.84, bottom=0.08, wspace=0.12)
    save(fig, 'intro_cohorts_fc.png')
    print(f'UKBB vs HCP population FC: r = {r:.3f}', flush=True)


def main(a):
    for variant in (a.variants if {'regions', 'bold'} & set(a.parts) else []):
        R = choose_regions(variant)
        print(json.dumps(R), flush=True)
        if 'bold' in a.parts:
            part_bold(R)
    if 'population' in a.parts:
        part_population()
    if 'waves' in a.parts:
        part_waves()
    if 'mean' in a.parts:
        part_mean()
    if 'cohorts' in a.parts:
        part_cohorts()
    if 'backbone' in a.parts:
        part_backbone()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--parts', nargs='+', default=['regions', 'bold', 'population', 'waves', 'mean', 'cohorts'])
    p.add_argument('--variants', nargs='+', default=['schaefer', 'sa'], help='ROI sets for the BOLD animation')
    main(p.parse_args())
