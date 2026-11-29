"""Cross-cohort FC: streamlined static comparison and an animation through individual subjects.

  single     one GIF per cohort (<cohort>/matrix_views/population_fc_subjects.gif): the matrix at exactly 2x its 456 px
             (crisp), cycling the same 1,000 subjects, high resolution; GIF only (ffmpeg, fixed palette, streamed)
  static     Human Connectome Project-YA | UK Biobank population FC (network order, no network lines or labels), cohort
             (n = ...) titles, demographics, edge-wise r between the population matrices, colourbar -0.8 to 0.8
  animation  1,000 randomly sampled subjects per cohort cycling side by side (seed 0), each with its edge-wise r to its own
             cohort's population mean: individual variance around a stable population pattern. GIF + MP4.

Individual FC: GeneEx2Conn_data HCP1200/HCP1200_fMRI/npy and Penn_UKBB_data/npy/S456 (connectomes_upper, masks, upper
triangle index map); population FC and demographics as in population_fc.py. Frames are composed with numpy / PIL on a
template drawn once in matplotlib (fast: no per-frame matplotlib).

Outputs (figures/intro_fc/): cohorts_fc_static.png (400 dpi), cohorts_fc_subjects.gif, cohorts_fc_subjects.mp4

  bash notebooks/NI_talk/08_viewers/scripts/cohort_fc.sh [--parts static animation] [--n 1000] [--fps 12]
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import population_fc as pf  # noqa: E402

FIG = pf.FIG
CACHE_TMP = pf.CACHE
NAMES = {'UKBB': 'UK Biobank', 'HCP': 'Human Connectome Project-YA'}
IND = {'UKBB': pf.DATA / 'Penn_UKBB_data' / 'npy' / 'S456', 'HCP': pf.DATA / 'HCP1200' / 'HCP1200_fMRI' / 'npy'}
ORDER = ['HCP', 'UKBB']
W, H = 12.4, 6.6
TIMES = []


def timed(step, fn, *a, **k):
    t = time.perf_counter()
    out = fn(*a, **k)
    TIMES.append((step, time.perf_counter() - t))
    print(f'  {step}: {TIMES[-1][1]:.2f} s', flush=True)
    return out


def layout():
    """Figure-fraction boxes shared by the static figure and the animation template."""
    my, mh = 0.20, 0.62
    mw = mh * H / W
    xs = [0.035, 0.035 + mw + 0.2]
    return my, mh, mw, xs


def template(demo, r, title_extra=None, matrices=None, net=None, order=None, title_pad=12):
    """Static figure; with matrices=None the matrix axes are left empty (animation template) and their pixel boxes
    are returned."""
    my, mh, mw, xs = layout()
    with plt.rc_context(pf.RC):
        fig = plt.figure(figsize=(W, H), facecolor='white')
        axes = []
        for x, k in zip(xs, ORDER):
            d = demo[k]
            ax = fig.add_axes([x, my, mw, mh])
            if matrices is not None:
                im = ax.imshow(matrices[k][np.ix_(order, order)], cmap=pf.FC_CMAP, vmin=-pf.FC_LIM, vmax=pf.FC_LIM,
                               interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(1.6); s.set_color('k')
            ax.set_title(f'{NAMES[k]}\n(n = {d["n"]:,})', fontweight='bold', fontsize=21, pad=title_pad, linespacing=1.15)
            f_, m_ = pf.sex_counts(d)
            ax.text(0.5, -0.04, f'Age {d["age_mean"]:.0f} ± {d["age_sd"]:.0f} years  ·  range {d["age_min"]}–{d["age_max"]}',
                    transform=ax.transAxes, ha='center', va='top', fontsize=16, fontweight='bold', color='0.15')
            ax.text(0.5, -0.135, f'{f_:,} female / {m_:,} male  ({d["female"]:.0f}% female)', transform=ax.transAxes,
                    ha='center', va='top', fontsize=15, color='0.25')
            axes.append(ax)
        x0, x1 = xs[0] + mw + 0.015, xs[1] - 0.015
        mid, yc = (x0 + x1) / 2, my + mh / 2
        fig.add_artist(matplotlib.patches.FancyArrowPatch((x0, yc), (x1, yc), transform=fig.transFigure, arrowstyle='<|-|>',
                                                          mutation_scale=26, color='0.25', lw=2.4, shrinkA=0, shrinkB=0))
        fig.text(mid, yc + 0.03, f'r = {r:.2f}', ha='center', va='bottom', fontsize=24, fontweight='bold')
        fig.text(mid, yc - 0.03, 'population FC,\nedge-wise', ha='center', va='top', fontsize=13, color='0.3', linespacing=1.2)
        sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(-pf.FC_LIM, pf.FC_LIM), cmap=pf.FC_CMAP)
        pos = axes[-1].get_position()
        cax = fig.add_axes([pos.x1 + 0.018, pos.y0 + 0.2 * pos.height, 0.013, 0.6 * pos.height])
        cb = fig.colorbar(sm, cax=cax, ticks=[-pf.FC_LIM, -0.4, 0, 0.4, pf.FC_LIM])
        cb.ax.tick_params(length=3, width=0.8, labelsize=12); cb.outline.set_linewidth(0.8)
        cb.set_label('Functional connectivity (r)', fontsize=13, labelpad=8)
        if title_extra:
            for ax, txt in zip(axes, title_extra):
                ax.text(0.5, 1.005, '', transform=ax.transAxes)
    return fig, axes


def population_r(mats):
    iu = np.triu_indices(456, 1)
    a, b = mats['UKBB'][iu], mats['HCP'][iu]
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


# ------------------------------------------------------------------------------------------------- static
def part_static(mats, demo, r, net, order):
    fig, _ = template(demo, r, matrices=mats, net=net, order=order)
    out = FIG / 'cohorts_fc_static.png'
    timed('static: save (400 dpi)', fig.savefig, out, dpi=400, facecolor='white')
    plt.close(fig)
    print(f'wrote {out.relative_to(pf.CH8)}')


# ------------------------------------------------------------------------------------------------- animation
def subjects(k, n, rng, pop, order, chunk=100, return_sel=False):
    """n random subjects as uint8 colour indices (n, 456, 456) in network order (masked edges -> 0 r), plus each subject's
    edge-wise r with its cohort's population mean. Chunked, so peak memory stays well under 1 GB."""
    d = IND[k]
    X = np.load(d / 'connectomes_upper.npy', mmap_mode='r')
    Mk = np.load(d / 'masks.npy', mmap_mode='r')
    tri = np.load(d / 'upper_triangle_index_map.npy', allow_pickle=True).item()
    pairs = np.array(list(tri.keys())); cols = np.array(list(tri.values()))
    sel = np.sort(rng.choice(X.shape[0], n, replace=False))
    p = pop[pairs[:, 0], pairs[:, 1]].astype(np.float64)
    inv = np.argsort(order)  # parcel -> position in network order
    ri, rj = inv[pairs[:, 0]], inv[pairs[:, 1]]
    idx = np.full((n, 456, 456), 127, np.uint8)  # 127 ~ r = 0 (diagonal / missing)
    rs = np.empty(n)
    for s in range(0, n, chunk):
        V = np.asarray(X[sel[s:s + chunk]], np.float32)[:, cols]
        ok = np.asarray(Mk[sel[s:s + chunk]], bool)[:, cols] & np.isfinite(V)
        for j in range(len(V)):
            m = ok[j]
            rs[s + j] = np.corrcoef(V[j][m], p[m])[0, 1]
        q = np.clip(((np.where(ok, V, 0) + pf.FC_LIM) / (2 * pf.FC_LIM) * 255).round(), 0, 255).astype(np.uint8)
        idx[s:s + len(V), ri, rj] = q
        idx[s:s + len(V), rj, ri] = q
    return (idx, rs, sel) if return_sel else (idx, rs)


def part_animation(mats, demo, r, net, order, n, fps, width, gif_width):
    from PIL import Image, ImageDraw, ImageFont
    rng = np.random.default_rng(0)
    S, rs = {}, {}
    for k in ORDER:
        S[k], rs[k] = timed(f'animation: load {n} {k} subjects', subjects, k, n, rng, mats[k], order)
    # template drawn once
    fig, axes = template(demo, r, title_pad=40)
    dpi = width / W
    fig.set_dpi(dpi)
    fig.canvas.draw()
    base = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    hpx = base.shape[0]
    boxes = []
    for ax in axes:
        bb = ax.get_window_extent()
        boxes.append((int(round(bb.x0)) + 2, int(round(bb.x1)) - 2, hpx - int(round(bb.y1)) + 2, hpx - int(round(bb.y0)) - 2))
    plt.close(fig)
    lut = (plt.get_cmap(pf.FC_CMAP)(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    font = ImageFont.truetype(matplotlib.font_manager.findfont('Nimbus Sans'), int(14 * dpi / 72))
    # fixed GIF palette: the colormap (sampled) + greys incl. pure white and black -> no grey cast, no per-frame palette
    palcols = np.vstack([lut[::2], np.linspace(0, 255, 127).round().astype(np.uint8)[:, None].repeat(3, 1), [[255, 255, 255]]])
    pal_img = Image.new('P', (1, 1))
    pal_img.putpalette(palcols[:256].ravel().tolist())

    def frame(i):
        img = base.copy()
        for (x0, x1, y0, y1), k in zip(boxes, ORDER):
            img[y0:y1, x0:x1] = np.asarray(Image.fromarray(lut[S[k][i]]).resize((x1 - x0, y1 - y0), Image.NEAREST))
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        for (x0, x1, y0, y1), k in zip(boxes, ORDER):
            label = f'subject {i + 1:,} / {n:,}  ·  r with population mean {rs[k][i]:.2f}'
            w = dr.textlength(label, font=font)
            dr.text(((x0 + x1) / 2 - w / 2, y0 - int(1.25 * font.size)), label, fill=(55, 55, 55), font=font)
        return im

    mp4, gif = FIG / 'cohorts_fc_subjects.mp4', FIG / 'cohorts_fc_subjects.gif'
    w_, h_ = base.shape[1] - base.shape[1] % 2, base.shape[0] - base.shape[0] % 2
    gw = gif_width
    gh = round(base.shape[0] * gw / base.shape[1])
    t = time.perf_counter()
    proc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w_}x{h_}',
                             '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '28',
                             '-preset', 'medium', str(mp4)], stdin=subprocess.PIPE)
    gif_frames = []
    for i in range(n):
        im = frame(i)
        proc.stdin.write(np.asarray(im)[:h_, :w_].tobytes())
        gif_frames.append(im.resize((gw, gh), Image.LANCZOS).quantize(palette=pal_img, dither=Image.Dither.NONE))
    proc.stdin.close(); proc.wait()
    TIMES.append(('animation: compose + MP4', time.perf_counter() - t))
    print(f'  animation: compose {n} frames + write MP4: {TIMES[-1][1]:.2f} s  ({mp4.stat().st_size / 1e6:.1f} MB)', flush=True)
    t = time.perf_counter()
    gif_frames[0].save(gif, save_all=True, append_images=gif_frames[1:], duration=int(1000 / fps), loop=0, optimize=False)
    TIMES.append(('animation: write GIF', time.perf_counter() - t))
    print(f'  animation: write GIF: {TIMES[-1][1]:.2f} s  ({gif.stat().st_size / 1e6:.1f} MB)', flush=True)
    print(f'wrote {mp4.relative_to(pf.CH8)} ({w_} px), {gif.relative_to(pf.CH8)} ({gw} px)  ({n} frames at {fps} fps = {n / fps:.0f} s)')
    print(f'  r with population mean: ' + ', '.join(f'{k} {np.median(rs[k]):.2f} (IQR {np.percentile(rs[k], 25):.2f}–'
                                                     f'{np.percentile(rs[k], 75):.2f})' for k in ORDER))


def gif_palette(lut):
    """Fixed GIF palette: the colormap (sampled) + greys incl. pure white and black (no grey cast, no flicker)."""
    cols = np.vstack([lut[::2], np.linspace(0, 255, 127).round().astype(np.uint8)[:, None].repeat(3, 1), [[255, 255, 255]]])
    return cols[:256].astype(np.uint8)


def gif_writer(out, w, h, fps, palette):
    """Stream RGB frames into ffmpeg -> GIF with our fixed palette (constant memory, unlike PIL's save_all)."""
    from PIL import Image
    pal = CACHE_TMP / 'gif_palette.png'
    pal.parent.mkdir(parents=True, exist_ok=True)
    full = np.vstack([palette, np.repeat(palette[-1:], 256 - len(palette), 0)]) if len(palette) < 256 else palette[:256]
    Image.fromarray(full.reshape(16, 16, 3)).save(pal)
    return subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
                             '-r', str(fps), '-i', '-', '-i', str(pal), '-lavfi', 'paletteuse=dither=none', '-loop', '0', str(out)],
                            stdin=subprocess.PIPE)


def path_order(idx, n_edges=20000, seed=0):
    """Order subjects on a smooth closed path: angle on the first two PCs of their (sub-sampled) edge vectors, so
    neighbours in the animation have similar connectomes."""
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(idx.shape[1], 1)
    e = rng.choice(len(iu[0]), n_edges, replace=False)
    X = idx[:, iu[0][e], iu[1][e]].astype(np.float32)
    X -= X.mean(0)
    U, sv, _ = np.linalg.svd(X, full_matrices=False)
    return np.argsort(np.arctan2(U[:, 1] * sv[1], U[:, 0] * sv[0]))


def blended(idx, i, sigma):
    """Frame i: Gaussian blend (along the closed path) of neighbouring subjects' colour indices."""
    if sigma <= 0:
        return idx[i]
    n = len(idx)
    k = int(np.ceil(3 * sigma))
    offs = np.arange(-k, k + 1)
    w = np.exp(-0.5 * (offs / sigma) ** 2); w /= w.sum()
    acc = np.zeros(idx.shape[1:], np.float32)
    for o, ww in zip(offs, w):
        acc += ww * idx[(i + o) % n]
    return np.clip(acc.round(), 0, 255).astype(np.uint8)


def part_single(mats, demo, order, n, fps, scale, sigma=1.5):
    """One GIF per cohort (figures/intro_fc/<cohort>/matrix_views/population_fc_subjects.gif): title (n), the matrix at
    exactly `scale` x its 456 px (nearest; crisp edges), subject counter + r with the population mean, demographics,
    colourbar. Same random subjects as the cross-cohort animation (seed 0, HCP drawn first)."""
    from PIL import Image, ImageDraw, ImageFont
    rng = np.random.default_rng(0)
    S, rs = {}, {}
    for k in ORDER:
        S[k], rs[k] = timed(f'single: load {n} {k} subjects', subjects, k, n, rng, mats[k], order)
        po = timed(f'single: {k} path order', path_order, S[k])
        S[k], rs[k] = S[k][po], rs[k][po]
    lut = (plt.get_cmap(pf.FC_CMAP)(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    pal = gif_palette(lut)
    side = 456 * scale
    dpi = 100
    pad_l, pad_r, pad_t, pad_b = 60, 260, 210, 170  # px around the matrix (title + subject line / cbar / demographics)
    Wp, Hp = side + pad_l + pad_r, side + pad_t + pad_b
    Wp, Hp = Wp + Wp % 2, Hp + Hp % 2
    for k in ORDER:
        d = demo[k]
        with plt.rc_context(pf.RC):
            fig = plt.figure(figsize=(Wp / dpi, Hp / dpi), dpi=dpi, facecolor='white')
            ax = fig.add_axes([pad_l / Wp, pad_b / Hp, side / Wp, side / Hp])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(2.2); sp.set_color('k')
            fig.text(0.5 * (pad_l + side / 2) / (Wp / 2) * 0 + (pad_l + side / 2) / Wp, 1 - 28 / Hp,
                     f'{NAMES[k]}\n(n = {d["n"]:,})', ha='center', va='top', fontsize=30, fontweight='bold', linespacing=1.15)
            f_, m_ = pf.sex_counts(d)
            fig.text((pad_l + side / 2) / Wp, (pad_b - 22) / Hp, f'Age {d["age_mean"]:.0f} ± {d["age_sd"]:.0f} years  ·  range '
                     f'{d["age_min"]}–{d["age_max"]}', ha='center', va='top', fontsize=24, fontweight='bold', color='0.15')
            fig.text((pad_l + side / 2) / Wp, (pad_b - 82) / Hp, f'{f_:,} female / {m_:,} male  ({d["female"]:.0f}% female)',
                     ha='center', va='top', fontsize=22, color='0.25')
            sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(-pf.FC_LIM, pf.FC_LIM), cmap=pf.FC_CMAP)
            cax = fig.add_axes([(pad_l + side + 30) / Wp, (pad_b + 0.2 * side) / Hp, 26 / Wp, 0.6 * side / Hp])
            cb = fig.colorbar(sm, cax=cax, ticks=[-pf.FC_LIM, -0.4, 0, 0.4, pf.FC_LIM])
            cb.ax.tick_params(length=5, width=1.2, labelsize=19); cb.outline.set_linewidth(1.2)
            cb.set_label('Functional connectivity (r)', fontsize=21, labelpad=12)
            fig.canvas.draw()
            base = np.asarray(fig.canvas.buffer_rgba())[:Hp, :Wp, :3].copy()
            plt.close(fig)
        y0 = pad_t
        x0 = pad_l
        font = ImageFont.truetype(matplotlib.font_manager.findfont('Nimbus Sans'), 22)
        small = ImageFont.truetype(matplotlib.font_manager.findfont('Nimbus Sans'), 17)
        out = FIG / k / 'matrix_views' / 'population_fc_subjects.gif'
        out.parent.mkdir(parents=True, exist_ok=True)
        t = time.perf_counter()
        proc = gif_writer(out, Wp, Hp, fps, pal)
        for i in range(n):
            img = base.copy()
            img[y0:y0 + side, x0:x0 + side] = lut[blended(S[k], i, sigma)].repeat(scale, 0).repeat(scale, 1)  # integer upscale
            im = Image.fromarray(img)
            dr = ImageDraw.Draw(im)
            dr.rectangle([x0 - 2, y0 - 2, x0 + side + 1, y0 + side + 1], outline=(0, 0, 0), width=3)  # frame on top of the tile
            label = f'subject {i + 1:,} / {n:,}  ·  r with population mean {rs[k][i]:.2f}'
            w = dr.textlength(label, font=font)
            dr.text((x0 + side / 2 - w / 2, y0 - 36), label, fill=(55, 55, 55), font=font)
            if sigma > 0:  # the blend is a visual device: say so
                note = 'subjects ordered by similarity; each frame blends its nearest neighbours'
                wn = dr.textlength(note, font=small)
                dr.text((x0 + side / 2 - wn / 2, y0 - 64), note, fill=(120, 120, 120), font=small)
            proc.stdin.write(np.asarray(im).tobytes())
        proc.stdin.close(); proc.wait()
        TIMES.append((f'single: {k} GIF', time.perf_counter() - t))
        print(f'  single: {k} compose + write GIF: {TIMES[-1][1]:.2f} s  ({out.stat().st_size / 1e6:.1f} MB, {Wp}x{Hp} px)', flush=True)
        print(f'wrote {out.relative_to(pf.CH8)}')


def main(a):
    t0 = time.perf_counter()
    A, net, order = pf.networks()
    mats = timed('load population FC', lambda: {k: pf.population(k) for k in ORDER})
    demo = timed('demographics', pf.demographics)
    r = population_r(mats)
    if 'static' in a.parts:
        part_static(mats, demo, r, net, order)
    if 'single' in a.parts:
        part_single(mats, demo, order, a.n, a.fps, a.scale, a.sigma)
    if 'animation' in a.parts:
        part_animation(mats, demo, r, net, order, a.n, a.fps, a.width, a.gif_width)
    print(f'  total: {time.perf_counter() - t0:.2f} s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--parts', nargs='+', default=[], choices=['static', 'single', 'animation'],
                    help='superseded by cohort_panels.py (matched PNG / GIF canvases); kept for its loaders and GIF helpers')
    ap.add_argument('--sigma', type=float, default=1.5, help='single GIFs: Gaussian blend width along the subject path (0 = raw)')
    ap.add_argument('--scale', type=int, default=2, help='single GIFs: matrix drawn at scale x 456 px (nearest)')
    ap.add_argument('--n', type=int, default=300)  # slide-embeddable GIF size
    ap.add_argument('--fps', type=int, default=6)
    ap.add_argument('--width', type=int, default=1600, help='MP4 frame width (px)')
    ap.add_argument('--gif-width', type=int, default=960, help='GIF frame width (px; GIFs of individual FC compress poorly)')
    main(ap.parse_args())
