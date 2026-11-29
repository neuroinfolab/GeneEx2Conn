"""'Repeat for each null' reel: CGE-distance curves (left) | one brain morphing through each spin (right).

Intro: the folded true brain inflates. Then one cycle per spin row (then the worst spin, --bogus, in red): inflated true brain -> sphere -> that row's exact
rotation (graticule turns with the data) -> Vasa parcel reassignment -> back onto the inflated brain as the null. On the
left, that null's cubic fit lights up over the true brain (black) and 10k spins (faint); finished nulls stay orange, so the
top 10 build up. Later cycles run faster (--later-speed).

  figures/slide/anim/<map>/<name>.{mp4,gif}   1920 x 1080
Needs cache/sphere/spins.npz (spin_geometry.py) and cache/null_curves_full_bin5mm_archivebins.npz
(null_curves.py --space full --bin-mm 5 --archive-bins: all-PC CGE on the ranking's own bins).
Run from the repo root in vformer_env (sbatch for the full reel, ~15 min):
  bash notebooks/NI_talk/01_distance_trends/scripts/spin_reel.sh --rows 0 1 2 3 4 5 6 7 8 9 --name reel_rows0-9
"""
import argparse
import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from numpy.polynomial import polynomial as Pn  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy.spatial.transform import Rotation, Slerp  # noqa: E402

import spin_render as sr  # noqa: E402
from _shared.style import use_style  # noqa: E402

TRUE_C, SEL_C, REST_C = '#111111', '#F28E2B', '#E3AFA8'  # true brain | top 10 nulls | 10k spins (muted)
BAD_C = '#B2182B'  # the worst-ranked spin (shown after the top 10 as a rejected null)
W, H = 1920, 1080
CURVE_BOX, BRAIN_BOX = (850, 715), (842, 648)  # px on the 1920 x 1080 canvas
CURVE_C, BRAIN_C = (450, 565), (1480, 585)  # box centres (gap between curve and brain)
TITLE_Y, CBAR_Y = 205, 935  # title baseline above the brain | colourbar centre below it
FS = dict(axis=29, tick=26, legend=28, cbar=27, cbar_tick=24, title=54, sub=36)  # text sizes (curve pt, title px)
SUB_DY = 56  # subtitle offset below the title (px)


def fig_img(fig):
    buf = io.BytesIO()
    fig.savefig(buf, dpi=100, facecolor='white')
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert('RGB')


def curve_frame(Z, rest, done, cur, alpha_cur=1.0, cur_color=SEL_C, bad=None):
    """Cubic fits (overlay_fits.png style): 10k spins faint, finished top-10 nulls orange, current null thick, true black."""
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    fig.subplots_adjust(left=0.18, right=0.97, bottom=0.16, top=0.96)
    xg = np.linspace(0, Z['edges'][-1], 300)
    fit = lambda p: Pn.polyval(xg, p)  # noqa: E731
    for i in rest:
        ax.plot(xg, fit(Z['null_poly'][i]), color=REST_C, lw=0.6, alpha=0.25, zorder=1)
    for i in done:
        ax.plot(xg, fit(Z['null_poly'][i]), color=SEL_C, lw=3.0, zorder=3)
    if cur is not None and alpha_cur > 0:
        glow = [pe.Stroke(linewidth=w, foreground=cur_color, alpha=g * alpha_cur)  # soft halo while the null is added
                for w, g in ((40, 0.08), (30, 0.12), (21, 0.18), (13, 0.30))]
        ax.plot(xg, fit(Z['null_poly'][cur]), color=cur_color, lw=5.2, alpha=alpha_cur, zorder=4, solid_capstyle='round',
                path_effects=glow + [pe.Stroke(linewidth=7.0, foreground='white', alpha=alpha_cur), pe.Normal()])
    if bad is not None:  # the rejected worst spin, kept on the end card
        ax.plot(xg, fit(Z['null_poly'][bad]), color=BAD_C, lw=3.2, ls='--', zorder=4)
    ax.plot(xg, fit(Z['true_poly']), color=TRUE_C, lw=4.6, zorder=5)
    ax.set_xlim(0, Z['edges'][-1]), ax.set_ylim(-0.65, 1.05)
    ax.set_xticks([0, 50, 100, 150]), ax.set_yticks([-0.5, 0, 0.5, 1])
    ax.set_xlabel('Distance (mm)', fontsize=FS['axis']), ax.set_ylabel('CGE (r)', fontsize=FS['axis'])
    ax.tick_params(labelsize=FS['tick'])
    h = [Line2D([], [], color=TRUE_C, lw=4.6, label='True brain'), Line2D([], [], color=SEL_C, lw=3.6, label='Top 10 nulls'),
         Line2D([], [], color=REST_C, lw=2.5, label='10k spins')]
    if bad is not None or cur_color == BAD_C:
        h.append(Line2D([], [], color=BAD_C, lw=3.2, ls='--', label='Worst spin'))
    ax.legend(handles=h, loc='upper right', fontsize=FS['legend'], handlelength=1.5, labelspacing=0.35)
    return fig_img(fig)


def colorbar_img(z):
    """Horizontal colourbar for the brain map (low | cmap | high, label above), as an RGB image."""
    fig = plt.figure(figsize=(6.6, 1.5))
    cax = fig.add_axes([0.15, 0.14, 0.70, 0.22])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=str(z['cmap']), norm=plt.Normalize(float(z['vmin']), float(z['vmax']))),
                      cax=cax, orientation='horizontal')
    cb.set_ticks([]), cb.outline.set_visible(False)
    cax.text(-0.03, 0.5, 'Low', transform=cax.transAxes, ha='right', va='center', fontsize=FS['cbar_tick'])
    cax.text(1.03, 0.5, 'High', transform=cax.transAxes, ha='left', va='center', fontsize=FS['cbar_tick'])
    cax.set_title('SST expression', fontsize=FS['cbar'], pad=10)
    return fig_img(fig)


def fit_into(img, w, h):
    s = min(w / img.width, h / img.height)
    return img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)


def paste_center(canvas, img, cx, cy):
    canvas.paste(img, (int(cx - img.width / 2), int(cy - img.height / 2)))


def font(sz, bold=False):
    try:
        return ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf', sz)
    except OSError:
        return ImageFont.load_default()


def main(a):
    t0 = time.time()
    use_style('slides')
    z = np.load(a.map, allow_pickle=True)
    spins = np.load(sr.SPH / 'spins.npz')
    Z = dict(np.load(sr.CH / 'cache' / f'null_curves_{a.curves}.npz'))
    h = sr.Hemi(z, subdiv=a.subdiv)
    sc = sr.Scene(h, size=(1300, 1000))
    sc.camera('lateral')
    rng = np.random.default_rng(0)
    rest = rng.choice(np.arange(10, len(Z['null_mean'])), 250, replace=False)
    title_f, sub_f = font(FS['title'], True), font(FS['sub'])
    cbar = colorbar_img(z)
    frames = []

    def brain(pts, rgb, g=0.0, Rt=np.eye(3)):
        sc.set_points(pts), sc.set_rgb(rgb), sc.set_grid(g, Rt)
        return fit_into(Image.fromarray(sc.shot()), *BRAIN_BOX)  # full frame (no crop): no jitter between frames

    def emit(bimg, cimg, title, sub, accent):  # accent: False (neutral) or a title colour
        cv = Image.new('RGB', (W, H), 'white')
        paste_center(cv, fit_into(cimg, *CURVE_BOX), *CURVE_C)
        paste_center(cv, bimg, *BRAIN_C)
        d = ImageDraw.Draw(cv)
        paste_center(cv, cbar, BRAIN_C[0], CBAR_Y)
        d.text((BRAIN_C[0], TITLE_Y), title, fill=(SEL_C if accent is True else accent) if accent else '#222222',
               font=title_f, anchor='mm')
        if sub:
            d.text((BRAIN_C[0], TITLE_Y + SUB_DY), sub, fill='#555555', font=sub_f, anchor='mm')
        frames.append(cv)

    def steps(sec, speed):
        m = max(int(round(sec * a.fps * speed)), 2)
        return [i / (m - 1) for i in range(m)]

    # intro: folded true brain -> inflated
    curve0 = curve_frame(Z, rest, [], None)
    for _ in steps(0.9, 1):
        emit(brain(h.fold, h.true_rgb), curve0, 'True brain', '', False)
    for t in steps(1.2, 1):
        e = sr.ease(t)
        emit(brain((1 - e) * h.fold + e * h.inf, h.true_rgb), curve0, 'True brain', '', False)
    done, curve_prev = [], curve0
    cycle = list(a.rows) + ([a.bogus] if a.bogus is not None else [])
    bad = None
    for k, row in enumerate(cycle):
        sp = 1.0 if k == 0 else a.later_speed
        is_bad = a.bogus is not None and k == len(a.rows)
        col_ = BAD_C if is_bad else True
        R, perm = sr.spin(spins, row)
        col, order = sr.vasa_order(h.centroids, R)
        assert (col == perm[:200]).all(), 'Vasa order does not reproduce the stored spin'
        slerp = Slerp([0, 1], Rotation.from_matrix([np.eye(3), R.T]))
        nul = h.null_rgb(perm)
        rot_end = h.rotated_rgb(R)
        when = np.empty(200)
        when[order] = np.linspace(0, 1, 200)
        title = f'Null rank: {row + 1:,}' + (' (rejected)' if is_bad else '')
        ang = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
        sub = f'Rotation {ang:.0f}°, then local parcel reassignment'
        cur = [curve_frame(Z, rest, done, row, a_, BAD_C if is_bad else SEL_C)  # fade-in levels for the current fit
               for a_ in np.linspace(0, 1, 6)]
        for t in steps(0.9, sp):  # inflated -> sphere, graticule fades in at the end
            e = sr.ease(t)
            emit(brain((1 - e) * h.inf + e * h.sph, h.true_rgb, max(0, (t - 0.6) / 0.4)), curve_prev, title, sub, col_)
        for t in steps(a.rot_s, sp):  # exact rotation
            Rt = slerp([sr.ease(t)]).as_matrix()[0].T
            emit(brain(h.sph, h.rotated_rgb(Rt), 1, Rt), curve_prev, title, sub, col_)
        for t in steps(a.snap_s, sp):  # Vasa reassignment in greedy order; the null's fit fades in
            av = sr.ease(np.clip((t - 0.1 - 0.7 * when) / 0.2, 0, 1))
            av = np.where(h.lab >= 0, av[np.maximum(h.lab, 0)], 1.0)[:, None]
            emit(brain(h.sph, h.with_border((1 - av) * rot_end + av * nul, sr.ease(t / 0.1)), 1 - t, R),
                 cur[int(round(sr.ease(t) * 5))], title, sub, col_)
        for t in steps(0.9, sp):  # sphere -> null brain
            e = sr.ease(t)
            emit(brain((1 - e) * h.sph + e * h.inf, h.with_border(nul, 1 - e)), cur[-1], title, sub, col_)
        null_brain = brain(h.inf, nul)
        for _ in steps(a.hold_s, sp):
            emit(null_brain, cur[-1], title, sub, col_)
        if is_bad:
            bad = row
        else:
            done.append(row)
        curve_prev = curve_frame(Z, rest, done, None, bad=bad)
        if k < len(cycle) - 1:  # back to the true map for the next spin
            for t in steps(0.4, sp):
                e = sr.ease(t)
                emit(brain(h.inf, (1 - e) * nul + e * h.true_rgb), curve_prev if e > 0.5 else cur[-1], title, sub, col_)
        print(f'row {row} done ({time.time() - t0:.0f} s, {len(frames)} frames)', flush=True)
    for _ in steps(1.8, 1):
        emit(null_brain, curve_prev, f'Top {len(a.rows)} nulls', 'of 10k spins, ranked by curve-fit error and spin cost',
             False)
    out = sr.CH / 'figures' / 'slide' / 'anim' / Path(a.map).stem / (a.name or f'reel_rows{"_".join(map(str, a.rows))}')
    sr.write_movie(frames, out, a.fps)
    sr.T['total'] = time.time() - t0
    print('timings (s): ' + ', '.join(f'{k} {v:.1f}' for k, v in sr.T.items()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--map', default=str(sr.CH / 'cache' / 'maps' / 'sa_gene.npz'))
    ap.add_argument('--rows', type=int, nargs='+', default=list(range(10)))
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--rot-s', type=float, default=1.4)
    ap.add_argument('--snap-s', type=float, default=1.1)
    ap.add_argument('--hold-s', type=float, default=0.7)
    ap.add_argument('--later-speed', type=float, default=0.75, help='duration factor for cycles after the first')
    ap.add_argument('--subdiv', type=int, default=1)
    ap.add_argument('--curves', default='full_bin5mm_archivebins', help='cache/null_curves_<this>.npz')
    ap.add_argument('--name', help='output name (default reel_rows<r1>_<r2>...)')
    ap.add_argument('--bogus', type=int, default=9999, help='spin row shown last as a rejected null (-1: none)')
    args = ap.parse_args()
    args.bogus = None if args.bogus < 0 else args.bogus
    main(args)
