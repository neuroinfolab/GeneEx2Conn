"""Per-cohort FC panels for the slides: the mean PNG and the subject GIF share one canvas, so the GIF overlays the PNG.

One layout (inches) drives both: title "<cohort> (n = ...)", Schaefer / Yeo-7 colour strip with network names, the matrix,
the colourbar, demographics below; a free spot under the colourbar holds "population average" (PNG) or the subject
counter (GIF). No within-network block lines in either. A separate Schaefer-400 figure has the
same canvas height, its three inflated views spanning exactly the matrix's vertical extent, network legend below.

  figures/intro_fc/<HCP|UKBB>/matrix_views/population_fc_mean.png      (400 dpi)
  figures/intro_fc/<HCP|UKBB>/matrix_views/population_fc_subjects.gif  (same aspect; matrix at scale x 456 px)
  figures/intro_fc/schaefer400_networks.png                            (same height, 400 dpi)
  figures/intro_fc/cohorts_fc.png + cohorts_fc_subjects.gif            (pair canvas: HCP | r | UKBB, matched aspect)

  bash notebooks/NI_talk/08_viewers/scripts/cohort_panels.sh [--parts mean gif schaefer] [--n 300] [--sigma 0.6] [--fps 6] [--scale 1]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import population_fc as pf  # noqa: E402
import cohort_fc as cf  # noqa: E402

FIG = pf.FIG
TITLES = {'HCP': 'Human Connectome Project-YA', 'UKBB': 'UK Biobank'}
# ---- shared layout (inches) ----
W, H = 8.0, 8.5              # canvas: x 80 dpi = 640 x 680 px exactly (GIF), so GIF and PNG share the exact aspect
S = 5.7                      # matrix side: 456 px at 80 dpi (scale 1)
MX, MY = 0.35, 1.25          # matrix lower-left
STRIP_GAP, STRIP_H = 0.07, 0.2
CB_X, CB_W = MX + S + 0.28, 0.24
TXT = dict(title=21, strip=15, demo_bold=17, demo=17, corner_png=19, cbar_ticks=18, cbar_label=20, corner=16, legend=17)
TIMES = []


def timed(step, fn, *a, **k):
    t = time.perf_counter()
    out = fn(*a, **k)
    TIMES.append((step, time.perf_counter() - t))
    print(f'  {step}: {TIMES[-1][1]:.2f} s', flush=True)
    return out


def frac(x, y, w=0.0, h=0.0):
    return [x / W, y / H, w / W, h / H]


def blocks(net, order):
    no = net[order]
    e = np.flatnonzero(np.r_[True, no[1:] != no[:-1], True])
    return [(no[a], a, b) for a, b in zip(e[:-1], e[1:])]


def panel(fig, Wf, k, mx, demo, net, order, M=None, lines=False, ystrip=False, demo_text=True):
    """One cohort panel at matrix lower-left (mx, MY) inches on a figure Wf inches wide: one-line title with n, Yeo strip
    with network names, the matrix (empty when M is None), demographics. Returns the matrix axes."""
    fr = lambda x, y, w=0.0, h=0.0: [x / Wf, y / H, w / Wf, h / H]  # noqa: E731
    d = demo[k]
    ax = fig.add_axes(fr(mx, MY, S, S))
    if M is not None:
        ax.imshow(M[np.ix_(order, order)], cmap=pf.FC_CMAP, vmin=-pf.FC_LIM, vmax=pf.FC_LIM, interpolation='nearest')
    ax.set_xlim(-0.5, 455.5); ax.set_ylim(455.5, -0.5)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(2.0); sp.set_color('k')
    bl = blocks(net, order)
    if lines and M is not None:
        for n, a, b in bl:
            ax.add_patch(matplotlib.patches.Rectangle((a - 0.5, a - 0.5), b - a, b - a, fill=False, lw=1.8, ec='k', zorder=3))
    st = fig.add_axes(fr(mx, MY + S + STRIP_GAP, S, STRIP_H))
    for n, a, b in bl:
        st.add_patch(matplotlib.patches.Rectangle((a - 0.5, 0), b - a, 1, color=pf.NET_COLORS[n], lw=0))
        if b - a >= 15:
            st.text((a + b - 1) / 2, 1.4, pf.NET_SHORT[n], ha='center', va='bottom', fontsize=TXT['strip'])
    st.set_xlim(-0.5, 455.5); st.set_ylim(0, 1); st.axis('off')
    if ystrip:  # the same strip along the y axis, colours only (left margin)
        ys = fig.add_axes(fr(mx - STRIP_GAP - STRIP_H, MY, STRIP_H, S))
        for n, a, b in bl:
            ys.add_patch(matplotlib.patches.Rectangle((0, a - 0.5), 1, b - a, color=pf.NET_COLORS[n], lw=0))
        ys.set_xlim(0, 1); ys.set_ylim(455.5, -0.5); ys.axis('off')
    cx = (mx + S / 2) / Wf
    fig.text(cx, (H - 0.45) / H, f'{TITLES[k]} (n = {d["n"]:,})', ha='center', va='top', fontsize=TXT['title'], fontweight='bold')
    if demo_text:
        fig.text(cx, (MY - 0.3) / H, f'Age {d["age_mean"]:.0f} ± {d["age_sd"]:.0f} years · range {d["age_min"]}–{d["age_max"]} · '
                 f'{d["female"]:.0f}% female', ha='center', va='top', fontsize=TXT['demo_bold'], fontweight='bold', color='0.15')
    return ax


def colorbar(fig, Wf, x):
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(-pf.FC_LIM, pf.FC_LIM), cmap=pf.FC_CMAP)
    cax = fig.add_axes([x / Wf, (MY + 0.3 * S) / H, CB_W / Wf, 0.62 * S / H])
    cb = fig.colorbar(sm, cax=cax, ticks=[-pf.FC_LIM, -0.4, 0, 0.4, pf.FC_LIM])
    cb.ax.tick_params(length=4, width=1, labelsize=TXT['cbar_ticks']); cb.outline.set_linewidth(1)
    cb.set_label('Functional connectivity (r)', fontsize=TXT['cbar_label'], labelpad=10)


def canvas(k, demo, net, order, M=None, lines=False, corner='population average', demo_text=True):
    """Single-cohort canvas. M=None leaves the matrix area empty (GIF template); returns (fig, matrix axes, corner xy in
    inches from the top-left, for per-frame text)."""
    with plt.rc_context(pf.RC):
        fig = plt.figure(figsize=(W, H), facecolor='white')
        ax = panel(fig, W, k, MX, demo, net, order, M, lines, ystrip=True, demo_text=demo_text)
        colorbar(fig, W, CB_X)
        corner_xy = (MX + S + 0.14, H - (MY + 0.24 * S))  # free space under the colourbar
        if corner:
            fig.text(corner_xy[0] / W, 1 - corner_xy[1] / H, corner, ha='left', va='top', fontsize=TXT['corner_png'],
                     fontweight='bold', color='0.25', linespacing=1.25)
    return fig, ax, corner_xy


# ---- pair layout (inches): HCP | r | UKBB | colourbar; x 80 dpi = 1280 x 680 px exactly ----
W2 = 16.0
PMX = {'HCP': MX, 'UKBB': MX + S + 2.3}
PCB_X = PMX['UKBB'] + S + 0.28
PMID = MX + S + 1.15  # centre of the middle column


def pair_canvas(demo, net, order, r, mats=None, corner='population\naverages'):
    """HCP | UKBB on one canvas, the edge-wise r between the population matrices in the middle column, colourbar right.
    Returns (fig, {cohort: matrix axes}, corner xy in inches from the top-left, centred, for per-frame text)."""
    with plt.rc_context(pf.RC):
        fig = plt.figure(figsize=(W2, H), facecolor='white')
        axes = {k: panel(fig, W2, k, PMX[k], demo, net, order, None if mats is None else mats[k]) for k in cf.ORDER}
        colorbar(fig, W2, PCB_X)
        x0, x1, yc = MX + S + 0.12, PMX['UKBB'] - 0.12, MY + 0.62 * S
        fig.add_artist(matplotlib.patches.FancyArrowPatch((x0 / W2, yc / H), (x1 / W2, yc / H), transform=fig.transFigure,
                                                          arrowstyle='<|-|>', mutation_scale=30, color='0.25', lw=2.6,
                                                          shrinkA=0, shrinkB=0))
        fig.text(PMID / W2, (yc + 0.22) / H, f'r = {r:.2f}', ha='center', va='bottom', fontsize=30, fontweight='bold')
        fig.text(PMID / W2, (yc - 0.22) / H, 'population FC,\nedge-wise', ha='center', va='top', fontsize=TXT['corner'] + 1,
                 color='0.3', linespacing=1.25)
        corner_xy = (PMID, H - (MY + 0.36 * S))
        if corner:
            fig.text(PMID / W2, 1 - corner_xy[1] / H, corner, ha='center', va='top', fontsize=TXT['corner_png'],
                     fontweight='bold', color='0.25', linespacing=1.25)
    return fig, axes, corner_xy


# ------------------------------------------------------------------------------------------------- parts
def part_mean(mats, demo, net, order):
    for k in cf.ORDER:
        fig, _, _ = canvas(k, demo, net, order, M=mats[k], lines=False, corner='population\naverage')  # no block lines
        out = FIG / k / 'matrix_views' / 'population_fc_mean.png'
        out.parent.mkdir(parents=True, exist_ok=True)
        timed(f'mean {k}: save (400 dpi)', fig.savefig, out, dpi=400, facecolor='white')
        plt.close(fig)
        print(f'wrote {out.relative_to(pf.CH8)}')


def part_gif(mats, demo, net, order, n, fps, scale, sigma):
    from PIL import Image, ImageDraw, ImageFont
    rng = np.random.default_rng(0)
    Sx, rs, demo_i = {}, {}, {}
    for k in cf.ORDER:
        Sx[k], rs[k], sel = timed(f'gif: load {n} {k} subjects', cf.subjects, k, n, rng, mats[k], order, return_sel=True)
        po = cf.path_order(Sx[k])
        Sx[k], rs[k] = Sx[k][po], rs[k][po]
        age, sex = pf.subject_demographics(k)
        demo_i[k] = [(age[j], sex[j]) for j in sel[po]]  # this frame's subject (shown under the matrix)
    lut = (plt.get_cmap(pf.FC_CMAP)(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    # GIF palette: colormap + greys + the Yeo / subcortex colours of the strip (else they snap to the colormap)
    net_rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in pf.NET_COLORS.values()], np.uint8)
    pal = np.vstack([lut[::2], np.linspace(0, 255, 117).round().astype(np.uint8)[:, None].repeat(3, 1), net_rgb,
                     [[255, 255, 255], [0, 0, 0]]]).astype(np.uint8)[:256]
    assert len(pal) <= 256
    dpi = 456 * scale / S  # matrix area = exactly scale x 456 px
    for k in cf.ORDER:
        fig, ax, cxy = canvas(k, demo, net, order, M=None, lines=False, corner=None, demo_text=False)
        fig.set_dpi(dpi)
        fig.canvas.draw()
        base = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        assert base.shape[:2] == (round(H * dpi), round(W * dpi)), base.shape
        x0 = int(round(MX * dpi)); y0 = int(round((H - MY - S) * dpi)); side = 456 * scale
        font = ImageFont.truetype(matplotlib.font_manager.findfont('Nimbus Sans'), int(round(TXT['corner'] * dpi / 72)))
        cx, cy = int(round(cxy[0] * dpi)), int(round(cxy[1] * dpi))
        bold = ImageFont.truetype(matplotlib.font_manager.findfont(matplotlib.font_manager.FontProperties(family='Nimbus Sans', weight='bold')),
                                  int(round(TXT['demo_bold'] * dpi / 72)))
        dx, dy = int(round((MX + S / 2) * dpi)), int(round((H - (MY - 0.3)) * dpi))  # where the PNG's demographics line sits
        out = FIG / k / 'matrix_views' / 'population_fc_subjects.gif'
        t = time.perf_counter()
        proc = cf.gif_writer(out, base.shape[1], base.shape[0], fps, pal)
        for i in range(n):
            img = base.copy()
            img[y0:y0 + side, x0:x0 + side] = lut[cf.blended(Sx[k], i, sigma)].repeat(scale, 0).repeat(scale, 1)
            im = Image.fromarray(img)
            dr = ImageDraw.Draw(im)
            lw = max(2, int(round(2.0 * dpi / 72)))
            dr.rectangle([x0 - lw // 2 - 1, y0 - lw // 2 - 1, x0 + side + lw // 2, y0 + side + lw // 2], outline=(0, 0, 0), width=lw)
            dr.multiline_text((cx, cy), f'subject {i + 1} / {n}\nr = {rs[k][i]:.2f} with\npopulation\naverage', fill=(75, 75, 75),
                              font=font, spacing=int(font.size * 0.3))
            age, sex = demo_i[k][i]
            line = ' · '.join(x for x in ((f'Age {age:.0f} years' if np.isfinite(age) else ''), sex) if x)
            dr.text((dx, dy), line, fill=(38, 38, 38), font=bold, anchor='mt')
            proc.stdin.write(np.asarray(im).tobytes())
        proc.stdin.close(); proc.wait()
        TIMES.append((f'gif {k}', time.perf_counter() - t))
        print(f'  gif {k}: compose + write: {TIMES[-1][1]:.2f} s  ({out.stat().st_size / 1e6:.1f} MB, {base.shape[1]}x{base.shape[0]} px, '
              f'aspect {base.shape[1] / base.shape[0]:.4f} vs PNG {W / H:.4f})', flush=True)
        print(f'wrote {out.relative_to(pf.CH8)}')


def part_pair_png(mats, demo, net, order):
    r = cf.population_r(mats)
    fig, _, _ = pair_canvas(demo, net, order, r, mats=mats)
    out = FIG / 'cohorts_fc.png'
    timed('pair: save PNG (400 dpi)', fig.savefig, out, dpi=400, facecolor='white')
    plt.close(fig)
    print(f'wrote {out.relative_to(pf.CH8)}')


def part_pair_gif(mats, demo, net, order, n, fps, sigma):
    """Cross-cohort GIF on the pair canvas (same aspect as cohorts_fc_static.png): both cohorts' subjects side by side."""
    from PIL import Image, ImageDraw, ImageFont
    rng = np.random.default_rng(0)
    Sx, rs = {}, {}
    for k in cf.ORDER:
        Sx[k], rs[k] = cf.subjects(k, n, rng, mats[k], order)
        po = cf.path_order(Sx[k])
        Sx[k], rs[k] = Sx[k][po], rs[k][po]
    lut, pal = gif_lut_palette()
    dpi = 456 / S
    fig, axes, cxy = pair_canvas(demo, net, order, cf.population_r(mats), mats=None, corner=None)
    fig.set_dpi(dpi)
    fig.canvas.draw()
    base = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    assert base.shape[:2] == (round(H * dpi), round(W2 * dpi)), base.shape
    y0 = int(round((H - MY - S) * dpi))
    xs = {k: int(round(PMX[k] * dpi)) for k in cf.ORDER}
    font = ImageFont.truetype(matplotlib.font_manager.findfont('Nimbus Sans'), int(round(TXT['corner'] * dpi / 72)))
    cx, cy = int(round(cxy[0] * dpi)), int(round(cxy[1] * dpi))
    lw = max(2, int(round(2.0 * dpi / 72)))
    out = FIG / 'cohorts_fc_subjects.gif'
    t = time.perf_counter()
    proc = cf.gif_writer(out, base.shape[1], base.shape[0], fps, pal)
    for i in range(n):
        img = base.copy()
        for k in cf.ORDER:
            img[y0:y0 + 456, xs[k]:xs[k] + 456] = lut[cf.blended(Sx[k], i, sigma)]
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        for k in cf.ORDER:
            dr.rectangle([xs[k] - lw // 2 - 1, y0 - lw // 2 - 1, xs[k] + 456 + lw // 2, y0 + 456 + lw // 2], outline=(0, 0, 0), width=lw)
        txt = f'subject {i + 1} / {n}\n\nr with own\npopulation average\nHCP-YA  {rs["HCP"][i]:.2f}\nUKB  {rs["UKBB"][i]:.2f}'
        dr.multiline_text((cx, cy), txt, fill=(75, 75, 75), font=font, spacing=int(font.size * 0.3), anchor='ma', align='center')
        proc.stdin.write(np.asarray(im).tobytes())
    proc.stdin.close(); proc.wait()
    TIMES.append(('pair gif', time.perf_counter() - t))
    print(f'  pair gif: compose + write: {TIMES[-1][1]:.2f} s  ({out.stat().st_size / 1e6:.1f} MB, {base.shape[1]}x{base.shape[0]} px, '
          f'aspect {base.shape[1] / base.shape[0]:.4f} vs PNG {W2 / H:.4f})', flush=True)
    print(f'wrote {out.relative_to(pf.CH8)}')


def gif_lut_palette():
    lut = (plt.get_cmap(pf.FC_CMAP)(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
    net_rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in pf.NET_COLORS.values()], np.uint8)
    pal = np.vstack([lut[::2], np.linspace(0, 255, 117).round().astype(np.uint8)[:, None].repeat(3, 1), net_rgb,
                     [[255, 255, 255], [0, 0, 0]]]).astype(np.uint8)[:256]
    return lut, pal


def part_schaefer(A):
    """Yeo-7 networks on the inflated surface: same canvas height as the panels, the three views spanning exactly the
    matrix's vertical extent; network legend in the demographics band."""
    tiles = pf.brain_tiles(A, False)
    hw = {v: tiles[v].shape[0] / tiles[v].shape[1] for v in pf.VIEWS}
    gap = 0.12
    L = (S - gap * (len(pf.VIEWS) - 1)) / (hw['left_lateral'] + hw['left_medial'] + 1.0)
    size = {v: (L, L * hw[v]) if v != 'superior' else (L / hw[v], L) for v in pf.VIEWS}
    Wb = L + 0.5
    with plt.rc_context(pf.RC):
        fig = plt.figure(figsize=(Wb, H), facecolor='white')
        y = MY + S
        for v in pf.VIEWS:
            w, h = size[v]
            y -= h
            bx = fig.add_axes([(Wb - w) / 2 / Wb, y / H, w / Wb, h / H])
            bx.imshow(tiles[v]); bx.axis('off')
            y -= gap
        fig.text(0.5, (H - 0.45) / H, 'Schaefer-400, Yeo-7', ha='center', va='top', fontsize=TXT['title'],
                 fontweight='bold')
        nets = list(pf.NET_COLORS)[:7]
        fig.legend(handles=[Line2D([], [], marker='s', ls='', ms=12, color=pf.NET_COLORS[n], label=pf.NET_SHORT[n]) for n in nets],
                   loc='upper center', bbox_to_anchor=(0.5, (MY - 0.05) / H), ncol=2, fontsize=TXT['legend'], frameon=False,
                   handletextpad=0.25, columnspacing=1.0, labelspacing=0.35)
        out = FIG / 'schaefer400_networks.png'
        timed('schaefer: save (400 dpi)', fig.savefig, out, dpi=400, facecolor='white')
        plt.close(fig)
    print(f'wrote {out.relative_to(pf.CH8)}  ({Wb:.2f} x {H} in; same height as the panels)')


def main(a):
    t0 = time.perf_counter()
    A, net, order = pf.networks()
    mats = {k: pf.population(k) for k in cf.ORDER}
    demo = pf.demographics()
    if 'mean' in a.parts:
        part_mean(mats, demo, net, order)
    if 'schaefer' in a.parts:
        part_schaefer(A)
    if 'gif' in a.parts:
        part_gif(mats, demo, net, order, a.n, a.fps, a.scale, a.sigma)
    if 'pair' in a.parts:
        part_pair_png(mats, demo, net, order)
        part_pair_gif(mats, demo, net, order, a.n_pair, a.fps, a.sigma)
    print(f'  total: {time.perf_counter() - t0:.2f} s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--parts', nargs='+', default=['mean', 'schaefer', 'gif', 'pair'], choices=['mean', 'schaefer', 'gif', 'pair'])
    ap.add_argument('--n-pair', type=int, default=100, help='subjects in the cross-cohort GIF (two matrices per frame; 100 < 50 MB)')
    ap.add_argument('--n', type=int, default=200, help='subjects per GIF (200 keeps each GIF under the 50 MB Slides limit)')
    ap.add_argument('--fps', type=int, default=6)
    ap.add_argument('--scale', type=int, default=1, help='GIF matrix at scale x 456 px (1 keeps each GIF under the 50 MB Slides limit)')
    ap.add_argument('--sigma', type=float, default=0.6, help='blend width along the subject path (0 = raw subjects)')
    main(ap.parse_args())
