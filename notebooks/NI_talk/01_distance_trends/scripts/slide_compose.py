"""Compose the Ch1 slide panels (already rendered by slide_autocorr.py, slide_spin_nulls.py and brain_panel.py) into
slide-sized figures, so each slide region is one image.

  figures/slide/ch1_slideA_body.png   slide 25: curves + zoomed matrices (left) | SST, FC gradient 1, FC-with-Vis maps (right)
  figures/slide/ch1_slideB_left.png   slide 26: true / low-error / high-error brain (SST) above its CGE-distance curve
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from _shared import paths  # noqa: E402

S = paths.chapter_dir(1) / 'figures' / 'slide'


def img(name):
    return plt.imread(S / name)


def put(fig, rect, im, title=None, fs=13):
    ax = fig.add_axes(rect)
    ax.imshow(im)
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=fs, fontweight='bold', color='#222222', pad=2)
    return ax


def slide_a():
    curves, mats = img('ch1_slide_curves.png'), img('ch1_slide_matrices.png')
    maps = [img(f'{n}_panel.png') for n in ('sa_gene', 'fc_g1', 'fc_vis')]
    W, H = 10.4, 4.8
    fig = plt.figure(figsize=(W, H), facecolor='white')
    lw = 5.9 / W
    hc = 5.9 / (curves.shape[1] / curves.shape[0]) / H
    hm = 5.9 / (mats.shape[1] / mats.shape[0]) / H
    put(fig, [0, 1 - hc, lw, hc], curves)
    put(fig, [0, 1 - hc - hm - 0.01, lw, hm], mats)
    rw = (W - 6.05) / W
    hp = 1 / 3
    for k, (m, t) in enumerate(zip(maps, ['Gene expression (high spatial autocorrelation)', 'FC gradient 1',
                                          'Mean FC with the visual network'])):
        put(fig, [6.05 / W, 1 - (k + 1) * hp, rw, hp - 0.01], m)
    fig.savefig(S / 'ch1_slideA_body.png', dpi=300, facecolor='white')
    plt.close(fig)


def slide_b():
    keys = [('true', 'True brain'), ('best', 'Low-error null'), ('worst', 'High-error null')]
    W, H = 3.4, 7.9
    fig = plt.figure(figsize=(W, H), facecolor='white')
    h = 1 / 3
    for k, (key, _) in enumerate(keys):
        b, c = img(f'sa_gene_{key}_brain.png'), img(f'ch1_null_curve_{key}.png')
        y0 = 1 - (k + 1) * h
        hb = 0.36 * h
        bw = hb * H * (b.shape[1] / b.shape[0]) / W
        put(fig, [0.5 - bw / 2 + 0.06, y0 + h - hb - 0.004, bw, hb], b)
        put(fig, [0, y0 + 0.004, 1, h - hb - 0.01], c)
    fig.savefig(S / 'ch1_slideB_left.png', dpi=300, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    slide_a()
    slide_b()
    print('wrote', S / 'ch1_slideA_body.png', S / 'ch1_slideB_left.png')
