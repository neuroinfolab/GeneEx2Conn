"""Render 456-value maps (npz: vals, cmap, vmin, vmax, label) as slide panels: left lateral | left medial | subcortex.

Usage (vformer_env, repo root):  python notebooks/NI_talk/08_viewers/scripts/brain_panel.py MAP.npz [...] --out DIR
       [--views left_lateral left_medial subcortex] [--title TEXT]
Writes DIR/<map>_panel.png (300 dpi, horizontal colourbar labelled with the map's label).
Rendering: 04_connection_embeddings/scripts/render_brain.py Brain (yabplot fsLR + 4S subcortical meshes, PyVista).
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault('PYVISTA_OFF_SCREEN', 'true')
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '04_connection_embeddings' / 'scripts'))
TITLES = {'left_lateral': 'Lateral', 'left_medial': 'Medial', 'subcortex': 'Subcortex', 'dorsal': 'Dorsal'}


def crop(img, pad=8):
    ys, xs = np.where(img[..., 3] > 0)
    return img[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('maps', nargs='+')
    ap.add_argument('--out', required=True)
    ap.add_argument('--views', nargs='+', default=['left_lateral', 'left_medial', 'subcortex'])
    ap.add_argument('--fontsize', type=float, default=17)
    ap.add_argument('--no-cbar', action='store_true', help='brain views only (no colourbar, no view titles)')
    a = ap.parse_args()
    from render_brain import Brain
    b = Brain()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in a.maps:
        z = np.load(f, allow_pickle=True)
        vals, cmap, lo, hi, label = z['vals'], str(z['cmap']), float(z['vmin']), float(z['vmax']), str(z['label'])
        imgs = [crop(b.render(vals, v, vmin=lo, vmax=hi, cmap=cmap)) for v in a.views]
        if a.no_cbar:
            p = out / f'{Path(f).stem}_brain.png'
            plt.imsave(p, np.hstack([np.pad(im, ((0, max(i.shape[0] for i in imgs) - im.shape[0]), (0, 0), (0, 0)))
                                     for im in imgs]))
            print('wrote', p)
            continue
        w = [im.shape[1] / im.shape[0] for im in imgs]
        fig = plt.figure(figsize=(4.0 * sum(w) / max(w) * 1.0 + 0.5, 4.4), facecolor='white')
        x = 0.0
        tot = sum(w)
        for im, wi, v in zip(imgs, w, a.views):
            ax = fig.add_axes([x, 0.24, wi / tot, 0.68])
            ax.imshow(im)
            ax.axis('off')
            ax.set_title(TITLES.get(v, v), fontsize=a.fontsize * 0.85, color='#555555')
            x += wi / tot
        cax = fig.add_axes([0.3, 0.12, 0.4, 0.045])
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi))
        cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
        cb.set_ticks([lo, hi])
        cb.set_ticklabels(['low', 'high'] if lo >= 0 or cmap == 'viridis' else [f'{lo:.2g}', f'{hi:.2g}'])
        cb.ax.tick_params(labelsize=a.fontsize * 0.75, length=0)
        cb.outline.set_visible(False)
        cax.set_title(label, fontsize=a.fontsize * 0.85, pad=4)
        p = out / f'{Path(f).stem}_panel.png'
        fig.savefig(p, dpi=300, facecolor='white')
        plt.close(fig)
        print('wrote', p)


if __name__ == '__main__':
    main()
