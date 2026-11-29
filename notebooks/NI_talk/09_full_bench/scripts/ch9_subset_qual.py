"""Ch9 results walkthrough, panel B: held-out HCP FC reconstructions (true expression only) for the four
walkthrough models, next to the held-out target, at the Ch4 representative splits (random r42f0, spatial s42f3).

Row: Distance Decay | CM | CM-LR | SMT  <->  Held-out target (orange frame, as the split views' pop-out).
r with the target above each panel (Pearson over the displayed off-diagonal cells), model abbreviation below.
Network strip / block outlines on the target only.
Two forms per split, to pair with the bar chart (ch9_results_bars.py) and the split views (ch9_split_joint.py):
  full   all test x test regions, network order (as the split views' test block)
  zoom   the zoom subset (ch9_qual_matrix.zoom_regions: Vis, SomMot, DAN; contiguous corner of the test block),
         within-network blocks outlined, network names on the strip
Spin-null reconstructions stay in performance_views/ch9_qual_fc_<cv>.png (ch9_qualitative.py).

Sources (same split and HCP target in all, checked): decay, cm -> 09_full_bench/cache/FC/none/<m>_<cv>_s42_f<fold>.npz;
lowrank, smt -> 04_connection_embeddings/cache/models/FC/{blr,smt}_true_<key>_preds.npz.
Layout shared with the bar chart (ch9_slide_layout.py): same canvas width, panel k centred under bar group k;
place both PNGs at the same width and left edge on the slide.
Run (main_env, repo root): python notebooks/NI_talk/09_full_bench/scripts/ch9_subset_qual.py
Outputs: 09_full_bench/figures/qual/performance_views/ch9_subset_qual_fc_<cv>{,_zoom}.png
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import ch9_qual_matrix as qm  # noqa: E402
import ch9_slide_layout as L  # noqa: E402

pf = qm.pf
OUT = HERE.parents[1] / 'figures' / 'qual' / 'performance_views'
MODELS = ['decay', 'cm', 'lowrank', 'smt']
ZOOM_C = '#A8470B'  # = ch9_split_joint.ZOOM_C
LW, PRED_LW = 1.8, 1.15  # line-width scale vs the standalone matrix views: target (+ blocks) / predictions


def thicken(ax, k=LW):
    for a in [*ax.spines.values(), *ax.patches, *ax.lines]:
        a.set_linewidth(a.get_linewidth() * k)


def fig_subset(cv, d, form):
    zoom = form == 'zoom'
    H = 1.0 + L.S + (1.45 if zoom else 0.75)
    with plt.rc_context(pf.RC):
        fig = plt.figure(figsize=(L.W, H), facecolor='white')
        draw_subset(fig, cv, d, form, H, 1.0)
    return fig


def draw_subset(fig, cv, d, form, H, y0):
    """Draw panel B into fig (canvas L.W x H inches) with the matrices' bottom edge at y0 inches."""
    net = d['net']
    nets, te = qm.zoom_regions(d) if form == 'zoom' else (None, d['test'])
    T = d['Y'][np.ix_(te, te)]
    preds = [qm.pred_matrix(*qm.load_run(m, cv), te) for m in MODELS]
    zoom = form == 'zoom'
    S, W = L.S, L.W  # panel k centred under bar group k (ch9_slide_layout)
    if True:
        xs = [L.centre(k) - S / 2 for k in range(4)] + [L.centre(3) + S / 2 + L.GA]
        axs = [fig.add_axes([x / W, y0 / H, S / W, S / H]) for x in xs]
        for k, (ax, M) in enumerate(zip(axs, preds + [T])):
            im = qm.show(ax, M)
            qm.frame(ax)
            is_t = k == 4
            if is_t:  # network strip (+ zoom block outlines) on the ground truth only; reconstructions stay bare
                if zoom:
                    qm.diag_blocks(ax, net[te], lw=1.6, grid=True)
                    qm.strip(ax, net[te], fs=19, min_frac=0.02, tilt=35)
                else:
                    qm.strip(ax, net[te], fs=10, min_frac=2)  # colours only
            box_c = ZOOM_C if zoom else qm.TEST_C  # as the split views' pop-out (joint zoom box: darker orange)
            if is_t:
                for sp in ax.spines.values():
                    sp.set_color(box_c); sp.set_linewidth(3.0)
            thicken(ax, LW if is_t else PRED_LW)
            lab = 'Held-out target' if is_t else qm.ABBR[MODELS[k]]
            ax.text(0.5, -0.05, lab, transform=ax.transAxes, ha='center', va='top', fontsize=24, fontweight='bold',
                    color=box_c if is_t else 'k')
            if not is_t:
                ax.text(0.5, 1.04, f'r = {qm.r_of(T, M):.2f}', transform=ax.transAxes, ha='center',
                        va='bottom', fontsize=24)
        # <-> between the last model and the target
        y = y0 + S / 2
        fig.add_artist(matplotlib.patches.FancyArrowPatch(((xs[3] + S + 0.15) / W, y / H), ((xs[4] - 0.15) / W, y / H),
                                                          arrowstyle='<->', mutation_scale=26, lw=2.6, color='k'))
        p = axs[-1].get_position()
        cax = fig.add_axes([p.x1 + 0.22 / W, p.y0 + 0.08 * p.height, 0.18 / W, 0.84 * p.height])
        cb = fig.colorbar(im, cax=cax, ticks=[-pf.FC_LIM, -0.4, 0, 0.4, pf.FC_LIM])
        cb.ax.tick_params(length=4, width=1.2, labelsize=19)
        cb.outline.set_linewidth(1.2)
        cb.set_label('FC (r)', fontsize=21, labelpad=8)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for cv, key in qm.SPLITS.items():
        d = qm.split_data(key)
        for form in ('full', 'zoom'):
            fig = fig_subset(cv, d, form)
            p = OUT / f"ch9_subset_qual_fc_{cv}{'_zoom' if form == 'zoom' else ''}.png"
            fig.savefig(p, dpi=300, facecolor='white')  # no tight crop: canvas shared with panel A
            plt.close(fig)
            print('wrote', p)


if __name__ == '__main__':
    main()
