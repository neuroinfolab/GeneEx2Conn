"""Ch9 joint train / test split view: on-brain connectome + full matrix + held-out target pop-out (HCP FC).

Per representative split (random r42f0, spatial s42f3), two forms:
  full   bottom row: held-out target (test x test) pop-out | full matrix, train | test (ch9_qual_matrix.panel_split);
         above the full matrix: sagittal on-brain split (test-test edges, ch9_split_brain.py tile)
  zoom   the same with the zoom subset (ch9_qual_matrix.zoom_regions: leading networks, ~20% of held-out edges). The
         test block is network-sorted, so the subset is its contiguous top-left corner: the box in the full matrix
         and the pop-out show exactly the same cells. Brain: edges among the subset only (zoom tile).
Brain edges (ch9_split_brain.py): strongest test-test FC, top 2% + / 0.5% - (zoom: top 5% + / 1% - within the subset).
--pop left (default: pop-out left of the full matrix) or right (mirror; connectors then do not cross the matrix).

Needs the brain tiles first: bash notebooks/NI_talk/09_full_bench/scripts/ch9_split_brain.sh --edges fc
Run (main_env, repo root): python notebooks/NI_talk/09_full_bench/scripts/ch9_split_joint.py [--pop left right]
Outputs: 09_full_bench/figures/qual/split_views/joint/fc_<cv>_joint{,_zoom}[_popright].png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import ConnectionPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import ch9_qual_matrix as qm  # noqa: E402

pf = qm.pf
SPLIT_VIEWS = HERE.parents[1] / 'figures' / 'qual' / 'split_views'
TILES = SPLIT_VIEWS / 'brain' / 'tiles'
OUT = SPLIT_VIEWS / 'joint'
TRAIN_C = '#9A9A9A'
LW_SCALE = 1.8  # matrix line widths relative to ch9_qual_matrix
ZOOM_C = '#A8470B'  # zoom box + its pop-out frame (darker than the test orange it sits in)


def thicken(axs, k=LW_SCALE):
    """Scale every matrix line (frames, train / test divider, block outlines, grid, under-bars) by k: the joint view
    is shown smaller on slides than the standalone matrix figures, which keep their widths."""
    for ax in axs:
        for a in [*ax.spines.values(), *ax.patches, *ax.lines]:
            a.set_linewidth(a.get_linewidth() * k)
        for t in ax.texts:  # annotate() bars under the train / test blocks
            if getattr(t, 'arrow_patch', None) is not None:
                t.arrow_patch.set_linewidth(t.arrow_patch.get_linewidth() * k)


def fig_joint(cv, d, form, pop):
    key = qm.SPLITS[cv]
    net, Y, ntr, nte = d['net'], d['Y'], len(d['train']), len(d['test'])
    if form == 'zoom':
        nets, te = qm.zoom_regions(d)
        assert np.array_equal(te, d['test'][:len(te)])  # contiguous corner of the test block
    else:
        nets, te = None, d['test']
    n = len(te)
    T = Y[np.ix_(te, te)]
    brain = plt.imread(TILES / f"fc_{cv}_{'zoom_' if form == 'zoom' else ''}fc_left_lateral.png")
    box_c = ZOOM_C if form == 'zoom' else qm.TEST_C

    S, g = 5.2, 1.3  # matrix side, gap between the matrices (inches)
    mL, mB = 0.3, 1.3
    BW = 1.2 * S
    BH = BW * brain.shape[0] / brain.shape[1]
    W = mL + 2 * S + g + 1.6
    H = mB + S + 0.55 + BH + 1.3
    x_pop, x_A = (mL, mL + S + g) if pop == 'left' else (mL + S + g, mL)

    def axes(x, y, w, h):
        return fig.add_axes([x / W, y / H, w / W, h / H])

    with plt.rc_context(pf.RC):
        fig = plt.figure(figsize=(W, H), facecolor='white')
        # full matrix, train | test
        axA = axes(x_A, mB, S, S)
        qm.panel_split(axA, d, title=False, fs=32, counts=False)
        if form == 'zoom':
            axA.add_patch(Rectangle((ntr - 0.5, ntr - 0.5), n, n, fill=False, lw=3.4, ec=ZOOM_C, zorder=6))
        # held-out target pop-out
        axP = axes(x_pop, mB, S, S)
        im = qm.show(axP, T)
        qm.frame(axP)
        for sp in axP.spines.values():
            sp.set_color(box_c); sp.set_linewidth(3.4 if form == 'zoom' else 3.0)
        if form == 'zoom':
            qm.diag_blocks(axP, net[te], lw=1.6, grid=True)
            qm.strip(axP, net[te], fs=30, min_frac=0.02)
            cap = 'Held-out target'
        else:
            qm.strip(axP, net[te], fs=23, min_frac=0.02, tilt=65)
            cap = 'Held-out target'
        axP.text(0.5, -0.055, cap, transform=axP.transAxes, ha='center', va='top', fontsize=32, fontweight='bold',
                 color=box_c if form == 'zoom' else 'k')
        # connectors: block edge in A facing the pop-out -> pop-out edge facing A
        xa = ntr - 0.5 if pop == 'left' else ntr + n - 0.5
        xp = n - 0.5 if pop == 'left' else -0.5
        for ya, yp in ((ntr - 0.5, -0.5), (ntr + n - 0.5, n - 0.5)):
            fig.add_artist(ConnectionPatch((xa, ya), (xp, yp), 'data', 'data', axesA=axA, axesB=axP, color=box_c,
                                           lw=3.0, ls='--', zorder=7))
        thicken([axA, axP])
        # colourbar beside the right-hand matrix (shared by matrices and brain edges)
        x_r = max(x_A, x_pop) + S
        cax = axes(x_r + 0.25, mB + 0.08 * S, 0.24, 0.84 * S)
        cb = fig.colorbar(im, cax=cax, ticks=[-pf.FC_LIM, -0.4, 0, 0.4, pf.FC_LIM])
        cb.ax.tick_params(length=3, width=0.8, labelsize=28)
        cb.outline.set_linewidth(0.8)
        cb.set_label('Functional connectivity (r)', fontsize=30, labelpad=12)
        # sagittal brain above the full matrix
        axB = axes(x_A + S / 2 - BW / 2, mB + S + 0.55, BW, BH)
        axB.imshow(brain)
        axB.axis('off')
        # title + node legend in the free space above the pop-out
        x_free = x_pop + S / 2
        sub = f": {', '.join(pf.NET_SHORT[k] for k in nets)} zoom" if form == 'zoom' else ''
        fig.text((mL + S + g / 2) / W, (H - 0.2) / H, f'HCP FC, {cv} split ({key}){sub}', ha='center', va='top', fontsize=38,
                 fontweight='bold')
        hs = [Line2D([], [], ls='', marker='o', ms=16, mfc=TRAIN_C, mec='none', label=f'Train regions ({ntr})')]
        if form == 'zoom':
            hs += [Line2D([], [], ls='', marker='o', ms=18, mfc=qm.TEST_C, mec='none', label=f'Other test regions ({nte - n})'),
                   Line2D([], [], ls='', marker='o', ms=26, mfc=qm.TEST_C, mec='none', label=f'Zoom regions ({n})')]
        else:
            hs += [Line2D([], [], ls='', marker='o', ms=26, mfc=qm.TEST_C, mec='none', label=f'Test regions ({nte})')]
        fig.legend(handles=hs, loc='center', bbox_to_anchor=(x_free / W, (mB + S + 0.55 + BH / 2) / H), frameon=False,
                   fontsize=32, handletextpad=0.5, labelspacing=0.8)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pop', nargs='+', default=['left', 'right'], choices=['left', 'right'])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for cv, key in qm.SPLITS.items():
        d = qm.split_data(key)
        for form in ('full', 'zoom'):
            for pop in a.pop:
                fig = fig_joint(cv, d, form, pop)
                p = OUT / f"fc_{cv}_joint{'_zoom' if form == 'zoom' else ''}{'_popright' if pop == 'right' else ''}.png"
                fig.savefig(p, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.1)
                plt.close(fig)
                print('wrote', p)


if __name__ == '__main__':
    main()
