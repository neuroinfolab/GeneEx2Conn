"""Ch6 pilot FC held-out view in the final-bench qual style (ch6_final_bench.fig_qual; Ch9 qual layout).

Mouse FC_MOUSE (awake, 77 ROIs, right hemisphere), 7-fold random CV, seed 42, test fold 1 (as the pilot figure).
One panel per model in the Ch9 order and family colours (CGE (SRS) | Exp. Decay | CM (Low-rank) | SMT; CM was not run
for FC), shared RdBu_r colour scale centred at 0 over the full target range, held-out target on the right; r and R²
under each panel (FC has no edge-existence labels, so no AUROC / AUPRC).
Reads cache/bench/runs/FC_MOUSE/<model>_random_s42_f1.npz (pilot production runs).
Output: figures/pilot/pilot_qual/ch6_qual_fc.png

  python notebooks/NI_talk/06_mouse_prediction/scripts/ch6_qual_fc.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

import ch6_final_bench as fb  # noqa: E402  (block, _frame, Ch9 names / colours)
from _shared import style  # noqa: E402

RUNS = fb.CH / 'cache/bench/runs/FC_MOUSE'
FOLD = 1
MODELS = [('cge_srs', 'cge', 'CGE (SRS)'), ('decay', 'decay', 'Exp. Decay'), ('lowrank', 'lowrank', 'CM (Low-rank)'),
          ('smt', 'smt', 'SMT')]


def main():
    style.use_style('slides')
    colors = fb.rep.group_colors()
    zs = {r: np.load(RUNS / f'{r}_random_s42_f{FOLD}.npz', allow_pickle=True) for r, _, _ in MODELS}
    Y = next(iter(zs.values()))['Y']
    lim = np.nanmax(np.abs(Y[~np.eye(len(Y), dtype=bool)]))
    norm, cmap = TwoSlopeNorm(0, -lim, lim), 'RdBu_r'
    n = len(MODELS)
    fig = plt.figure(figsize=(3.4 * (n + 1) + 1.6, 4.6))
    gs = fig.add_gridspec(1, n + 4, width_ratios=[1] * n + [0.06, 0.07, 0.42, 1], wspace=0.08)
    for j, (run, key, label) in enumerate(MODELS):
        T, P, _ = fb.block(zs[run])
        ok = np.isfinite(T) & np.isfinite(P)
        r = np.corrcoef(T[ok], P[ok])[0, 1]
        r2 = 1 - np.sum((T[ok] - P[ok]) ** 2) / np.sum((T[ok] - T[ok].mean()) ** 2)
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(P, cmap=cmap, norm=norm, interpolation='nearest')
        ax.set_title(label, fontsize='medium', color=colors[fb.rep.GROUP_OF[key]])
        ax.set_xlabel(f'r {r:.2f}   R² {r2:.2f}', fontsize='small', labelpad=6)
        fb._frame(ax)
    ax = fig.add_subplot(gs[0, n + 3])
    im = ax.imshow(T, cmap=cmap, norm=norm, interpolation='nearest')
    ax.set_title('target', fontsize='medium')
    fb._frame(ax)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[0, n + 1]))
    cb.set_label('FC (awake mean, r)', fontsize='small')
    cb.ax.tick_params(labelsize='small')
    fig.suptitle(f'Mouse FC reconstruction, held-out regions, random split (7-fold, fold {FOLD}; {len(T)} regions)',
                 fontweight='bold', y=1.06)
    print('\n'.join(map(str, style.save_fig(fig, 'pilot/pilot_qual/ch6_qual_fc', 6))))


if __name__ == '__main__':
    main()
