"""Ch7 qualitative reconstructions of mouse FC: true | predicted | scatter | mean FC vs distance, one row per model.

Rows: mouse-fit distance, mouse-fit CGE (in-sample references; xspecies_baselines.py) and the human-trained SMTs
(zero-shot, SRS mouse X; cache/xspecies_preds.npz from eval_xspecies.py). ROIs in Allen division order (Ch6 colours).
Predicted matrices use their own symmetric colour range (the SMT outputs are on the human FC scale and are not
calibrated to mouse); true FC uses the FC convention (RdBu_r, +-0.8).

  python notebooks/NI_talk/07_cross_species/scripts/plot_xspecies.py [--target slides|print] [--svg]
Output: figures/ch7_xspecies_recon.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '06_mouse_prediction/scripts'))  # Ch6 mouse data layer
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from _shared import paths  # noqa: E402
from _shared.connectome import add_group_bars, group_legend, plot_matrix  # noqa: E402
from _shared.style import save_fig, use_style  # noqa: E402
from mouse_data import DIV_ACRONYM, DIVISIONS  # noqa: E402
from mouse_plot import div_colors  # noqa: E402
from xspecies_baselines import baseline_matrices  # noqa: E402

CH = paths.chapter_dir(7)
ROWS = [('distance', 'Distance (mouse-fit)'), ('CGE', 'CGE (mouse-fit)'),
        ('HCP_smt__srs', 'SMT, human HCP (zero-shot)'), ('UKBB_smt__srs', 'SMT, human UKBB (zero-shot)')]
PRED_COLOR = '#B64342'  # FC colour
TRUE_COLOR = '0.2'


def main(target, svg):
    use_style(target)
    T = dict(np.load(CH / 'cache/xspecies_test.npz'))
    P = dict(np.load(CH / 'cache/xspecies_preds.npz'))
    B, _ = baseline_matrices(T)
    preds = {**B, **{k: P[k] for k in P if '__' in k}}
    Y, D, div = T['Y'].astype(float), T['D'].astype(float), T['division']
    order = np.argsort([DIVISIONS.index(x) for x in div], kind='stable')
    Yo, Do, divo = Y[np.ix_(order, order)], D[np.ix_(order, order)], div[order]
    iu = np.triu_indices(len(Y), 1)
    y, d = Yo[iu], Do[iu]
    edges = np.arange(0, np.percentile(d, 99) + 0.5, 0.5)
    colors = div_colors()

    fig, axes = plt.subplots(len(ROWS), 4, figsize=(30, 7.2 * len(ROWS)))
    for row, (key, label) in zip(axes, ROWS):
        Pm = preds[key][np.ix_(order, order)]
        p = Pm[iu]
        r = stats.pearsonr(p, y)[0]
        plot_matrix(Yo, kind='FC', ax=row[0], title='True mouse FC (77 ROIs)')
        add_group_bars(row[0], divo, colors, labels=None)
        plot_matrix(Pm, kind='sim', ax=row[1], title=f'Predicted: {label}')
        add_group_bars(row[1], divo, colors, labels=None)
        ax = row[2]
        ax.hexbin(y, p, gridsize=40, bins='log', cmap='Blues', mincnt=1, linewidths=0)
        ax.set_title(f'r = {r:.2f}')
        ax.set_xlabel('true FC')
        ax.set_ylabel('predicted')
        ax = row[3]
        for v, c, lab in [(y, TRUE_COLOR, 'true'), (p, PRED_COLOR, 'predicted')]:
            mu, _, _ = stats.binned_statistic(d, v, 'mean', bins=edges)
            ax.plot((edges[1:] + edges[:-1]) / 2, mu, 'o-', color=c, label=lab, ms=5)
        ax.set_xlabel('Euclidean distance (mm)')
        ax.set_ylabel('mean FC (pairs)')
        ax.legend()
        print(f'{label:32s} r = {r:.3f}')
    group_legend(fig, [x for x in DIVISIONS if x in set(div)], colors, labels=DIV_ACRONYM, ncol=9, y=0.005)
    fig.suptitle('Mouse FC reconstructions: mouse-fit baselines vs human-trained SMT (right hemisphere, 2,926 pairs)',
                 fontweight='bold', y=1.0)
    fig.tight_layout(h_pad=3)
    for o in save_fig(fig, 'ch7_xspecies_recon', 7, formats=('png', 'svg') if svg else None):
        print(o)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--target', default='slides', choices=['slides', 'print'])
    ap.add_argument('--svg', action='store_true')
    a = ap.parse_args()
    main(a.target, a.svg)
