"""Ch9 results walkthrough, joint figure: bar chart (ch9_results_bars.py) above the subset HCP FC reconstructions
(ch9_subset_qual.py), one canvas; each reconstruction centred under its model's bar group (ch9_slide_layout.py), the
held-out target under the legend. Bar title without the seeds x folds breakdown.

Run (main_env, repo root): python notebooks/NI_talk/09_full_bench/scripts/ch9_results_joint.py
Outputs: 09_full_bench/figures/joint/ch9_joint_fc_<cv>{,_zoom}.png
"""
import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import ch9_qual_matrix as qm  # noqa: E402
import ch9_results_bars as rb  # noqa: E402
import ch9_slide_layout as L  # noqa: E402
import ch9_subset_qual as sq  # noqa: E402

OUT = HERE.parents[1] / 'figures' / 'joint'
Y_MAT = 1.0               # matrices' bottom edge (model labels below)
GAP = 1.0                 # clear space between the bar x labels and the r values above the matrices
TICKS, R_TXT = 1.15, 0.45  # height of the two-line bar x labels / of the r text


def fig_joint(df, cv, d, form):
    y_bar = Y_MAT + L.S + R_TXT + GAP + TICKS
    AH = 4.7
    H = y_bar + AH + 0.95
    with plt.rc_context({**qm.pf.RC, 'hatch.linewidth': 1.4}):
        fig = plt.figure(figsize=(L.W, H), facecolor='white')
        rb.draw_bars(fig, df, cv, H, y_bar, AH, short=True)
        sq.draw_subset(fig, cv, d, form, H, Y_MAT)
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(rb.TABLE)
    for cv, key in qm.SPLITS.items():
        d = qm.split_data(key)
        for form in ('full', 'zoom'):
            fig = fig_joint(df, cv, d, form)
            p = OUT / f"ch9_joint_fc_{cv}{'_zoom' if form == 'zoom' else ''}.png"
            fig.savefig(p, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.15)
            plt.close(fig)
            print('wrote', p)


if __name__ == '__main__':
    main()
