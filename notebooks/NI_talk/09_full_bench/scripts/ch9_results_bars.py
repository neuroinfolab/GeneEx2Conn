"""Ch9 results walkthrough, panel A: mean UKBB FC performance (random / spatial split) for the four walkthrough models.

Distance Decay | CM | CM Low Rank | SMT; per model a solid bar (true expression, coloured by model family) with its
spin-null bar (hatched, tinted with the family hue) to the left; null = 10 spin brains (one per seed) x 4 folds.
Decay uses no expression, so it has no spin null (its "null" runs equal the true runs, e.g. spatial r 0.437 vs 0.441). Bars: mean Pearson r over 10 seeds x 4 folds (n = 40); error bars SD.
One combined legend (model family + spin null) on the right. Fonts and style as the split / matrix views.

Source: tables/ch9_ukbb_fc_runs.csv (ch9_fc_ukbb.py --fetch; NeurIPS final_eval runs).
Run (main_env, repo root): python notebooks/NI_talk/09_full_bench/scripts/ch9_results_bars.py [--cv random spatial]
Output: 09_full_bench/figures/bars/fc_ukbb/ch9_subset_bars_fc_ukbb_<cv>.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / '08_viewers' / 'scripts'))
import population_fc as pf  # noqa: E402
sys.path.insert(0, str(HERE.parent))
import ch9_slide_layout as L  # noqa: E402

CH = HERE.parents[1]
TABLE = CH / 'tables' / 'ch9_ukbb_fc_runs.csv'
OUT = CH / 'figures' / 'bars' / 'fc_ukbb'
MODELS = [('decay', 'Distance\nDecay', 'Distance-based'),
          ('cm', 'Connectome\nModel (CM)', 'Linear'),
          ('lowrank', 'CM Low Rank\n(CM-LR)', 'Linear'),
          ('smt', 'Spatiomolecular\nTransformer (SMT)', 'Non-linear')]
NO_NULL = {'decay'}  # no expression input -> no spin null
NULL_HATCH, NULL_TINT = '///', 0.35  # null bar: model-family hue mixed with white (35% hue)
N_NULL = 10  # one spin brain per seed (10 seeds)


def family_colors():
    import seaborn as sns  # ch9_report.group_colors palette (viridis), so families match the other Ch9 bar charts
    pal = sns.color_palette('viridis', n_colors=12, desat=1.0)[2::4]
    return dict(zip(['Non-linear', 'Linear', 'Distance-based'], pal))


def tint(c, a=NULL_TINT):
    return tuple(a * np.asarray(c[:3]) + (1 - a))


def fig_bars(df, cv):
    H = 7.0
    with plt.rc_context({**pf.RC, 'hatch.linewidth': 1.4}):
        fig = plt.figure(figsize=(L.W, H), facecolor='white')
        draw_bars(fig, df, cv, H, 1.45)
    return fig


def draw_bars(fig, df, cv, H, y0, AH=4.7, short=False):
    """Draw panel A into fig (canvas L.W x H inches), bar axes bottom at y0 inches, height AH (fixed geometry of
    ch9_slide_layout: lines up with ch9_subset_qual.py). short: title without the seeds x folds breakdown."""
    col = family_colors()
    t = df[df.cv == cv]
    W, gap, step = 0.36, 0.04, L.STEP  # bar width; null bar left, true bar right; model spacing
    if True:
        ax = fig.add_axes([L.X0 / L.W, y0 / H, L.AW / L.W, AH / H])
        for k, (m, _, fam) in enumerate(MODELS):
            i = k * step
            tr = t[(t.model == m) & (t.null == 'none')].pearson
            nu = t[(t.model == m) & (t.null == 'spin')].pearson
            ekw = dict(fmt='none', ecolor='k', capsize=5, elinewidth=1.8, capthick=1.8, zorder=4)
            if m in NO_NULL:
                xt = i
            else:
                xn, xt = i - (W + gap) / 2, i + (W + gap) / 2
                ax.bar(xn, nu.mean(), W, color=tint(col[fam]), edgecolor='k', hatch=NULL_HATCH, lw=1.8, zorder=3)
                ax.errorbar(xn, nu.mean(), nu.std(), **ekw)
                ax.text(xn, nu.mean() + nu.std() + 0.025, f'{nu.mean():.2f}', ha='center', va='bottom', fontsize=19,
                        color='0.35')
            ax.bar(xt, tr.mean(), W, color=col[fam], edgecolor='k', lw=1.8, zorder=3)
            ax.errorbar(xt, tr.mean(), tr.std(), **ekw)
            ax.text(xt, tr.mean() + tr.std() + 0.025, f'{tr.mean():.2f}', ha='center', va='bottom', fontsize=21,
                    fontweight='bold')
        ax.set_xticks(np.arange(len(MODELS)) * step, [lab for _, lab, _ in MODELS], fontsize=22, fontweight='bold')
        ax.tick_params(axis='x', length=0, pad=12)
        ax.tick_params(axis='y', labelsize=20, width=1.6, length=6)
        ax.set_ylim(0, 1)
        ax.set_yticks(np.arange(0, 1.01, 0.25))
        ax.set_xlim(*L.XLIM)
        ax.set_ylabel('Test Pearson-r', fontsize=24)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_linewidth(1.8)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='0.88', lw=1)
        reps = '' if short else ' (10 seeds × 4 folds)'
        ax.set_title(f'Mean {cv} split performance, UKBB FC{reps}', fontsize=26,
                     fontweight='bold', pad=22)
        hs = [Patch(fc=col[f], ec='k', lw=1.6, label=f) for f in ('Distance-based', 'Linear', 'Non-linear')]
        hs += [Patch(fc='white', ec='k', lw=1.6, hatch=NULL_HATCH, label=f'Spin null\n({N_NULL} null brains)')]
        ax.legend(handles=hs, loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=22,
                  handlelength=1.6, handleheight=1.3, labelspacing=0.8, title='Model', title_fontsize=22,
                  alignment='left')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cv', nargs='+', default=['random', 'spatial'], choices=['random', 'spatial'])
    a = ap.parse_args()
    df = pd.read_csv(TABLE)
    OUT.mkdir(parents=True, exist_ok=True)
    for cv in a.cv:
        fig = fig_bars(df, cv)
        p = OUT / f'ch9_subset_bars_fc_ukbb_{cv}.png'
        fig.savefig(p, dpi=300, facecolor='white')  # no tight crop: canvas shared with panel B
        plt.close(fig)
        print('wrote', p)


if __name__ == '__main__':
    main()
