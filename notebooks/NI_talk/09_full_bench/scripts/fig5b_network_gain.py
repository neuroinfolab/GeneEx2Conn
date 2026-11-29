"""NeurIPS Fig 5B re-rendered as a dot plot: per-network gain in test Pearson r of SMT over the bilinear low-rank model.

UKBB FC, spatial split. Values are the gains the paper figure used (hardcoded there with use_preloaded_gains=True in
notebooks/NeurIPS/NeurIPS_Table1&2_Fig5B_main_results.ipynb; W&B metrics test_{intra,inter}_network_<net>_r).
One row per network, filled circle = within-network edges, open circle = between-network edges, joined by a line;
every point lies right of zero, so the non-linear > linear gain reads at a glance.

Output: figures/ch9_fig5b_network_gain.png (+ --copy-to)
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from _shared import paths  # noqa: E402
from _shared.style import use_style  # noqa: E402

GAINS = {  # network: (intra, inter), NeurIPS Fig 5B
    'Vis': (0.11, 0.069), 'SomMot': (0.11, 0.056), 'DorsAttn': (0.071, 0.055), 'SalVentAttn': (0.069, 0.054),
    'Limbic': (0.035, 0.054), 'Cont': (0.057, 0.051), 'Default': (0.040, 0.055), 'Subcortical': (0.032, 0.041),
    'Cerebellum': (0.035, 0.082)}
NET_COLORS = {'Vis': '#781286', 'SomMot': '#4682B4', 'DorsAttn': '#00760E', 'SalVentAttn': '#C43AFA',
              'Limbic': '#9DB86A', 'Cont': '#E69422', 'Default': '#CD3E4E', 'Subcortical': '#8C8C8C',
              'Cerebellum': '#3D3D3D'}  # Ch3 / Yeo palette (h1_smt_figures.NET_COLORS); Limbic darkened for text
LABEL = {'Vis': 'Visual', 'SomMot': 'Somatomotor', 'DorsAttn': 'Dorsal attention', 'SalVentAttn': 'Salience / VAN',
         'Limbic': 'Limbic', 'Cont': 'Control', 'Default': 'Default mode', 'Subcortical': 'Subcortex',
         'Cerebellum': 'Cerebellum'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--copy-to')
    ap.add_argument('--wide', action='store_true', help='networks along x, for a short wide slide strip')
    a = ap.parse_args()
    use_style('slides')
    nets = list(GAINS)  # Yeo order, cortex then subcortex / cerebellum
    if a.wide:
        return wide(nets, a.copy_to)
    fig, ax = plt.subplots(figsize=(6.4, 5.2), facecolor='white')
    for k, n in enumerate(nets):
        y = len(nets) - 1 - k
        intra, inter = GAINS[n]
        c = NET_COLORS[n]
        ax.plot([min(intra, inter), max(intra, inter)], [y, y], color=c, lw=2, alpha=0.5, zorder=1)
        ax.scatter(intra, y, s=120, color=c, edgecolor='white', linewidth=0.8, zorder=3)
        ax.scatter(inter, y, s=110, facecolor='white', edgecolor=c, linewidth=2.2, zorder=3)
    ax.axvline(0, color='#222222', lw=1.2)
    ax.set_yticks(range(len(nets)))
    ax.set_yticklabels([LABEL[n] for n in nets[::-1]], fontsize=14)
    for t, n in zip(ax.get_yticklabels(), nets[::-1]):
        t.set_color(NET_COLORS[n])
        t.set_fontweight('bold')
    ax.set_xlim(-0.006, 0.125)
    ax.set_xticks([0, 0.04, 0.08, 0.12])
    ax.tick_params(axis='x', labelsize=13)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Gain in test Pearson r\n(SMT − bilinear low-rank)', fontsize=14)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='x', color='#E6E6E6', lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    h = [Line2D([], [], ls='', marker='o', ms=10, mfc='#555555', mec='white', label='Within network'),
         Line2D([], [], ls='', marker='o', ms=9.5, mfc='white', mec='#555555', mew=2, label='Between networks')]
    ax.legend(handles=h, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=13,
              handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout()
    out = paths.chapter_dir(9) / 'figures' / 'ch9_fig5b_network_gain.png'
    fig.savefig(out, dpi=300, facecolor='white')
    print('wrote', out)
    if a.copy_to:
        Path(a.copy_to).mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, Path(a.copy_to) / out.name)


SHORT = {'Vis': 'Vis', 'SomMot': 'SomMot', 'DorsAttn': 'DorsAttn', 'SalVentAttn': 'SalVent', 'Limbic': 'Limbic',
         'Cont': 'Control', 'Default': 'Default', 'Subcortical': 'Subcort.', 'Cerebellum': 'Cereb.'}


def wide(nets, copy_to):
    """Same data, networks along x (vertical dumbbells), sized for a ~6 x 1.5 inch slide strip."""
    fig, ax = plt.subplots(figsize=(12, 3.3), facecolor='white')
    for x, n in enumerate(nets):
        intra, inter = GAINS[n]
        c = NET_COLORS[n]
        ax.plot([x, x], [min(intra, inter), max(intra, inter)], color=c, lw=3, alpha=0.5, zorder=1)
        ax.scatter(x, intra, s=230, color=c, edgecolor='white', linewidth=1, zorder=3)
        ax.scatter(x, inter, s=210, facecolor='white', edgecolor=c, linewidth=3, zorder=3)
    ax.axhline(0, color='#222222', lw=1.4)
    ax.set_xticks(range(len(nets)))
    ax.set_xticklabels([SHORT[n] for n in nets], fontsize=18)
    for t, n in zip(ax.get_xticklabels(), nets):
        t.set_color(NET_COLORS[n])
        t.set_fontweight('bold')
    ax.set_ylim(-0.004, 0.125)
    ax.set_yticks([0, 0.05, 0.10])
    ax.tick_params(axis='y', labelsize=17)
    ax.tick_params(axis='x', length=0)
    ax.set_ylabel('Δ test r\n(SMT − BLR)', fontsize=18)
    for s in ('top', 'right', 'bottom'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='y', color='#E6E6E6', lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    h = [Line2D([], [], ls='', marker='o', ms=13, mfc='#555555', mec='white', label='Within network'),
         Line2D([], [], ls='', marker='o', ms=12, mfc='white', mec='#555555', mew=2.5, label='Between networks')]
    ax.legend(handles=h, loc='upper right', frameon=False, fontsize=17, handletextpad=0.3, ncol=2,
              columnspacing=1.2, bbox_to_anchor=(1.0, 1.12))
    fig.tight_layout()
    out = paths.chapter_dir(9) / 'figures' / 'ch9_fig5b_network_gain_wide.png'
    fig.savefig(out, dpi=300, facecolor='white')
    print('wrote', out)
    if copy_to:
        Path(copy_to).mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, Path(copy_to) / out.name)


if __name__ == '__main__':
    main()
