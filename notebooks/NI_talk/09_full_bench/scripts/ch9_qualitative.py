"""Ch9 qualitative SC and HCP FC reconstructions at the Ch4 representative splits (after NeurIPS Fig 2).

Per split (random r42f0, spatial s42f3): row 'True expression' and row 'Spin null'; one column per model in the fixed
bar order (ch9_report.ORDER, simple -> complex), then the held-out target once on the right (centred between the
rows, orange frame) with its colorbar. Each panel is the held-out block (test x test regions) in network order; the
Yeo colour strip on the target only (styling of the split / subset views: ch9_qual_matrix.py). r with the target above each panel,
model abbreviation below the bottom row. Pairs are placed by atlas region (npz valid_indices), never by local index:
spinning moves the unsampled region, so local indices shift.

Null runs use the true run's regions (--split_from_true, Ch4 D4.7), so every panel shows the same block (random r42f0:
one region differs, the one the spin moves, grey). The campaign nulls (cache/<target>/spin) use index-based splits and
cover different held-out regions, so they are not used here. Sources:
  SMT, CM-LR               Ch4 cached models: 04_connection_embeddings/cache/models/{SC,FC}/{smt,blr}_{true,null}_<key>
  other models, true       09_full_bench/cache/<target>/none/<m>_<cv>_s42_f<fold>.npz (SC campaign; FC side runs)
  other models, null       09_full_bench/cache/SC_QSI_INVVOL_MEDLOG_sft/spin/... (SC) or cache/FC/spin/... (FC)
Colour: FC RdBu_r at +/-0.8 (as the split views); SC viridis over the target's full range. Missing runs: 'pending'.
The four-model true-only rows for the results slide: ch9_subset_qual.py.

Run (main_env, repo root): python notebooks/NI_talk/09_full_bench/scripts/ch9_qualitative.py
Outputs: figures/qual/performance_views/ch9_qual_{sc,fc}_{random,spatial}.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ch9_report as rep  # noqa: E402
import ch9_qual_matrix as qm  # noqa: E402

pf = qm.pf
SPLITS = {'random': (42, 0, 'r42f0'), 'spatial': (42, 3, 's42f3')}
SC = rep.TARGET
CH4 = Path(__file__).resolve().parents[2] / '04_connection_embeddings' / 'cache' / 'models'
CH4_NAME = {'smt': 'smt', 'lowrank': 'blr'}
OUT = rep.CH / 'figures' / 'qual' / 'performance_views'
LW, PRED_LW = 1.8, 1.15  # line-width scale vs the standalone matrix views: target / predictions


def run_path(target, m, cv, null, seed, fold, key):
    if m in CH4_NAME:
        return CH4 / ('FC' if target == 'FC' else 'SC') / f"{CH4_NAME[m]}_{'true' if null == 'none' else 'null'}_{key}_preds.npz"
    cache = target if null == 'none' or target == 'FC' else f'{SC}_sft'
    return rep.CH / 'cache' / cache / null / f'{m}_{cv}_s{seed}_f{fold}.npz'


def region_pairs(z):
    v = z['valid_indices']
    v = np.flatnonzero(v) if v.dtype == bool else v
    return v[z['test_pairs']]  # atlas region ids


def block(z, regs):
    """Held-out region x region matrices (true, predicted) on the atlas regions regs (NaN off the tested pairs)."""
    pos = {r: i for i, r in enumerate(regs)}
    T, P = (np.full((len(regs), len(regs)), np.nan) for _ in range(2))
    for (a, b), t, p in zip(region_pairs(z), z['test_true'], z['test_pred']):
        if a in pos and b in pos:
            T[pos[a], pos[b]], P[pos[a], pos[b]] = t, p
    return T, P


def panel(ax, M, cmap, norm, net_regs, target=False):
    ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm, interpolation='nearest')
    qm.frame(ax)
    if target:  # network strip on the ground truth only
        qm.strip(ax, net_regs, fs=10, min_frac=2)  # colours only
        for sp in ax.spines.values():
            sp.set_color(qm.TEST_C); sp.set_linewidth(3.0)
    for a in [*ax.spines.values(), *ax.patches, *ax.lines]:
        a.set_linewidth(a.get_linewidth() * (LW if target else PRED_LW))


def fig_split(cv, target=SC):
    seed, fold, key = SPLITS[cv]
    models = rep.ORDER
    fc = target == 'FC'
    _, net, _ = pf.networks()
    true_ref = next(np.load(f) for m in models if (f := run_path(target, m, cv, 'none', seed, fold, key)).exists())
    regs = qm.net_sort(np.unique(region_pairs(true_ref)), net)
    if fc:
        cmap, norm = qm.CMAP, qm.NORM
    else:
        Y = true_ref['Y'][np.triu_indices(len(true_ref['Y']), 1)]
        cmap, norm = plt.get_cmap('viridis').with_extremes(bad=qm.GREY), Normalize(np.nanmin(Y), np.nanmax(Y))
    T, _ = block(true_ref, regs)
    n = len(models)
    S, g, ga, gr = 4.4, 0.8, 1.6, 1.4  # panel side, model gap, gap before the target, row gap (inches)
    W, H = 1.6 + n * S + (n - 1) * g + ga + S + 2.4, 1.3 + 2 * S + gr + 2.0
    with plt.rc_context(pf.RC):
        fig = plt.figure(figsize=(W, H), facecolor='white')
        for row, null in enumerate(('none', 'spin')):
            y = 1.3 + (1 - row) * (S + gr)
            for j, m in enumerate(models):
                ax = fig.add_axes([(1.6 + j * (S + g)) / W, y / H, S / W, S / H])
                f = run_path(target, m, cv, null, seed, fold, key)
                if f.exists():
                    Tm, Pm = block(np.load(f), regs)
                    panel(ax, Pm, cmap, norm, net[regs])
                    ok = np.isfinite(Tm) & np.isfinite(Pm) & ~np.eye(len(regs), dtype=bool)
                    ax.text(0.5, 1.03, f'r = {np.corrcoef(Tm[ok], Pm[ok])[0, 1]:.2f}', transform=ax.transAxes,
                            ha='center', va='bottom', fontsize=34)
                else:
                    panel(ax, np.full((len(regs), len(regs)), np.nan), cmap, norm, net[regs])
                    ax.text(0.5, 0.5, 'pending', ha='center', va='center', transform=ax.transAxes, color='0.4',
                            fontsize=30)
                if row == 1:
                    ax.text(0.5, -0.05, qm.ABBR[m], transform=ax.transAxes, ha='center', va='top', fontsize=36,
                            fontweight='bold')
                if j == 0:
                    ax.text(-0.1, 0.5, 'True expression' if null == 'none' else 'Spin null', transform=ax.transAxes,
                            rotation=90, ha='right', va='center', fontsize=36, fontweight='bold')
        x_t = 1.6 + n * S + (n - 1) * g + ga
        y_t = 1.3 + (S + gr) / 2  # centred between the rows
        ax = fig.add_axes([x_t / W, y_t / H, S / W, S / H])
        panel(ax, T, cmap, norm, net[regs], target=True)
        ax.text(0.5, -0.05, 'Held-out target', transform=ax.transAxes, ha='center', va='top', fontsize=36,
                fontweight='bold', color=qm.TEST_C)
        p = ax.get_position()
        cax = fig.add_axes([p.x1 + 0.35 / W, p.y0 + 0.08 * p.height, 0.3 / W, 0.84 * p.height])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), cax=cax,
                          ticks=[-pf.FC_LIM, -0.4, 0, 0.4, pf.FC_LIM] if fc else None)
        cb.ax.tick_params(length=5, width=1.4, labelsize=30)
        cb.outline.set_linewidth(1.2)
        cb.set_label('FC (r)' if fc else 'SC strength', fontsize=32, labelpad=12)
        what = 'HCP FC' if fc else 'SC'
        fig.text(0.5, (H - 0.15) / H, f'{what} reconstructions, held-out regions, {cv} split ({key})', ha='center',
                 va='top', fontsize=42, fontweight='bold')
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for target, tag in ((SC, 'sc'), ('FC', 'fc')):
        for cv in SPLITS:
            p = OUT / f'ch9_qual_{tag}_{cv}.png'
            fig = fig_split(cv, target)
            fig.savefig(p, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.12)
            plt.close(fig)
            print('wrote', p)


if __name__ == '__main__':
    main()
