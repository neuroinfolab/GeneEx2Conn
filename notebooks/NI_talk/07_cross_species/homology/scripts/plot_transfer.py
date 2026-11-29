"""Ch7 homology, checkpoint 2a figure (cache-only): what the SC transfer models will see -> figures/ch7_9_transfer_inputs.png

  A  X scale: per-gene SD over the matched regions, Beauchamp centring before / after the global per-species scale
  B  targets on the matched domain in homolog-group order (human SC_QSI_INVVOL_MEDLOG | mouse D7.7), group strips
  C  SC vs relative distance (d / d99): bin means and edge-existence fraction, both species
  D  group x group mean SC, human vs mouse (one point per pair of homolog groups): target-level agreement before any
     model

  python notebooks/NI_talk/07_cross_species/homology/scripts/plot_transfer.py   (after prep_transfer.py)
"""
import sys
from pathlib import Path

HOM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOM.parents[1]))
sys.path.insert(0, str(HOM.parents[1] / '06_mouse_prediction/scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from plot_homology import BIG_TEXT, SPECIES, group_colors, save, short  # noqa: E402
from _shared.style import use_style  # noqa: E402

REL_EDGES = np.arange(0, 1.0001, 0.05)


def order_by_group(groups, order):
    idx = [i for g in order for i in np.flatnonzero(groups == g)]
    return np.array(idx)


def strip(ax, groups, gc, side):
    """Colour strip of homolog groups along the matrix edge."""
    rgb = np.array([gc[g] for g in groups])[None]
    if side == 'top':
        ins = ax.inset_axes([0, 1.01, 1, 0.035])
        ins.imshow(rgb, aspect='auto', interpolation='nearest')
    else:
        ins = ax.inset_axes([-0.045, 0, 0.035, 1])
        ins.imshow(rgb.transpose(1, 0, 2), aspect='auto', interpolation='nearest')
    ins.set_axis_off()


def binned(d, y, e):
    d99 = np.nanpercentile(d, 99)
    r = d / d99
    c, m, f = [], [], []
    for lo, hi in zip(REL_EDGES[:-1], REL_EDGES[1:]):
        k = (r >= lo) & (r < hi)
        if k.sum() >= 20:
            c.append((lo + hi) / 2)
            m.append(y[k].mean())
            f.append(e[k].mean())
    return np.array(c), np.array(m), np.array(f)


def main():
    use_style('slides')
    T = dict(np.load(HOM / 'cache/transfer_inputs.npz'))
    order = [g for g in dict.fromkeys(T['group_human'])]
    gc = group_colors(order)
    with plt.rc_context(BIG_TEXT):
        fig = plt.figure(figsize=(34, 22))
        gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1], height_ratios=[1, 1], hspace=0.38, wspace=0.32,
                              left=0.06, right=0.97, top=0.92, bottom=0.07)
        mm = T['matched_mouse'][~np.isnan(T['Y_mouse'][T['matched_mouse']]).all(1)]

        # A: X scale
        ax = fig.add_subplot(gs[0, 0])
        bins = np.linspace(0, 1.8, 50)
        for sp, rows in (('human', T['matched_human']), ('mouse', T['matched_mouse'])):
            name, col = SPECIES[sp[0]]
            s0, s1 = T[f'X0_{sp}'][rows].std(0), T[f'X_{sp}'][rows].std(0)
            ax.hist(s0, bins, histtype='step', lw=2.5, ls='--', color=col)
            ax.hist(s1, bins, histtype='stepfilled', alpha=0.35, color=col,
                    label=f'{name}: {np.median(s0):.2f} → {np.median(s1):.2f}')
        ax.set_xlabel('per-gene SD over matched regions')
        ax.set_ylabel('genes')
        ax.set_ylim(0, 520)
        ax.legend(frameon=False, loc='upper right', bbox_to_anchor=(1.02, 1.04), fontsize='small',
                  title='median SD: dashed (Beauchamp) → filled (scaled)', title_fontsize=20)
        ax.set_title('Inputs: Beauchamp X, global scale per species', loc='left', pad=16)

        # B: targets in group order
        for k, (sp, rows) in enumerate((('human', T['matched_human']), ('mouse', mm))):
            ax = fig.add_subplot(gs[0, 1 + k])
            g = T[f'group_{sp}'][rows]
            o = rows[order_by_group(g, order)]
            Y = T[f'Y_{sp}'][np.ix_(o, o)]
            im = ax.imshow(Y, cmap='viridis', vmin=0, vmax=np.nanpercentile(Y, 99), interpolation='nearest')
            strip(ax, T[f'group_{sp}'][o], gc, 'top')
            strip(ax, T[f'group_{sp}'][o], gc, 'left')
            ax.set_xticks([])
            ax.set_yticks([])
            name = SPECIES[sp[0]][0]
            lab = 'SC_QSI_INVVOL_MEDLOG' if sp == 'human' else 'D7.7 symmetrised NCD median-log'
            ax.set_title(f'{name.capitalize()} SC, matched ({len(o)} regions)\n{lab}', loc='left', pad=40,
                         fontsize='medium')
            cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
            cb.ax.tick_params(labelsize='small')

        # C: SC vs relative distance
        ax = fig.add_subplot(gs[1, 0])
        ax2 = ax.twinx()
        for sp, rows in (('human', T['matched_human']), ('mouse', mm)):
            name, col = SPECIES[sp[0]]
            iu = np.triu_indices(len(rows), 1)
            sub = np.ix_(rows, rows)
            d, y, e = T[f'D_{sp}'][sub][iu], T[f'Y_{sp}'][sub][iu], T[f'E_{sp}'][sub][iu]
            c, m, f = binned(d, y, e)
            ax.plot(c, m / m.max(), '-o', color=col, lw=3, ms=9, label=f'{name} mean SC (/ max bin)')
            ax2.plot(c, f, ':', color=col, lw=3)
        ax.set_xlabel('relative distance (d / d99)')
        ax.set_ylabel('mean SC (/ max bin)')
        ax2.set_ylabel('edge-existence fraction (dotted)')
        ax2.set_ylim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, loc='center right', bbox_to_anchor=(1.0, 0.62), fontsize='small')
        ax.set_title('Targets vs distance (matched pairs)', loc='left', pad=16)

        # D: group x group mean SC, human vs mouse
        G = {}
        for sp, rows in (('human', T['matched_human']), ('mouse', mm)):
            g = T[f'group_{sp}'][rows]
            Y = T[f'Y_{sp}'][np.ix_(rows, rows)].astype(float).copy()
            np.fill_diagonal(Y, np.nan)
            G[sp] = np.array([[np.nanmean(Y[np.ix_(g == a, g == b)]) if ((g == a).sum() > (a == b)) else np.nan
                               for b in order] for a in order])
        ax = fig.add_subplot(gs[1, 1])
        n = len(order)
        Hn, Mn = G['human'] / np.nanmax(G['human']), G['mouse'] / np.nanmax(G['mouse'])
        comb = np.where(np.tri(n, k=0, dtype=bool), Hn, Mn)  # lower = human, upper = mouse
        cmap = plt.get_cmap('viridis').copy()
        cmap.set_bad('0.85')  # single-region groups have no within-group pair
        ax.imshow(comb, cmap=cmap, vmin=0, vmax=1, interpolation='nearest')
        ax.plot([-0.5, n - 0.5], [-0.5, n - 0.5], color='white', lw=2)
        ax.set_xticks(range(n), [short(g) for g in order], rotation=90, fontsize=18)
        ax.set_yticks(range(n), [short(g) for g in order], fontsize=18)
        for t, g in zip(ax.get_xticklabels(), order):
            t.set_color(tuple(np.array(gc[g]) * 0.75))
        for t, g in zip(ax.get_yticklabels(), order):
            t.set_color(tuple(np.array(gc[g]) * 0.75))
        ax.text(0.03, 0.04, 'human', transform=ax.transAxes, color='white', fontweight='bold', fontsize='small')
        ax.text(0.97, 0.94, 'mouse', transform=ax.transAxes, color='white', fontweight='bold', fontsize='small',
                ha='right', va='top')
        ax.set_title('Group × group mean SC (/ max)', loc='left', pad=16)

        ax = fig.add_subplot(gs[1, 2])
        iu = np.triu_indices(n)
        h, m = Hn[iu], Mn[iu]
        ok = ~np.isnan(h) & ~np.isnan(m)
        diag = (iu[0] == iu[1])[ok]
        ax.scatter(h[ok][~diag], m[ok][~diag], s=90, color='0.45', alpha=0.7, edgecolor='none', label='between groups')
        ax.scatter(h[ok][diag], m[ok][diag], s=220, c=[gc[order[i]] for i in iu[0][ok][diag]], edgecolor='black',
                   lw=1.2, label='within group', zorder=3)
        r, rs = stats.pearsonr(h[ok], m[ok])[0], stats.spearmanr(h[ok], m[ok])[0]
        ax.text(0.03, 0.96, f'r = {r:.2f}, ρ = {rs:.2f}\n{ok.sum()} group pairs', transform=ax.transAxes, va='top')
        ax.set_xlabel('human group-pair SC (/ max)')
        ax.set_ylabel('mouse group-pair SC (/ max)')
        ax.legend(frameon=False, loc='upper right', fontsize='small')
        ax.set_title('Do the targets agree at group level?', loc='left', pad=16)

        for lab, (px, py) in (('A', (0.01, 0.95)), ('B', (0.355, 0.95)), ('C', (0.01, 0.47)), ('D', (0.355, 0.47))):
            fig.text(px, py, lab, fontsize=48, fontweight='bold')
        save(fig, 'ch7_9_transfer_inputs')
    print(f'group-level SC agreement: r {r:.2f}, rho {rs:.2f} over {ok.sum()} group pairs')


if __name__ == '__main__':
    main()
