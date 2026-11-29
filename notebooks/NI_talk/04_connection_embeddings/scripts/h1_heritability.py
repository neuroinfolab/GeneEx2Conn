"""Ch4 H1, analysis 3 figures (draw only; seconds): is SMT error larger for more or less heritable FC edges?

Reads cache/heritability/ (heritability_stats.py: Raghav 2026 ACEE / ADEE edge heritability A from HCP twins, day 1 /
day 2 FC; error vs A bundles per split) and reuses the h1_story.py panels, house style and brain renders.

  figures/h1_unexplained/smt/
    3_error_vs_heritability/ch4_h1_heritability_overview_FC.png   Schaefer-400 matrices sorted by Yeo network. Top: mean
                         FC | variability | variability beyond strength | SMT |error| spatial | random (pooled held-out
                         edges; untested pairs grey). Bottom: r_TR (day 1 vs day 2) | A | C | E | measurement error (1 - r_TR);
                         edges without a twin-model decomposition grey.
    3_error_vs_heritability/ch4_h1_heritability_FC_<K>.png   2 x 2 (as the variability slide): SMT error map over the
                         heritability map | Regions (raw, beyond regional strength; spin tests) over Connections (error vs A
                         beyond strength; the regression spelled out).
    3_error_vs_heritability/ch4_h1_heritability_sa_FC.png   where heritable edges sit on the S-A axis (split-free):
                         regional h2 vs S-A rank (spin test) | S-A x S-A grid of mean A | A per tercile edge type
                         (S-S / S-A / A-A; A-A - S-S spin-tested).
    supplementary/ch4_h1_heritability_vs_variability_FC.png   what heritability travels with: A per decile of variability,
                         variability beyond strength, reliability r_TR, strength (edges), and regional h2 vs variability.

  python .../h1_heritability.py --maps-only && bash .../render_brain.sh --maps h1_h2_FC_cortex && python .../h1_heritability.py
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h1_story as hst  # noqa: E402  (panels, style, brains; enters the repo root)

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _shared.style import use_style  # noqa: E402

sf = hst.sf
CACHE = hst.CH4 / 'cache' / 'heritability'
OUT = hst.OUT
ATLAS = hst.CH4.parents[2] / 'data' / 'atlases' / 'atlas-4S456Parcels_dseg_reformatted.csv'

# ============================================================================================== KNOBS
H2_CMAP = 'Greens'                         # heritability (distinct from variability GnBu, error Reds, S-A yellow / purple)
H2_COLOR = mpl.colormaps[H2_CMAP](0.8)
H2_MAP = 'h1_h2_FC_cortex'
MATS_TOP = [('mean_fc', 'Mean FC', 'RdBu_r'), ('variability', 'Variability (SD)', sf.VAR_CMAP),
            ('variability_after_strength', 'Variability beyond strength', sf.VAR_CMAP),
            ('err_spatial', 'SMT |error|, spatial split', sf.ERR_CMAP), ('err_random', 'SMT |error|, random split', sf.ERR_CMAP)]
MATS_BOT = [('rtr', 'Test-retest r (day 1 vs 2)', 'viridis'), ('A', 'Heritability A', H2_CMAP), ('C', 'Shared environment C', 'Blues'),
            ('E', 'Unique environment E', 'Oranges'), ('err', 'Measurement error 1 − r$_{TR}$', 'Greys')]
FEAT_H2 = [('variability', 'Variability (SD)'), ('variability_after_strength', 'Variability beyond strength'),
           ('rtr', 'Test-retest r$_{TR}$'), ('strength', 'Strength |mean FC|')]


# ============================================================================================== data
def edges():
    z = np.load(CACHE / 'edges_FC_S400.npz', allow_pickle=True)
    H = {k: z[k] for k in z.files if k != 'meta'}
    H['meta'] = json.loads(str(z['meta']))
    return H


def hbundle(kind):
    d = CACHE / (f'FC_{kind}' if hst.SCOPE == 'seed' else f'FC_{kind}_{hst.SCOPE}')
    if not (d / 'meta.json').exists():
        return None
    B = {f.stem: pd.read_csv(f) for f in d.glob('*.csv')}
    B['meta'] = json.loads((d / 'meta.json').read_text())
    B['error_matrix'] = np.load(d / 'error_matrix.npy')
    return B


def h2_spec():
    B = hbundle('spatial') or hbundle('random')
    v = B['regional'].h2.values
    return v, H2_CMAP, *hst.lims(v), 'mean A'


# ============================================================================================ panels
def net_order():
    nets = pd.read_csv(ATLAS).network_label.values[:400]
    order = [n for n in sf.NET_COLORS if n in set(nets)]
    idx = np.lexsort((np.arange(400), [order.index(n) for n in nets]))
    return idx, nets[idx], order


def matrix(ax, M, title, cmap, sym=False):
    idx, nets, order = net_order()
    M = M[np.ix_(idx, idx)].astype(float)
    np.fill_diagonal(M, np.nan)
    v = M[np.isfinite(M)]
    if sym:
        m = np.quantile(np.abs(v), 0.99); lo, hi = -m, m
    else:
        lo, hi = np.quantile(v, [0.02, 0.98])
    cm = mpl.colormaps[cmap].copy()
    cm.set_bad('0.86')
    im = ax.imshow(M, cmap=cm, vmin=lo, vmax=hi, interpolation='nearest')
    bounds = np.r_[0, np.cumsum([np.sum(nets == n) for n in order])]
    for a, b, n in zip(bounds[:-1], bounds[1:], order):  # network bars on the left and top
        ax.add_patch(mpl.patches.Rectangle((-14, a - 0.5), 10, b - a, color=sf.NET_COLORS[n], clip_on=False, lw=0))
        ax.add_patch(mpl.patches.Rectangle((a - 0.5, -14), b - a, 10, color=sf.NET_COLORS[n], clip_on=False, lw=0))
    ax.set_xlim(-0.5, 399.5); ax.set_ylim(399.5, -0.5)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize='small', pad=12)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize='xx-small', length=2)
    cb.ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))


# =========================================================================================== figures
def fig_overview():
    H = edges()
    mats = {}
    for k in ['mean_fc', 'variability', 'variability_after_strength', 'rtr', 'A', 'C', 'E', 'err']:
        M = np.full((400, 400), np.nan)
        M[np.triu_indices(400, 1)] = H[k]
        mats[k] = np.fmax(M, M.T)
    for kind in ('spatial', 'random'):
        B = hbundle(kind)
        mats[f'err_{kind}'] = B['error_matrix'] if B is not None else np.full((400, 400), np.nan)
    fig, axes = plt.subplots(2, 5, figsize=(13.33, 5.3))
    fig.subplots_adjust(wspace=0.35, hspace=0.08, bottom=0.1)
    for r, row in enumerate((MATS_TOP, MATS_BOT)):
        for ax, (k, title, cmap) in zip(axes[r], row):
            matrix(ax, mats[k], title, cmap, sym=k == 'mean_fc')
    m = H['meta']
    frac = {k: np.mean(H['model'] == i) for i, k in enumerate(['n/a', 'ACEE', 'ADEE', 'epistatic'])}
    h = [mpl.patches.Patch(color=sf.NET_COLORS[n], label=n) for n in net_order()[2]]
    fig.legend(handles=h, loc='lower center', ncol=7, bbox_to_anchor=(0.5, 0.0), fontsize='x-small', frameon=False,
               handlelength=1.0, columnspacing=1.2)
    fig.text(0.01, -0.03, f'FC, Schaefer-400 cortex sorted by Yeo network. Mean FC / variability: HCP population (4 runs). Twin '
             f'model (Raghav et al. 2026, ACEE / ADEE) on day-level FC (LR + RL averaged per day; {m["n_subjects"]} subjects '
             f'with both days, {m["n_mz"]} MZ / {m["n_dz"]} DZ pairs): r$_{{TR}}$ = day 1 vs day 2; A, C from cross-twin r '
             f'(500 draws of 80% of pairs). Model: ACEE {frac["ACEE"]:.0%}, ADEE {frac["ADEE"]:.0%}, epistatic '
             f'{frac["epistatic"]:.0%}, not applicable {frac["n/a"]:.0%} (grey). SMT error: held-out edges of the 4 folds '
             f'pooled (pairs never held out together grey).', fontsize='x-small', color='0.4', wrap=True)
    return fig


def fig_slide(kind):
    """2 x 2, as the variability slide: SMT error over heritability maps | Regions over Connections (beyond strength)."""
    B, Bh = hst.bundle('FC', kind, 'cortex'), hbundle(kind)
    if B is None or Bh is None:
        return None
    ne = f'h1_error_FC_{kind}_{hst.SCOPE}_cortex'
    F = Bh['fits']
    f = F[(F.level == 'edge') & (F.model == 'smt_null') & (F.adjust == 'strength')].iloc[0]
    note = (f'FC, {hst.KIND_LABEL[kind].lower()}, held-out cortex-cortex edges with a twin-model heritability A '
            f'({Bh["meta"]["frac_h2"]:.0%} of held-out edges; HCP twins, Raghav et al. 2026 ACEE / ADEE; {hst.scope_note(B)}). '
            + hst.edge_note(B, 'A', nb=Bh['meta']['n_boot']) +
            f' Spin-null SMT, same model: β = {f.slope:+.2f}, 95% CI [{f.lo:+.2f}, {f.hi:+.2f}].')
    return hst.slide22(Bh, Bh, (ne, hst.brain_specs('FC', kind, 'cortex')[ne], 'SMT |error|\n(held-out regions)'),
                       (H2_MAP, h2_spec(), 'Heritability (mean A over edges)'), 'h2', 'Heritability (A)', H2_COLOR,
                       B['meta']['n_regions'], note)


def fig_sa_h2():
    """Where heritable edges sit on the S-A axis (all cortical edges with A; split-free)."""
    B = hbundle('spatial') or hbundle('random')
    G, T = pd.read_csv(CACHE / 'sa_h2_grid.csv'), pd.read_csv(CACHE / 'sa_h2_types.csv').set_index('type')
    tests = pd.read_csv(CACHE / 'sa_h2_tests.csv').set_index('contrast')
    fig = plt.figure(figsize=(12.0, 4.0))
    gs = fig.add_gridspec(1, 3, wspace=0.55)
    ax = fig.add_subplot(gs[0, 0])
    R = B['regional'].iloc[:400]
    ax.scatter(R.sa, R.h2, s=7, color='0.78', lw=0, alpha=0.7)
    hst.fit_line(ax, B, 'region', 'sa', 'h2', color=H2_COLOR)
    C = B['regional_curves']
    c = C[(C.x == 'sa') & (C.y == 'h2')].sort_values('q')
    hst.bin_points(ax, c.x_mid.values, c['mean'].values, c.lo.values, c.hi.values, H2_COLOR)
    ax.text(0.04, 0.97, hst.spin_text(B, ('h2', 'sa')), transform=ax.transAxes, va='top', fontsize='x-small')
    ax.set_xticks([1, 400], hst.SA_POLES)
    ax.get_xticklabels()[0].set_ha('left'); ax.get_xticklabels()[1].set_ha('right')
    ax.set_xlabel('S-A rank (Sydnor 2021)'); ax.set_ylabel('Regional heritability (mean A)')
    lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.2 * (hi - lo))
    ax.set_box_aspect(1); ax.set_title('Regions', fontweight='bold')
    hst.panel_grid(fig.add_subplot(gs[0, 1]), G, 'h2', 'Edge heritability A', cmap=H2_CMAP)
    ax = fig.add_subplot(gs[0, 2])
    order = hst.TERCILES
    d = T.loc[order]
    x = np.arange(len(order))
    ax.plot(x, d['mean'], color=H2_COLOR, lw=1.8)
    hst.bin_points(ax, x, d['mean'].values, d.lo.values, d.hi.values, H2_COLOR, ms=6)
    ax.set_xticks(x, order)
    for xi, cv in zip(x, (0.0, 0.5, 1.0)):
        ax.add_patch(mpl.patches.Rectangle((xi - 0.2, -0.04), 0.4, 0.022, color=sf.SA_CMAP(cv), transform=ax.get_xaxis_transform(),
                                           clip_on=False))
    ax.tick_params(axis='x', pad=11, length=0)
    ax.set_xlim(-0.45, len(order) - 0.55)
    ax.set_ylabel('Edge heritability A (mean)')
    lines = [f'{lab} = {t.value:+.3f}, 95% CI [{t.lo:+.3f}, {t.hi:+.3f}], p$_{{spin}}$ {hst.fmt_p(t.p_spin, eq=True)}'
             for lab, t in (('A–A − S–S', tests.loc['A-A - S-S']), ('within − cross', tests.loc['ends - cross']))]
    ax.text(0.5, -0.2, '\n'.join(lines), transform=ax.transAxes, ha='center', va='top', fontsize='x-small', color='0.25',
            linespacing=1.5)
    ax.set_box_aspect(1); ax.set_title('Edge types (S-A terciles)', fontweight='bold')
    n = int(tests.n_edges.iloc[0])
    fig.text(0.02, -0.08, f'FC, Schaefer-400 cortex, all {n:,} edges with a twin-model heritability (Raghav et al. 2026 ACEE / ADEE; '
             f'not split-dependent). Regions: mean A over each parcel\'s edges, least-squares fit (95% band), decile means (95% '
             f'CIs, parcels resampled), spin test (1,000 rotations). Grid: edges by the S-A deciles of their endpoints (cell means). '
             f'Edge types: both endpoints in the bottom / top third (S–S, A–A) or one in each (S–A); within − cross = mean(S–S, A–A) − S–A; 95% CIs: '
             f'{int(tests.n_boot.iloc[0])} region-bootstrap resamples; p$_{{spin}}$: S-A ranks rotated across parcels (1,000 spins).',
             fontsize='x-small', color='0.4', wrap=True, va='top')
    return fig


def fig_vs_variability():
    F = pd.read_csv(CACHE / 'features.csv')
    B = hbundle('spatial')
    fig, axes = plt.subplots(1, 5, figsize=(10.0, 2.25), constrained_layout=True)
    for ax, (f, lab) in zip(axes, FEAT_H2):
        s = F[(F.kind == 'A_by') & (F.a == f)].sort_values('q')
        ax.plot(s.x_mid, s.value, '-o', color=H2_COLOR, ms=2.5, lw=1.2)
        ax.fill_between(s.x_mid, s.lo, s.hi, color=H2_COLOR, alpha=0.18, lw=0)
        rho = F[(F.kind == 'spearman') & (F.a == 'A') & (F.b == f)].value.iloc[0]
        ax.text(0.04, 0.96, f'ρ = {rho:.2f}', transform=ax.transAxes, va='top', fontsize='x-small')
        ax.set_xlabel(lab, fontsize='small')
        ax.set_ylabel('Heritability A (edges)' if f == FEAT_H2[0][0] else '', fontsize='small')
        ax.set_box_aspect(1)
        ax.tick_params(labelsize='x-small')
    hst.share(list(axes[:4]), 'y')
    ax = axes[-1]
    R = B['regional'].iloc[:400]
    ax.scatter(R.variability, R.h2, s=4, color='0.7', lw=0)
    hst.fit_line(ax, B, 'region', 'variability', 'h2', color=H2_COLOR, lw=1.2)
    sp = B['spin'].set_index(['a', 'b']).loc[('h2', 'variability')]
    ax.text(0.04, 0.96, f'ρ = {sp.rho:.2f}, p$_{{spin}}$ {hst.fmt_p(sp.p_spin, eq=True)}', transform=ax.transAxes, va='top',
            fontsize='x-small')
    ax.set_xlabel('Regional variability (SD)', fontsize='small')
    ax.set_ylabel('Regional heritability', fontsize='small')
    ax.set_box_aspect(1)
    ax.tick_params(labelsize='x-small')
    for a, s in zip(axes, 'ABCDE'):
        hst.letter(a, s, x=-0.28)
    fig.text(0.0, -0.06, 'Edges with a twin-model heritability (ACEE / ADEE). Lines: mean A per decile, bands: interquartile '
             'range; ρ: Spearman over edges. E: 400 parcels, spin test (1,000 rotations).', fontsize='xx-small', color='0.4')
    return fig


def save(fig, out, slide):
    if fig is None:
        print(f'{out.name}: no bundle yet')
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300 if slide else hst.DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {out.relative_to(hst.CH4)}', flush=True)


def main(a):
    hst.SCOPE = a.scope
    use_style('print')
    if a.maps_only:
        v, cmap, lo, hi, _ = h2_spec()
        hst.write_map(H2_MAP, v, cmap, lo, hi, [hst.CORTEX_VIEW])
        print(f'map written; now: bash notebooks/NI_talk/04_connection_embeddings/scripts/render_brain.sh --maps {H2_MAP}')
        return
    d = hst.scope_out() / '3_error_vs_heritability'
    sx = '' if hst.SCOPE == 'seed' else f'_{hst.SCOPE}'
    with mpl.rc_context(hst.SLIDE_RC):
        if 'overview' in a.figs:
            save(fig_overview(), d / f'ch4_h1_heritability_overview_FC{sx}.png', True)
        if 'slide' in a.figs:
            for kind in hst.KIND_LABEL:
                save(fig_slide(kind), d / f'ch4_h1_heritability_FC_{kind}{sx}.png', True)
        if 'sa' in a.figs:
            save(fig_sa_h2(), d / 'ch4_h1_heritability_sa_FC.png', True)
    if 'supplementary' in a.figs:
        save(fig_vs_variability(), hst.scope_out() / 'supplementary' / 'ch4_h1_heritability_vs_variability_FC.png', False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--figs', nargs='+', default=['overview', 'slide', 'sa', 'supplementary'],
                   choices=('overview', 'slide', 'sa', 'supplementary'))
    p.add_argument('--maps-only', action='store_true')
    p.add_argument('--scope', default='seed', choices=('seed', 'pooled'))
    main(p.parse_args())
