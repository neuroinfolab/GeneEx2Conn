"""Ch4 H1 story, stage 2 (CPU, login; seconds per figure): draws the H1 figures from the cached bundles only.

Question: is SMT error larger for connections that vary more between people (beyond strength, the one control: variance
scales with strength by construction), and how does error sit on the sensorimotor-association (S-A) axis?
Run h1_story_stats.py first (cache/h1/<T>_<kind>_seed_<view>/; all 4 folds of seed 42 pooled). Nothing here recomputes
statistics; every design choice lives in the KNOBS block. Brains: house render = yabplot Schaefer-400 on the inflated
surface, sharp parcels, left lateral + medial (render_brain.py view cortex_inflated); --maps-only writes the maps,
render_brain.sh renders them (cached by content), then the figures read the PNGs.

Figures (T = FC; SC retired 2026-11-25 to superseded/; K = spatial | random; cortex-cortex edges; --views full adds subcortex, files suffixed _full):
  figures/h1_unexplained/smt/
    1_error_vs_variability/ch4_h1_variability_<T>_<K>.png   2 x 2: SMT error map over the variability map | Regions
                         (400 parcels; raw and beyond regional strength, spin tests) over Connections (error vs variability
                         beyond strength: least-squares fit + decile means; beta, 95% CI, bootstrap p, partial r, n).
                         FC spatial is copied to slides/what_types_of_edges_can_t_we_predict/.
    2_error_vs_sa_axis/ch4_h1_sa_<T>_<K>.png   S-A axis map (poles labelled) + edge types (terciles, beyond strength; SMT vs
                         spin-null SMT, spin-tested); grids: variability raw / beyond strength; SMT |error| raw / beyond
                         strength and spin-null |error| beyond strength (shared scale).
    2_error_vs_sa_axis/ch4_h1_sa_edge_types_<T>.png   edge types, both splits; terciles and quintiles.
    supplementary/ch4_h1_<fig>_<T>.png   sa_profile (error along the axis by edge position / span), regional (scatters
                         with fits + spin tests), slopes (error per feature decile; variability slope vs spin null),
                         commonality, features (what variability travels with).

  python .../h1_story.py --maps-only && bash .../render_brain.sh --maps <printed names> && python .../h1_story.py \
         [--figs variability sa sa_edge_types sa_profile regional slopes commonality features] [--targets FC SC]
         [--views cortex full]
"""
import argparse
import functools
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import paths  # noqa: E402
import h1_smt_figures as sf  # noqa: E402  (colours, crop / rescale helpers; enters the repo root)
import runs  # noqa: E402

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from _shared.style import NEUTRAL, use_style  # noqa: E402

CH4 = paths.chapter_dir(4)
CACHE = CH4 / 'cache' / 'h1'
OUT = CH4 / 'figures' / 'h1_unexplained' / 'smt'
DIRS = {'variability': '1_error_vs_variability', 'sa': '2_error_vs_sa_axis', 'sa_edge_types': '2_error_vs_sa_axis'}
SCOPE_DIRS = {'seed': 'seed42', 'pooled': 'pooled'}  # smt/<scope>/<section>/; pooled = every cached seed (README.md)


def scope_out():
    return OUT / SCOPE_DIRS[SCOPE]

# ============================================================================================== KNOBS
NB = 10                                   # quantile bins (decile means on top of the fitted lines)
SMT = '#B64342'                           # SMT error (house FC red)
NULL = '#8C8C8C'                          # spin-null SMT
_V = mpl.colormaps[sf.VAR_CMAP]
FEAT = {  # feature -> (label, short label, colour); colours reused by the commonality segments
    'variability': ('Population variability (SD)', 'Variability', _V(0.9)),
    'strength': ('Connection strength |y|', 'Strength', '#D9822B'),
    'distance': ('Distance (mm)', 'Distance', '#6B6B6B'),
    'sa_mean': ('S-A position (mean of endpoints)', 'S-A axis', '#7B6FB0'),
    'sa_diff': ('S-A difference (|Δ| of endpoints)', 'S-A |Δ|', '#B3ABD6'),
}
ERR_FEATS = ['variability', 'strength', 'distance', 'sa_mean']
VAR_FEATS = ['strength', 'distance', 'sa_mean']
ADJ = {'raw': ('raw', '-', 'o'), 'strength': ('beyond strength', '--', 'o')}  # label, fit line style, bin marker
COMM = [('unique variability', 'only variability', FEAT['variability'][2]),
        ('variability & strength', 'shared with strength', FEAT['strength'][2]),
        ('variability & hierarchy', 'shared with S-A axis', FEAT['sa_mean'][2]),
        ('variability & distance', 'shared with distance', FEAT['distance'][2]),
        ('variability & 3+ groups', 'shared with 2+ others', _V(0.4))]
COMM_REST = ('without variability', 'other features only', NEUTRAL)
KIND_LABEL = {'spatial': 'Spatial split', 'random': 'Random split'}
KIND_COLOR = {'spatial': '#5A1F1E', 'random': SMT}
VIEW_NOTE = {'cortex': 'cortex-cortex edges', 'full': 'cortex + subcortex + cerebellum edges'}
STRENGTH_CMAP = 'Oranges'
SA_LABEL = dict(x='S-A rank', title='Sensorimotor–association axis', cbar='S-A rank (Sydnor 2021)',
                note='Sydnor 2021 S-A rank (neuromaps), Schaefer-400')
SA_POLES = ('Sensorimotor\npole', 'Association\npole')  # colour-bar ends of every S-A scale (brain, grid strips)
CORTEX_VIEW = 'cortex_inflated'           # render_brain.py: yabplot, inflated, sharp parcels, left lateral + medial
DPI = 400
SCOPE = 'seed'                            # bundle scope: seed (4 folds of seed 42) | pooled (all seeds, one error per edge);
                                          # --scope; non-default scopes write <name>_<scope>.png

SLIDE_SIZE = (13.33, 6.6)                 # 16:9 slide minus the title bar
SLIDE22_SIZE = (9.6, 6.6)                 # 2 x 2 slides (variability, heritability): brains | scatters
SLIDE_RC = {'font.size': 12, 'axes.labelsize': 12, 'axes.titlesize': 13, 'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5,
            'legend.fontsize': 11, 'lines.linewidth': 2.2, 'axes.linewidth': 1.2, 'xtick.major.width': 1.2,
            'ytick.major.width': 1.2, 'axes.labelpad': 7, 'axes.titlepad': 12, 'xtick.major.pad': 4, 'ytick.major.pad': 4,
            'legend.handletextpad': 0.6, 'legend.labelspacing': 0.5}
GRID_CMAPS = {'variability': sf.VAR_CMAP, 'variability_after_strength': sf.VAR_CMAP, 'err': sf.ERR_CMAP,
              'err_after_strength': sf.ERR_CMAP}
TERCILES = ['S–S', 'S–A', 'A–A']          # edge-type order on the tercile panels (along the axis, cross type in the middle)
MODEL = {'smt_true': ('SMT', SMT), 'smt_null': ('spin-null SMT', NULL)}
OUTCOME = {'raw': ('raw', '-'), 'after_strength': ('beyond strength', '--')}


# ============================================================================================== data
@functools.lru_cache(None)
def bundle(target, kind, view):
    d = CACHE / f'{target}_{kind}_{SCOPE}_{view}'
    if not (d / 'meta.json').exists():
        return None
    B = {f.stem: pd.read_csv(f) for f in d.glob('*.csv')}
    B['meta'] = json.loads((d / 'meta.json').read_text())
    for k in ('curves', 'commonality', 'slopes'):
        B[k]['fold'] = B[k]['fold'].astype(str)
    return B


def scope_note(B):
    """Data provenance for footnotes: dataset, folds / seeds pooled."""
    m = B['meta']
    ds = 'UKBB' if m['target'] == 'UKBB' else 'HCP'
    if m['scope'] == 'pooled':
        seeds = sorted({int(''.join(c for c in t.split('_')[1].split('f')[0] if c.isdigit())) for t in m['tags']})
        return (f'{ds}; {len(seeds)} seeds ({", ".join(map(str, seeds))}) x 4 folds, one error per edge: each model\'s '
                f'errors centred, averaged over the models that held the edge out')
    return f'{ds}; 4 folds of seed 42 pooled'


def kinds_available(target, view):
    return [k for k in KIND_LABEL if bundle(target, k, view) is not None]


def fmt_p(p, eq=False):
    return '< 0.001' if p <= 0.001 else (f'= {p:.3f}' if eq else f'{p:.3f}')


# ============================================================================================ brains
def lims(v, q=(0.02, 0.98)):
    return tuple(float(x) for x in np.nanquantile(np.asarray(v, float)[:400], q))


def brain_specs(target, kind, view):
    """name -> (values 456, cmap, vmin, vmax, colourbar label) for every brain the figures of this bundle show."""
    B = bundle(target, kind, view)
    if B is None:
        return {}
    R = B['regional']
    e, v = R.err_smt_true.values, R.variability.values
    return {f'h1_error_{target}_{kind}_{SCOPE}_{view}': (e, sf.ERR_CMAP, *lims(e), '|error|'),
            f'h1_variability_{target}_{view}': (v, sf.VAR_CMAP, *lims(v), 'SD'),
            f'h1_sa_{target}_{view}': (R.sa.values, sf.SA_CMAP, 1, 400, SA_LABEL['cbar'])}


def write_map(name, vals, cmap, vmin, vmax, views):
    """cache/brain/<name>.npz for render_brain.py: values, colour scale and its 256-colour LUT (custom maps too);
    rewritten only when the content changes, so renders stay cached."""
    cm = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    new = dict(vals=np.asarray(vals, np.float32), cmap=np.array(cm.name), vmin=float(vmin), vmax=float(vmax),
               lut=cm(np.linspace(0, 1, 256))[:, :3].astype(np.float32), views=np.array(views))
    f = sf.BRAIN / f'{name}.npz'
    sf.BRAIN.mkdir(parents=True, exist_ok=True)
    if f.exists():
        z = np.load(f, allow_pickle=True)
        if set(z.files) == set(new) and all(np.array_equal(z[k], v) for k, v in new.items()):
            return
    np.savez(f, **new)


def brain(ax, name, spec, view, title=None, ticklabels=None):
    """House cortex render (+ the subcortex render for the full view) with a colourbar underneath; ticklabels replace
    the end values (the S-A poles)."""
    vals, cmap, vmin, vmax, cbar = spec
    imgs = []
    for v in [CORTEX_VIEW] + (['subcortex'] if view == 'full' else []):
        f = sf.BRAIN / f'{name}__{v}.png'
        if not f.exists():
            print(f'  missing render {f.name}: run --maps-only, then render_brain.sh', flush=True)
        imgs.append(sf._crop(plt.imread(f), pad=8) if f.exists() else np.ones((10, 30, 4)))
    stitch(ax, imgs)
    if title:
        ax.set_title(title, pad=4)
    sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin, vmax), cmap=cmap)
    cax = ax.inset_axes([0.2, -0.13, 0.6, 0.075] if ticklabels else [0.25, -0.1, 0.5, 0.05])
    cb = ax.figure.colorbar(sm, cax=cax, orientation='horizontal')
    cb.set_ticks([vmin, vmax])
    f = '{:.0f}' if vmax > 50 else '{:.2g}'
    cb.ax.set_xticklabels(ticklabels or [f.format(vmin), f.format(vmax)])
    cb.ax.tick_params(labelsize='small' if ticklabels else 'x-small', length=2, pad=3)
    if ticklabels:
        cb.ax.get_xticklabels()[0].set_ha('left'); cb.ax.get_xticklabels()[-1].set_ha('right')
    cb.set_label(cbar, fontsize='x-small', labelpad=3)


def stitch(ax, imgs, gap=30):
    imgs = [i[..., :4] if i.shape[-1] == 4 else np.dstack([i, np.ones(i.shape[:2])]) for i in imgs]
    H = max(i.shape[0] for i in imgs)
    imgs = [sf._rescale(i, H) for i in imgs]
    ax.imshow(np.concatenate(sum([[i, np.zeros((H, gap, 4))] for i in imgs], [])[:-1], axis=1))
    ax.axis('off')


# ============================================================================================ panels
def letter(ax, s, x=-0.18, y=1.08):
    ax.text(x, y, s, transform=ax.transAxes, fontweight='bold', fontsize='large', va='bottom', ha='right')


def fit_line(ax, B, level, x, y, model='smt_true', adjust='', color=SMT, ls='-', band=True, lw=None):
    """Linear fit through the underlying data (fits / fit_bands, h1_story_stats.fits) with its bootstrap 95% band."""
    F = B['fit_bands']
    m = (F.level == level) & (F.x == x) & (F.y == y)
    if level == 'edge':
        m &= (F.model == model) & (F.adjust == adjust)
    s = F[m].sort_values('xg')
    ax.plot(s.xg, s.fit, color=color, ls=ls, lw=lw)
    if band:
        ax.fill_between(s.xg, s.lo, s.hi, color=color, alpha=0.15, lw=0)
    f = B['fits']
    mf = (f.level == level) & (f.x == x) & (f.y == y)
    if level == 'edge':
        mf &= (f.model == model) & (f.adjust == adjust)
    return f[mf].iloc[0]


def bin_points(ax, x, mean, lo, hi, color, marker='o', ms=4, filled=True):
    ax.errorbar(x, mean, yerr=[mean - lo, hi - mean], fmt=marker, color=color, ms=ms, lw=1, capsize=0,
                mfc=color if filled else 'white', mew=1.1, zorder=3)


def spin_text(B, key, prefix=''):
    sp = B['spin'].set_index(['a', 'b']).loc[key]
    return f'{prefix}ρ = {sp.rho:.2f}, p$_{{spin}}$ {fmt_p(sp.p_spin, eq=True)}'


def formal(f, n_boot, n_regions, adjusted):
    """Edge regression, spelled out: unstandardised slope with its bootstrap 95% CI and two-sided bootstrap p (resolution
    2 / n_boot), Pearson r of the plotted (added-variable) data = partial r when adjusted, n."""
    p = f'< {2 / n_boot:.3f}' if f.p_boot == 0 else f'= {f.p_boot:.3f}'
    return (f'β = {f.slope:.2f}, 95% CI [{f.lo:.2f}, {f.hi:.2f}]\np$_{{boot}}$ {p}, {"partial " if adjusted else ""}r = {f.r:.2f}\n'
            f'n = {int(f.n):,} edges, {n_regions} regions')


def panel_edges(ax, B, x, xlab, n_regions, adjs=('strength',), model='smt_true', color=SMT):
    """Edges: SMT |error| vs x as added-variable data (fold effects removed; with 'strength', both linearly residualised on
    strength, means added back): least-squares line through the edges (region-bootstrap band) + decile means; the
    regression spelled out (formal)."""
    A = B['adjusted']
    for adj in adjs:
        lab, ls, mk = ADJ[adj]
        f = fit_line(ax, B, 'edge', x, 'err', model, adj, color=color, ls=ls)
        s = A[(A.adjust == adj) & (A.outcome == model) & (A.nbins == NB)].sort_values('q')
        bin_points(ax, s.x_mid.values, s['mean'].values, s.lo.values, s.hi.values, color, mk, filled=adj == 'raw')
    sfx = ', beyond strength' if adjs == ('strength',) else ''
    ax.set_xlabel(xlab + sfx)
    ax.set_ylabel('SMT |error|' + sfx)
    ax.text(0.04, 0.97, formal(f, B['meta']['n_boot'], n_regions, adjs[-1] != 'raw'), transform=ax.transAxes, va='top',
            fontsize='x-small', linespacing=1.5)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.55 * (hi - lo))
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3)); ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
    ax.set_box_aspect(1)


def panel_regions2(ax, B, x, y, color, xlab, ylab):
    """Regions (400 parcels, grey = raw): raw (solid, filled) and beyond regional strength (dashed, open; both linearly
    residualised on regional strength, means added back): least-squares lines + decile means; spin tests."""
    R = B['regional'].iloc[:400]
    ok = np.isfinite(R[x]) & np.isfinite(R[y])
    ax.scatter(R[x][ok], R[y][ok], s=7, color='0.78', lw=0, alpha=0.7)
    C = B['regional_curves']
    for (xx, yy), (lab, ls, _), filled in (((x, y), ADJ['raw'], True), ((f'{x}_res_strength', f'{y}_res_strength'), ADJ['strength'], False)):
        fit_line(ax, B, 'region', xx, yy, color=color, ls=ls, band=filled)
        s = C[(C.x == xx) & (C.y == yy)].sort_values('q')
        bin_points(ax, s.x_mid.values, s['mean'].values, s.lo.values, s.hi.values, color, filled=filled)
    ax.text(0.04, 0.97, spin_text(B, (y, x), 'raw: ') + '\n' + spin_text(B, (f'{y}_res_strength', f'{x}_res_strength'), 'beyond strength: '),
            transform=ax.transAxes, va='top', fontsize='x-small', linespacing=1.6)
    h = [Line2D([], [], color=color, ls=ls, marker='o', mfc=color if a == 'raw' else 'white', label=lab)
         for a, (lab, ls, _) in ADJ.items()]
    ax.legend(handles=h, loc='lower right', fontsize='x-small', frameon=False, handlelength=2.2, borderaxespad=0.2)
    lo, hi = np.nanquantile(R[y][ok], [0.0, 1.0])
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.45 * (hi - lo))
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3)); ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
    ax.set_xlabel(xlab); ax.set_ylabel(ylab)
    ax.set_box_aspect(1)


def slide22(B_reg, B_edge, err_brain, x_brain, x, xlab, color, n_regions, note):
    """2 x 2 slide: brains (SMT error over x) | Regions (raw, beyond strength) over Connections (beyond strength)."""
    fig = plt.figure(figsize=SLIDE22_SIZE)
    gs = fig.add_gridspec(2, 3, width_ratios=[2.2, 0.32, 1.25], hspace=0.5, wspace=0.0)
    for r, (name, spec, title) in enumerate((err_brain, x_brain)):
        brain(fig.add_subplot(gs[r, 0]), name, spec, 'cortex', title=title)
    axr, axk = fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 2])
    panel_regions2(axr, B_reg, x, 'err_smt_true', color, f'Regional {xlab[0].lower()}{xlab[1:]}', 'Regional SMT |error|')
    panel_edges(axk, B_edge, 'variability' if x == 'variability' else 'h2', f'Edge {xlab[0].lower()}{xlab[1:]}', n_regions)
    axr.set_title('Regions', fontweight='bold')
    axk.set_title('Connections', fontweight='bold')
    fig.text(0.02, 0.0, note, fontsize='x-small', color='0.4', wrap=True, va='top')
    return fig


EDGE_NOTE = ('Connections: least-squares regression of |error| on {x} over held-out edges{fe}, both '
             'linearly residualised on edge strength (added-variable / Frisch–Waugh–Lovell; means added back); β = change in '
             '|error| per unit {x}; 95% CI and two-sided p from {nb} {strat}region-bootstrap resamples; partial r = '
             'correlation of the residuals. Regions: 400 parcels, spin tests (1,000 rotations); beyond strength = both '
             'residualised on regional strength. Lines: least-squares fits (95% band, raw); points: decile means, 95% CIs.')


def edge_note(B, x, nb=None):
    """EDGE_NOTE for this bundle: pooled scope has one error per edge (no fold term, plain region bootstrap)."""
    pooled = B['meta']['scope'] == 'pooled'
    return EDGE_NOTE.format(x=x, nb=nb or B['meta']['n_boot'], fe='' if pooled else ' with fold fixed effects',
                            strat='' if pooled else 'fold-stratified ')


def type_order(bands):
    return TERCILES if bands == 3 else ['S–S', '2–2', '3–3', '4–4', 'A–A', 'S–A']


def panel_edge_types(ax, B, bands=3, stats=True, ylabel=True, models=('smt_true', 'smt_null'), outcomes=tuple(OUTCOME)):
    """Error by edge type along the S-A axis: SMT (red) and spin-null SMT (grey), raw (solid) and beyond strength
    (dashed); 95% CIs (region bootstrap). Quintiles: within-band edges S-S ... A-A, then the cross-axis type S-A."""
    T = B['sa_edge_types']
    T = T[T.bands == bands]
    order = type_order(bands)
    x = np.arange(len(order), dtype=float)
    if bands != 3:
        x[-1] += 0.6  # cross-axis type set apart
    k = 0
    for m in models:
        lab, col = MODEL[m]
        for o in outcomes:
            olab, ls = OUTCOME[o]
            d = T[(T.model == m) & (T.outcome == o)].set_index('type').loc[order]
            dx = (k - (len(models) * len(outcomes) - 1) / 2) * 0.07
            k += 1
            seg = slice(None) if bands == 3 else slice(0, len(order) - 1)
            ax.plot(x[seg] + dx, d['mean'].values[seg], ls=ls, color=col, lw=1.8)
            bin_points(ax, x + dx, d['mean'].values, d.lo.values, d.hi.values, col, ms=5, filled=o == 'raw')
    ax.set_xticks(x, order)
    chips = [sf.SA_CMAP(0.0), sf.SA_CMAP(0.5), sf.SA_CMAP(1.0)] if bands == 3 else \
        [sf.SA_CMAP(v) for v in np.linspace(0, 1, bands)] + [sf.SA_CMAP(0.5)]
    for xi, c in zip(x, chips):
        ax.add_patch(mpl.patches.Rectangle((xi - 0.2, -0.04), 0.4, 0.022, color=c, transform=ax.get_xaxis_transform(),
                                           clip_on=False))
    ax.tick_params(axis='x', pad=11, length=0)
    ax.set_xlim(x[0] - 0.45, x[-1] + 0.45)
    if ylabel:
        ax.set_ylabel('|error|')
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
    if stats:
        t = B['sa_edge_types_tests']
        t = t[t.bands == bands].set_index(['contrast', 'model', 'outcome'])
        r, n, d = (t.loc[('A-A - S-S', m, 'after_strength')] for m in ('smt_true', 'smt_null', 'smt_true - smt_null'))
        lines = [f'A–A − S–S beyond strength: SMT {r.value:+.3f} (p$_{{spin}}$ {fmt_p(r.p_spin)})',
                 f'null {n.value:+.3f}; SMT − null {d.value:+.3f} [{d.lo:+.3f}, {d.hi:+.3f}]']
        ax.text(0.5, -0.2, '\n'.join(lines), transform=ax.transAxes, ha='center', va='top', fontsize='x-small',
                color='0.25', linespacing=1.5)
    ax.set_box_aspect(1)


def edge_type_legend(ax, loc='upper center', anchor=None, ncol=2, outcomes=tuple(OUTCOME)):
    if len(outcomes) == 1:  # one outcome: the model lines carry its style
        ls, mfc = OUTCOME[outcomes[0]][1], outcomes[0] == 'raw'
        h = [Line2D([], [], color=c, ls=ls, marker='o', mfc=c if mfc else 'white', label=l) for l, c in MODEL.values()]
    else:
        h = [Line2D([], [], color=c, lw=1.8, label=l) for l, c in MODEL.values()] + \
            [Line2D([], [], color='0.3', ls=ls, marker='o', mfc='0.3' if o == 'raw' else 'white', label=l)
             for o, (l, ls) in OUTCOME.items()]
    ax.legend(handles=h, loc=loc, bbox_to_anchor=anchor, ncol=ncol, fontsize='x-small', frameon=False, handlelength=2.2,
              columnspacing=1.0)


def grid_matrix(G, col):
    n = int(max(G.hi.max(), G.lo.max())) + 1
    M = np.full((n, n), np.nan)
    for r in G.itertuples():
        M[r.hi, r.lo] = M[r.lo, r.hi] = getattr(r, col)
    return M


def panel_grid(ax, G, col, title, vlim=None, cmap=None, cbar_label=None):
    """S-A x S-A grid (deciles of both endpoints); the strips along the axes are the S-A colour scale, ends = the poles."""
    M = grid_matrix(G, col)
    n = len(M)
    vmin, vmax = vlim or np.nanquantile(M, [0.02, 0.98])
    im = ax.imshow(M, origin='lower', cmap=cmap or GRID_CMAPS[col], vmin=vmin, vmax=vmax, interpolation='nearest')
    poles = [p.replace('\n', ' ').replace(' pole', '') for p in SA_POLES]
    ax.set_xticks([-0.5, n - 0.5], poles); ax.set_yticks([-0.5, n - 0.5], poles)
    ax.tick_params(length=0, labelsize='x-small', pad=13)
    ax.tick_params(axis='y', pad=19)
    xl, yl = ax.get_xticklabels(), ax.get_yticklabels()
    xl[0].set_ha('left'); xl[1].set_ha('right')
    for t, va in zip(yl, ('bottom', 'top')):
        t.set_rotation(90); t.set_va(va); t.set_ha('center')
    for sp in ax.spines.values():
        sp.set_visible(False)
    grad = np.linspace(0, 1, 256)[None]
    for pos, g in (([0, -0.09, 1, 0.06], grad), ([-0.09, 0, 0.06, 1], grad.T)):
        cax = ax.inset_axes(pos)
        cax.imshow(g, aspect='auto', cmap=sf.SA_CMAP, origin='lower')
        cax.axis('off')
    ax.set_xlabel('S-A decile, endpoint 1', fontsize='small', labelpad=2)
    ax.set_ylabel('S-A decile, endpoint 2', fontsize='small', labelpad=2)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    cb.ax.tick_params(labelsize='x-small', length=2)
    cb.ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    if cbar_label:
        cb.set_label(cbar_label, fontsize='x-small')
    ax.set_title(title, fontsize='medium')


# =========================================================================================== figures
def fig_variability(target, kind, view):
    """Slide 1 (2 x 2): SMT error map over the variability map | Regions (raw, beyond strength) over Connections (beyond
    strength)."""
    B = bundle(target, kind, view)
    if B is None:
        return None
    sp = brain_specs(target, kind, view)
    ne, nv = f'h1_error_{target}_{kind}_{SCOPE}_{view}', f'h1_variability_{target}_{view}'
    note = (f'{runs.measure(target)}, {KIND_LABEL[kind].lower()}, held-out {VIEW_NOTE[view]} ({scope_note(B)}). ' +
            edge_note(B, 'variability (SD across subjects)'))
    return slide22(B, B, (ne, sp[ne], 'SMT |error|\n(held-out regions)'), (nv, sp[nv], 'Population variability'),
                   'variability', 'Variability (SD)', FEAT['variability'][2], B['meta']['n_regions'], note)


def fig_sa(target, kind, view):
    """Slide 2 (2 x 4): S-A axis map / edge types (terciles, beyond strength); grids: variability raw / beyond strength
    (top), SMT |error| raw / beyond strength and the spin-null SMT beyond strength on the SMT's beyond-strength scale
    (bottom)."""
    B = bundle(target, kind, view)
    if B is None or 'sa_edge_types' not in B:
        return None
    G = B['sa_grid']
    fig = plt.figure(figsize=(SLIDE_SIZE[0] * 1.25, SLIDE_SIZE[1]))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.25, 1, 1, 1], hspace=0.6, wspace=0.45)
    ns = f'h1_sa_{target}_{view}'
    brain(fig.add_subplot(gs[0, 0]), ns, brain_specs(target, kind, view)[ns], view, title=SA_LABEL['title'], ticklabels=SA_POLES)
    axt = fig.add_subplot(gs[1, 0])
    panel_edge_types(axt, B, 3, outcomes=('after_strength',))
    edge_type_legend(axt, loc='lower left', anchor=(-0.05, 1.0), outcomes=('after_strength',))
    axt.set_title('Edge types (S-A terciles),\nbeyond strength', fontsize='medium', pad=34)
    for c, (col, lab) in enumerate((('variability', 'Variability (SD), raw'), ('variability_after_strength', 'Variability (SD), beyond strength'))):
        panel_grid(fig.add_subplot(gs[0, 1 + c]), G, col, lab)
    both = np.r_[grid_matrix(G, 'err_after_strength').ravel(), grid_matrix(G, 'err_null_after_strength').ravel()]
    shared = (float(np.nanmin(both)), float(np.nanmax(both)))  # full range: neither grid saturates
    for c, (col, lab, vl) in enumerate((('err', 'SMT |error|, raw', None), ('err_after_strength', 'SMT |error|, beyond strength', shared),
                                        ('err_null_after_strength', 'Spin-null SMT |error|,\nbeyond strength', shared))):
        panel_grid(fig.add_subplot(gs[1, 1 + c]), G, col, lab, vlim=vl, cmap=sf.ERR_CMAP)
    fig.text(0.01, -0.06, f'{runs.measure(target)}, {KIND_LABEL[kind].lower()}, held-out {VIEW_NOTE[view]} ({scope_note(B)}). S-A axis: '
             f'{SA_LABEL["note"]}. Edge types: S-A terciles of both endpoints (S–S, A–A: both in the bottom / top third; S–A: '
             f'one in each); means beyond strength, 95% CIs (regions resampled); p$_{{spin}}$: S-A ranks rotated across parcels '
             f'(1,000 spins). Grids: edges placed by the S-A deciles of their endpoints (cell means); the two beyond-strength '
             f'error grids share one colour scale. Beyond strength = minus the mean of edges of similar strength (ventiles).',
             fontsize='x-small', color='0.4', wrap=True)
    return fig


def fig_sa_edge_types(target, view):
    """Edge types along the S-A axis, both splits; terciles (top) and quintiles (bottom)."""
    kinds = [k for k in kinds_available(target, view) if 'sa_edge_types' in bundle(target, k, view)]
    if not kinds:
        return None
    fig, axes = plt.subplots(2, len(kinds), figsize=(4.6 * len(kinds), 9.4), squeeze=False)
    fig.subplots_adjust(hspace=0.62, wspace=0.32)
    for c, kind in enumerate(kinds):
        B = bundle(target, kind, view)
        for r, bands in enumerate((3, 5)):
            panel_edge_types(axes[r, c], B, bands, ylabel=c == 0)
            axes[r, c].set_title(f'{KIND_LABEL[kind]}, S-A {"terciles" if bands == 3 else "quintiles"}', fontweight='bold')
        share(list(axes[:, c]), 'y')
    edge_type_legend(axes[0, 0], loc='lower left', anchor=(0.0, 1.12), ncol=4)
    fig.text(0.02, 0.02, f'{runs.measure(target)}, held-out {VIEW_NOTE[view]} (4 folds pooled). Terciles: S–S / A–A = both endpoints in the bottom '
             f'/ top third, S–A = one in each. Quintiles: both endpoints in the same band, then the cross-axis type. 95% CIs: '
             f'regions resampled; p$_{{spin}}$: S-A ranks rotated (1,000 spins). SMT − null: 95% CI.', fontsize='x-small',
             color='0.4', wrap=True, va='top')
    return fig


def fig_sa_profile(target, view):
    """Supplementary: error along the axis by the edge's mean S-A rank (deciles of edges), all edges and by span."""
    kinds = [k for k in kinds_available(target, view) if 'sa_profile' in bundle(target, k, view)]
    if not kinds:
        return None
    fig, axes = plt.subplots(len(kinds), 2, figsize=(6.4, 2.9 * len(kinds)), squeeze=False, constrained_layout=True)
    spans = {'all': ('all edges', SMT, 1.6), 'short': ('short span', '#D98C8B', 1.0), 'long': ('long span', '#5A1F1E', 1.0)}
    for r, kind in enumerate(kinds):
        P = bundle(target, kind, view)['sa_profile']
        for c, (o, (olab, _)) in enumerate(OUTCOME.items()):
            ax = axes[r, c]
            for sp_, (lab, col, lw) in spans.items():
                s = P[(P.model == 'smt_true') & (P.outcome == o) & (P.span == sp_)].sort_values('q')
                ax.plot(s.x_mid, s['mean'], '-o', color=col, ms=2.5, lw=lw, label=lab)
                if sp_ == 'all':
                    ax.fill_between(s.x_mid, s.lo, s.hi, color=col, alpha=0.15, lw=0)
            ax.set_title(f'{KIND_LABEL[kind]}, {olab}', fontsize='medium')
            ax.set_xlabel('Edge S-A position (mean rank of endpoints)', fontsize='small')
            ax.set_ylabel('SMT |error|' if c == 0 else '', fontsize='small')
            ax.tick_params(labelsize='x-small')
        share(list(axes[r]), 'y')
    axes[0, 0].legend(fontsize='xx-small', frameon=False)
    return fig


def share(axes, which):
    if len(axes) < 2:
        return
    get, set_ = (('get_ylim', 'set_ylim') if which == 'y' else ('get_xlim', 'set_xlim'))
    lo = min(getattr(a, get)()[0] for a in axes); hi = max(getattr(a, get)()[1] for a in axes)
    for a in axes:
        getattr(a, set_)(lo, hi)


def panel_region_scatter(ax, Bk, x, y, xlab, ylab, spin_key, legend=False):
    """Regional scatter (400 cortical parcels) with linear fits and spin tests; error panels overlay both splits."""
    split_dep = any(v.startswith(('err', 'gain')) for v in (x, y))
    for i, (kind, B) in enumerate(Bk.items()):
        R = B['regional'].iloc[:400]
        ok = np.isfinite(R[x]) & np.isfinite(R[y])
        col = KIND_COLOR[kind] if split_dep else FEAT['variability'][2]
        ax.scatter(R[x][ok], R[y][ok], s=3, color=col, alpha=0.35, lw=0, label=KIND_LABEL[kind])
        fit_line(ax, B, 'region', x, y, color=col, lw=1.2)
        sp = B['spin'].set_index(['a', 'b']).loc[spin_key]
        ax.text(0.04, 0.97 - 0.09 * i, f'ρ {sp.rho:.2f}, p$_{{spin}}$ {fmt_p(sp.p_spin)}', transform=ax.transAxes, va='top',
                fontsize='xx-small', color=col)
        if not split_dep:
            break
    ax.set_xlabel(xlab, fontsize='small')
    ax.set_ylabel(ylab, fontsize='small')
    if legend and split_dep:
        ax.legend(fontsize='xx-small', loc='lower right', markerscale=2.5, handletextpad=0.1, borderaxespad=0.2)
    ax.set_box_aspect(1)
    ax.tick_params(labelsize='x-small')


def fig_regional(target, view):
    """Supplementary: regional relationships (400 cortical parcels; linear fits, spin tests)."""
    kinds = kinds_available(target, view)
    if not kinds:
        return None
    Bk = {k: bundle(target, k, view) for k in kinds}
    fig, axes = plt.subplots(1, 5, figsize=(9.0, 2.1), constrained_layout=True)
    panel_region_scatter(axes[0], Bk, 'sa', 'variability', SA_LABEL['x'], 'Regional variability (SD)', ('variability', 'sa'))
    panel_region_scatter(axes[1], Bk, 'variability', 'err_smt_true', 'Regional variability (SD)', 'Regional SMT |error|',
                         ('err_smt_true', 'variability'))
    panel_region_scatter(axes[2], Bk, 'strength', 'err_smt_true', f'Regional {target} strength', '', ('err_smt_true', 'strength'))
    panel_region_scatter(axes[3], Bk, 'sa', 'err_smt_true', SA_LABEL['x'], '', ('err_smt_true', 'sa'))
    panel_region_scatter(axes[4], Bk, 'variability_res_strength', 'err_smt_true_res_strength', 'Variability beyond strength',
                         'SMT |error| beyond strength', ('err_smt_true_res_strength', 'variability_res_strength'), legend=True)
    share(list(axes[1:4]), 'y')
    for ax, s in zip(axes, 'ABCDE'):
        letter(ax, s, x=-0.22)
    return fig


def panel_feature_error(ax, B, feats=ERR_FEATS):
    C = B['curves']
    for f in feats:
        s = C[(C.feature == f) & (C.nbins == NB) & (C.outcome == 'smt_true') & (C.fold == 'pooled')].sort_values('q')
        ax.plot(s.q + 1, s['mean'], '-o', color=FEAT[f][2], ms=2, lw=1.1, label=FEAT[f][1])
        ax.fill_between(s.q + 1, s.lo, s.hi, color=FEAT[f][2], alpha=0.12, lw=0)
    ax.set_xticks([1, NB], ['low', 'high'])
    ax.set_xlabel('Feature quantile', fontsize='small')
    ax.set_ylabel('SMT |error|', fontsize='small')
    ax.legend(fontsize='xx-small', handlelength=1.4)
    ax.set_box_aspect(1)
    ax.tick_params(labelsize='x-small')


def panel_slopes(ax, B):
    """Standardised variability slope, raw and beyond strength; SMT vs spin-null SMT; per-fold dots."""
    S = B['slopes']
    adjs = list(ADJ)
    for m, col, off in (('smt_true', SMT, -0.12), ('smt_null', NULL, 0.12)):
        s = S[(S.outcome == m) & (S.fold == 'pooled')].set_index('adjust').loc[adjs]
        y = np.arange(len(adjs)) + off
        ax.errorbar(s.beta, y, xerr=[s.beta - s.lo, s.hi - s.beta], fmt='o', color=col, ms=3, lw=1, capsize=1.5,
                    label=MODEL[m][0])
        f = S[(S.outcome == m) & (S.fold != 'pooled')]
        for k, a in enumerate(adjs):
            v = f[f.adjust == a].beta
            ax.scatter(v, np.full(len(v), k + off), s=3, color=col, alpha=0.5, lw=0)
    ax.axvline(0, color='0.5', lw=0.6)
    ax.set_yticks(range(len(adjs)), [ADJ[a][0] for a in adjs], fontsize='xx-small')
    ax.set_ylim(len(adjs) - 0.5, -0.5)
    ax.set_xlabel('Variability slope (error SD / SD)', fontsize='small')
    ax.legend(fontsize='xx-small', loc='lower right')
    ax.tick_params(labelsize='x-small')


def fig_slopes(target, view):
    """Supplementary: error per feature decile (A); the variability slope raw / beyond strength vs the spin-null SMT (B)."""
    kinds = kinds_available(target, view)
    if not kinds:
        return None
    fig, axes = plt.subplots(len(kinds), 2, figsize=(5.6, 1.95 * len(kinds)), squeeze=False, constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1, 1.25]))
    for r, kind in enumerate(kinds):
        B = bundle(target, kind, view)
        panel_feature_error(axes[r, 0], B)
        panel_slopes(axes[r, 1], B)
        axes[r, 0].set_ylabel(f'{KIND_LABEL[kind]}\nSMT |error|', fontsize='small')
        if r:
            axes[r, 0].get_legend().remove(); axes[r, 1].get_legend().remove()
    share(list(axes[:, 0]), 'y'); share(list(axes[:, 1]), 'x')
    for ax, s in zip(axes[0], 'AB'):
        letter(ax, s, x=-0.25)
    return fig


def panel_comm(ax, B):
    K = B['commonality']
    k = K[(K.outcome == 'smt_true') & (K.fold == 'pooled')].set_index('component')
    r2 = k.r2.clip(lower=0)
    bars = [('Variability\nalone', COMM, k.loc['variability total']), ('All\nfeatures', COMM + [COMM_REST], k.loc['total R2'])]
    for y, (lab, segs, tot) in enumerate(bars):
        left = 0.0
        for c, _, col in segs:
            ax.barh(y, r2[c], left=left, color=col, height=0.6, lw=0)
            left += r2[c]
        ax.errorbar(tot.r2, y, xerr=[[tot.r2 - tot.lo], [tot.hi - tot.r2]], fmt='none', ecolor='k', elinewidth=0.6, capsize=1.5)
        ax.text(tot.hi + 0.01, y, f'{tot.r2:.2f}', va='center', fontsize='xx-small')
    uniq = 100 * k.loc['unique variability', 'r2'] / k.loc['variability total', 'r2']
    ax.text(0.98, 0.04, f'{uniq:.0f}% of variability’s R² is unique\n{100 * (1 - k.loc["total R2", "r2"]):.0f}% of error unexplained',
            transform=ax.transAxes, ha='right', va='bottom', fontsize='xx-small', color='0.35', linespacing=1.3)
    ax.set_yticks(range(len(bars)), [b[0] for b in bars], fontsize='xx-small')
    ax.set_ylim(len(bars) + 0.05, -0.6)
    ax.set_xlim(0, max(b[2].hi for b in bars) * 1.3)
    ax.set_xlabel('R² of SMT |error|', fontsize='small')
    ax.tick_params(labelsize='x-small')


def fig_commonality(target, view):
    """Supplementary: how much of the error variance variability explains, and how much of that is its own."""
    kinds = kinds_available(target, view)
    if not kinds:
        return None
    fig, axes = plt.subplots(1, len(kinds), figsize=(3.3 * len(kinds) + 0.6, 2.0), squeeze=False, constrained_layout=True)
    for ax, kind in zip(axes[0], kinds):
        panel_comm(ax, bundle(target, kind, view))
        ax.set_title(KIND_LABEL[kind], fontsize='medium')
    axes[0, -1].legend(handles=[mpl.patches.Patch(color=c, label=lab) for _, lab, c in COMM + [COMM_REST]], loc='upper left',
                       bbox_to_anchor=(1.02, 1.0), fontsize='xx-small', handlelength=1.1, frameon=False)
    return fig


def fig_features(target, view):
    """Supplementary: what variability travels with (edges): variability per decile of strength, distance, S-A; Spearman."""
    kinds = kinds_available(target, view)
    if not kinds:
        return None
    F = bundle(target, kinds[0], view)['features']
    fig, axes = plt.subplots(1, len(VAR_FEATS) + 1, figsize=(7.2, 2.0), constrained_layout=True)
    for ax, f in zip(axes, VAR_FEATS):
        s = F[(F.kind == 'variability_by') & (F.a == f)].sort_values('q')
        ax.plot(s.x_mid, s.value, '-o', color=FEAT[f][2], ms=2, lw=1.1)
        ax.fill_between(s.x_mid, s.lo, s.hi, color=FEAT[f][2], alpha=0.15, lw=0)
        rho = F[(F.kind == 'spearman') & (F.a == 'variability') & (F.b == f)].value.iloc[0]
        ax.text(0.04, 0.96, f'ρ {rho:.2f}', transform=ax.transAxes, va='top', fontsize='x-small')
        ax.set_xlabel(FEAT[f][0], fontsize='small')
        ax.set_ylabel('Variability (SD)' if f == VAR_FEATS[0] else '', fontsize='small')
        ax.set_box_aspect(1)
        ax.tick_params(labelsize='x-small')
    share(list(axes[:len(VAR_FEATS)]), 'y')
    names = ['variability'] + VAR_FEATS
    M = F[F.kind == 'spearman'].pivot(index='a', columns='b', values='value').loc[names, names].values
    ax = axes[-1]
    ax.imshow(np.where(np.eye(len(names), dtype=bool), np.nan, M), cmap='RdBu_r', vmin=-1, vmax=1)
    for i, j in itertools.product(range(len(names)), repeat=2):
        if i != j:
            ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=4.5, color='w' if abs(M[i, j]) > 0.6 else 'k')
    ax.set_xticks(range(len(names)), [FEAT[n][1] for n in names], rotation=45, ha='right', fontsize='xx-small')
    ax.set_yticks(range(len(names)), [FEAT[n][1] for n in names], fontsize='xx-small')
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title('Spearman ρ (edges)', fontsize='small')
    for ax, s in zip(axes, 'ABCD'):
        letter(ax, s, x=-0.25)
    return fig


PER_KIND = {'variability': fig_variability, 'sa': fig_sa}                       # slides, one per split (SLIDE_RC)
PER_TARGET = {'sa_edge_types': fig_sa_edge_types, 'sa_profile': fig_sa_profile, 'regional': fig_regional,
              'slopes': fig_slopes, 'commonality': fig_commonality, 'features': fig_features}
SLIDE_STYLE = {'variability', 'sa', 'sa_edge_types'}


def out_path(name, target, view, kind=None):
    sfx = ('' if view == 'cortex' else f'_{view}') + ('' if SCOPE == 'seed' else f'_{SCOPE}')
    d = scope_out() / DIRS.get(name, 'supplementary')
    return d / (f'ch4_h1_{name}_{target}_{kind}{sfx}.png' if kind else f'ch4_h1_{name}_{target}{sfx}.png')


def save(fig, out, slide):
    if fig is None:
        print(f'{out.name}: no bundle yet')
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300 if slide else DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {out.relative_to(CH4)}', flush=True)


def maps_only(targets, views):
    """Write every brain map the figures need (cache/brain/<name>.npz); render with render_brain.sh."""
    names = []
    for target, view, kind in itertools.product(targets, views, KIND_LABEL):
        for name, (v, cmap, lo, hi, _) in brain_specs(target, kind, view).items():
            write_map(name, v, cmap, lo, hi, [CORTEX_VIEW] + (['subcortex'] if view == 'full' else []))
            names.append(name)
    print('maps written; now: bash notebooks/NI_talk/04_connection_embeddings/scripts/render_brain.sh --maps ' +
          ' '.join(sorted(set(names))))


def main(a):
    global SCOPE
    SCOPE = a.scope
    use_style('print')
    if a.maps_only:
        return maps_only(a.targets, a.views)
    for target, view in itertools.product(a.targets, a.views):
        for name in a.figs:
            with mpl.rc_context(SLIDE_RC if name in SLIDE_STYLE else {}):
                if name in PER_KIND:
                    for kind in KIND_LABEL:
                        save(PER_KIND[name](target, kind, view), out_path(name, target, view, kind), True)
                else:
                    save(PER_TARGET[name](target, view), out_path(name, target, view), name in SLIDE_STYLE)
    if a.copy_slide and 'variability' in a.figs:  # slide-ready copy of the main figure (FC, spatial, cortex), opt-in
        src = out_path('variability', 'FC', 'cortex', 'spatial')
        dst = CH4.parent / 'slides' / 'what_types_of_edges_can_t_we_predict' / src.name
        if src.exists() and dst.parent.exists():
            import shutil
            shutil.copy(src, dst)
            print(f'copied to slides/{dst.parent.name}/')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--figs', nargs='+', default=list(PER_KIND) + list(PER_TARGET), choices=list(PER_KIND) + list(PER_TARGET))
    p.add_argument('--targets', nargs='+', default=['FC'], help='SC retired 2026-11-25 (bundles kept)')
    p.add_argument('--views', nargs='+', default=['cortex'], choices=('cortex', 'full'))
    p.add_argument('--maps-only', action='store_true')
    p.add_argument('--scope', default='seed', choices=('seed', 'pooled'))
    p.add_argument('--copy-slide', action='store_true', help='copy the FC spatial variability figure into slides/')
    main(p.parse_args())
