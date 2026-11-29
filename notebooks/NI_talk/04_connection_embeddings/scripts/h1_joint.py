"""Ch4 H1 joint figure (two columns, slide-ready; house style of Ch1 / Ch9): where the SMT errs, and why.

A  SMT error beyond strength (regional map) <-> population variability beyond strength (spin test); edge-level SMT error
   vs variability, both beyond strength (added-variable fit, decile means).
B  S-A axis <-> heritability (twin A; spin test), with open space between them for the slide's explanations (measurement
   noise, experience, development); S-A x S-A grids beyond strength: variability, SMT error on the true brain (A-A box,
   tested against the spin null) and on the spin-null brain (shared error scale).

Draws from the pooled bundles (h1_story_stats.py, heritability_stats.py; HCP FC, random split, all cached seeds); --prep
also caches the per-edge added-variable points (cache/h1/<bundle>/av_points.npz; light) and writes the two new brain maps.
  python .../h1_joint.py --prep && bash .../render_brain.sh --maps <printed names> && python .../h1_joint.py
-> figures/h1_unexplained/smt/pooled/4_error_joint_analysis/ch4_h1_joint_<T>_<kind>_pooled.png (+ _caption.txt)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h1_story as hs  # noqa: E402  (enters the repo root; panels, bundles, brain renders)
import h1_heritability as hh  # noqa: E402

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

from _shared.style import use_style  # noqa: E402

hs.SCOPE = 'pooled'
FIGSIZE = (22, 13.5)
ERR_LAB = 'SMT edge error'
NOTE = 'SMT edge error and variability are controlled for connection strength throughout.'
AA = (7, 9)  # A-A tercile on the decile grid (top three deciles of both endpoints)


def maps(target, kind):
    """Regional maps beyond strength: name -> (values, cmap, vmin, vmax, colourbar label)."""
    R = hs.bundle(target, kind, 'cortex')['regional']
    e, v = R.err_smt_true_res_strength.values, R.variability_res_strength.values
    return {f'h1_errres_{target}_{kind}_pooled_cortex': (e, hs.sf.ERR_CMAP, *hs.lims(e), '|error|'),
            f'h1_varres_{target}_{kind}_pooled_cortex': (v, hs.sf.VAR_CMAP, *hs.lims(v), 'SD')}


def prep_points(target, kind):
    """Per-edge SMT |error| and variability, both linearly residualised on z-scored edge strength (means added back), as
    in h1_story_stats.adjusted (pooled: one error per edge, no fold term) -> av_points.npz in the bundle."""
    import h1_story_stats as hss
    D, _, missing = hss.load_bundle_edges(target, kind, 'pooled', 'cortex')
    if D is None:
        raise SystemExit(f'missing edge caches: {missing}')
    C = hss.zcols(D, ['strength'])
    C = C - C.mean(0)
    out = {}
    for k, col in (('x', 'variability'), ('y', 'smt_true')):
        v = D[col] - D[col].mean()
        out[k] = (v - C @ np.linalg.lstsq(C, v, rcond=None)[0] + D[col].mean()).astype(np.float32)
    f = hs.CACHE / f'{target}_{kind}_pooled_cortex' / 'av_points.npz'
    np.savez(f, **out)
    print(f'wrote {f.relative_to(hs.CH4)} ({len(out["x"]):,} edges)')


def brain(ax, name, spec, title, ticklabels=None, cbar=(0.25, -0.1, 0.5, 0.05)):
    """House cortex render with a colourbar underneath (position in axes fraction); ticklabels replace the end values."""
    vals, cmap, vmin, vmax, lab = spec
    f = hs.sf.BRAIN / f'{name}__{hs.CORTEX_VIEW}.png'
    hs.stitch(ax, [hs.sf._crop(plt.imread(f), pad=8)])
    ax.set_title(title, pad=8)
    cb = ax.figure.colorbar(mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin, vmax), cmap=cmap), cax=ax.inset_axes(cbar),
                            orientation='horizontal')
    cb.set_ticks([vmin, vmax])
    cb.ax.set_xticklabels(ticklabels or [f'{vmin:.2g}', f'{vmax:.2g}'])
    cb.ax.tick_params(labelsize='x-small', length=3, pad=4)
    if ticklabels:
        cb.ax.get_xticklabels()[0].set_ha('left'); cb.ax.get_xticklabels()[-1].set_ha('right')
    cb.set_label(lab, fontsize='x-small', labelpad=4)


def spin(B, a, b):
    s = B['spin'].set_index(['a', 'b']).loc[(a, b)]
    return f'ρ = {s.rho:.2f}\np$_{{spin}}$ {hs.fmt_p(s.p_spin, eq=True)}'


def arrow(fig, p0, p1, rad, text, tx, ty, ha='left'):
    fig.patches.append(FancyArrowPatch(p0, p1, transform=fig.transFigure, arrowstyle='<|-|>', mutation_scale=22,
                                       connectionstyle=f'arc3,rad={rad}', lw=2, color='0.15'))
    fig.text(tx, ty, text, ha=ha, va='center', fontsize='small', linespacing=1.6)


def grid(ax, G, col, title, cmap, vlim, cbar_label, box=None):
    """S-A x S-A decile grid (cell means), S / A poles marked by the S-A colour strips."""
    M = hs.grid_matrix(G, col)
    n = len(M)
    im = ax.imshow(M, origin='lower', cmap=cmap, vmin=vlim[0], vmax=vlim[1], interpolation='nearest')
    ax.set_xticks([0, n - 1], ['S', 'A']); ax.set_yticks([0, n - 1], ['S', 'A'])
    ax.tick_params(length=0, pad=16)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight('bold')
    for sp in ax.spines.values():
        sp.set_linewidth(2)
    g = np.linspace(0, 1, 256)[None]
    for pos, gg in (([0, -0.07, 1, 0.045], g), ([-0.07, 0, 0.045, 1], g.T)):
        c = ax.inset_axes(pos); c.imshow(gg, aspect='auto', cmap=hs.sf.SA_CMAP, origin='lower'); c.axis('off')
    if box:
        lo, hi = box
        ax.add_patch(Rectangle((lo - 0.5, lo - 0.5), hi - lo + 1, hi - lo + 1, fill=False, lw=3.5, color='k', zorder=5))
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.05)
    cb.ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
    cb.ax.tick_params(labelsize='x-small', length=3)
    cb.set_label(cbar_label, fontsize='x-small', labelpad=8)
    ax.set_title(title, fontsize='medium', pad=14)


def edges(ax, B):
    """SMT edge error vs edge variability, both controlled for strength: every edge (grey), the least-squares fit through
    them (region-bootstrap band) and decile means."""
    P = np.load(hs.CACHE / f'{B["meta"]["target"]}_{B["meta"]["kind"]}_pooled_cortex' / 'av_points.npz')
    ax.scatter(P['x'], P['y'], s=3, color='0.55', alpha=0.12, lw=0, rasterized=True, zorder=1)
    f = hs.fit_line(ax, B, 'edge', 'variability', 'err', 'smt_true', 'strength', color=hs.SMT, ls='-')
    A = B['adjusted']
    s = A[(A.adjust == 'strength') & (A.outcome == 'smt_true') & (A.nbins == hs.NB)].sort_values('q')
    hs.bin_points(ax, s.x_mid.values, s['mean'].values, s.lo.values, s.hi.values, hs.SMT, ms=10)
    ax.set_xlim(*np.nanquantile(P['x'], [0.005, 0.995])); ax.set_ylim(*np.nanquantile(P['y'], [0.02, 0.97]))  # axes span the bulk of the edges
    p = f'< {2 / B["meta"]["n_boot"]:.3f}' if f.p_boot == 0 else f'= {f.p_boot:.3f}'
    ax.text(0.04, 0.97, f'β = {f.slope:.2f} [{f.lo:.2f}, {f.hi:.2f}]\npartial r = {f.r:.2f}, p$_{{boot}}$ {p}',
            transform=ax.transAxes, va='top', fontsize='small', linespacing=1.6)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.25 * (hi - lo))
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3)); ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax.set_xlabel('Edge variability (SD)', labelpad=8); ax.set_ylabel(ERR_LAB, labelpad=8)
    return f


def fig_joint(target, kind):
    B = hs.bundle(target, kind, 'cortex')
    Bh = hh.hbundle(kind)
    G = B['sa_grid']
    T = B['sa_edge_types_tests'].set_index(['bands', 'contrast', 'model', 'outcome'])
    aa = T.loc[(3, 'A-A - S-S', 'smt_true - smt_null', 'after_strength')]  # caption only
    fig = plt.figure(figsize=FIGSIZE)
    fig.text(0.005, 0.99, 'A', fontweight='bold', fontsize='xx-large', va='top')
    fig.text(0.345, 0.99, 'B', fontweight='bold', fontsize='xx-large', va='top')

    # A: error <-> variability (regions), then every edge
    (ne, se), (nv, sv) = maps(target, kind).items()
    brain(fig.add_axes([0.005, 0.715, 0.27, 0.235]), ne, se, ERR_LAB)
    brain(fig.add_axes([0.005, 0.415, 0.27, 0.235]), nv, sv, 'Variability')
    arrow(fig, (0.275, 0.84), (0.275, 0.53), -0.45, spin(B, 'err_smt_true_res_strength', 'variability_res_strength'), 0.322, 0.685)
    f = edges(fig.add_axes([0.075, 0.115, 0.215, 0.225]), B)

    # B: S-A axis, (open space for the slide's explanations), heritability
    ns = f'h1_sa_{target}_cortex'
    brain(fig.add_axes([0.37, 0.715, 0.28, 0.235]), ns, hs.brain_specs(target, kind, 'cortex')[ns], 'Sensorimotor–association axis',
          ticklabels=['Sensorimotor', 'Association'], cbar=(0.1, -0.13, 0.8, 0.08))
    brain(fig.add_axes([0.705, 0.455, 0.28, 0.235]), hh.H2_MAP, hh.h2_spec(), 'Heritability (twin A)')
    arrow(fig, (0.52, 0.625), (0.705, 0.56), 0.25, spin(Bh, 'h2', 'sa'), 0.6, 0.525, ha='right')

    # B: S-A x S-A grids (both error grids on one scale; box = A-A tercile)
    both = np.r_[hs.grid_matrix(G, 'err_after_strength').ravel(), hs.grid_matrix(G, 'err_null_after_strength').ravel()]
    shared = (float(np.nanmin(both)), float(np.nanmax(both)))
    vv = hs.grid_matrix(G, 'variability_after_strength')
    grid(fig.add_axes([0.385, 0.095, 0.15, 0.24]), G, 'variability_after_strength', 'Population\nvariability', hs.sf.VAR_CMAP,
         tuple(np.nanquantile(vv, [0.02, 0.98])), 'SD')
    grid(fig.add_axes([0.605, 0.095, 0.15, 0.24]), G, 'err_after_strength', f'{ERR_LAB}\ntrue brain', hs.sf.ERR_CMAP, shared,
         '|error|', box=AA)
    grid(fig.add_axes([0.825, 0.095, 0.15, 0.24]), G, 'err_null_after_strength', f'{ERR_LAB}\nspin-null brain', hs.sf.ERR_CMAP,
         shared, '|error|')
    fig.text(0.005, 0.0, NOTE, ha='left', va='bottom', fontsize='x-small', color='0.3')

    n_seeds = len({t.split('_')[1].split('f')[0] for t in B['meta']['tags']})
    caption = (f'{hs.runs.measure(target)} (HCP), {hs.KIND_LABEL[kind].lower()}, held-out cortex-cortex edges; {n_seeds} seeds x 4 '
               f'folds, one error per edge (n = {int(f.n):,} edges, 400 regions). Beyond strength = linearly residualised on '
               f'edge (or regional) strength, means added back; grids: minus the mean of edges of similar strength. '
               f'A: maps are regional means; ρ = Spearman, p_spin from 1,000 spins. Edges: least-squares slope (β, |error| '
               f'per SD) with a 95% CI and p from {B["meta"]["n_boot"]} region-bootstrap resamples; partial r = correlation '
               f'of the residuals; points: decile means, 95% CIs. B: S-A axis (Sydnor 2021); heritability = twin A '
               f'(Raghav et al. 2026 ACEE / ADEE; HCP twins, 136 MZ / 75 DZ pairs), regional mean over edges. Grids: edges '
               f'placed by the S-A deciles of their endpoints (cell means); both error grids share one scale; box = A–A '
               f'tercile; A–A − S–S, SMT minus spin-null SMT: +{aa.value:.3f} [{aa.lo:.3f}, {aa.hi:.3f}], p_spin '
               f'{hs.fmt_p(aa.p_spin, eq=True)} (S-A ranks rotated). Grey points: every edge. '
               f'UKBB replication (same splits, 10 seeds): β = 0.51 [0.43, 0.60]; A–A − S–S, true − null +0.034, '
               f'p_spin 0.001; heritability β 0.065 [0.050, 0.083].')
    return fig, caption


def main(a):
    use_style('slides')
    if a.prep:
        prep_points(a.target, a.kind)
        for name, (v, cmap, lo, hi, _) in maps(a.target, a.kind).items():
            hs.write_map(name, v, cmap, lo, hi, [hs.CORTEX_VIEW])
        print('maps written; now: bash notebooks/NI_talk/04_connection_embeddings/scripts/render_brain.sh --maps '
              + ' '.join(maps(a.target, a.kind)))
        return
    fig, caption = fig_joint(a.target, a.kind)
    out = hs.scope_out() / '4_error_joint_analysis' / f'ch4_h1_joint_{a.target}_{a.kind}_pooled.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.1)
    out.with_name(out.stem + '_caption.txt').write_text(caption + '\n')
    print(f'wrote {out.relative_to(hs.CH4)}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--target', default='FC')
    p.add_argument('--kind', default='random', choices=('random', 'spatial'))
    p.add_argument('--prep', action='store_true', help='cache the edge points and write the brain maps (then render_brain.sh)')
    main(p.parse_args())
