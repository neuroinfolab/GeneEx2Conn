"""Ch4 H1 (§4c): is prediction error larger for connections that vary more between people? (CPU, ~1-2 min per tag)

Two views of the held-out edges (cache/edge_attrs_<TAG>.npz): `cortex` (cortex-cortex) and `full` (cortex, subcortex,
cerebellum). The S-A axis (FC G1) is always computed on cortex; subcortex / cerebellum are embedded on it
(edge_attributes.py), so the full view only adds edges. Per model (SMT, BLR,
decay; spin-null SMT and BLR), error = |y - (a + b pred)| after a 2-parameter linear recalibration on the test edges
(removes global scale, e.g. spatial-split over-dispersion; raw error kept in the tables). Variability = across-subject SD
of the individual connectomes (var_sd). Covariates: distance, interhemispheric, hierarchy (mean G1, |dG1|), strength
(|y|; SC adds the consensus fraction). Uncertainty: region bootstrap (resample test regions with replacement; an edge
counts c_i * c_j times), never edge-level resampling, because edges share endpoints.

  Tier 1  mean error by variability quintile, unadjusted, every model
  Tier 2  the same within terciles of distance, |dG1| and |y| (quintiles defined within each stratum)
  Tier 3  standardised coefficients of one joint regression (error ~ all covariates), 95% bootstrap CIs
  Tier 4  commonality analysis over groups {variability, distance, hierarchy, strength}: unique R2 per group, the
          variability-hierarchy shared part, and the rest of the shared R2; plus a variability-centred partition
          (variability alone, with each other group, with 3+ groups, without variability), also as % of total R2
  Null gain = |error| of the spin-null model - |error| of the true model (where real expression helps), by tier 1 and 3
  Where   network-pair mean error vs mean variability; regional mean error vs regional variability with a spin test
          (S456 cortical spins, 1,000); region centroids coloured by both

Outputs (V = cortex | full): figures/h1_unexplained/<V>/ch4_h1_main_<T>_<V>.png, ch4_h1_stats_<T>_<V>.png,
ch4_h1_where_<TAG>_<V>.png; tables/h1_bins_<TAG>_<V>.csv, h1_coefs_<TAG>_<V>.csv, h1_commonality_<TAG>_<V>.csv,
h1_where_<TAG>_<V>.csv.

  python notebooks/NI_talk/04_connection_embeddings/scripts/h1_variability.py [--targets FC SC] [--views cortex full] [--boot 500]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import paths  # noqa: E402
import runs  # noqa: E402

paths.enter_repo()
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from _shared.style import use_style  # noqa: E402
from data.data_load import load_coords  # noqa: E402

CH4 = paths.chapter_dir(4)
OUT = CH4 / 'figures' / 'h1_unexplained'
TAB = CH4 / 'tables'
MODELS = {'smt_true': ('SMT', '#B64342', '-'), 'blr_true': ('Bilinear', '#3775BA', '-'), 'decay': ('Distance decay', '#444444', '-'),
          'smt_null': ('SMT, spin null', '#B64342', ':'), 'blr_null': ('Bilinear, spin null', '#3775BA', ':')}
SPLIT_LABEL = {'r42f0': 'random split', 's42f3': 'spatial split'}
NET_ORDER = ['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'Default']
NQ, NS = 5, 3
VIEWS = ('cortex', 'full')
VIEW_LABEL = {'cortex': 'cortex-cortex edges', 'full': 'cortex + subcortex + cerebellum edges'}
VAR_CMAP = 'GnBu'  # population variability; shared with h1_smt_figures.py


def load(tag, view='cortex'):
    z = dict(np.load(CH4 / 'cache' / f'edge_attrs_{tag}.npz', allow_pickle=True))
    target = tag.split('_')[0]
    assert 'cortex_i' in z, f'run edge_attributes.py --tag {tag} --hierarchy-only (subcortex S-A embedding)'
    t = (z['split'] == 'test') & np.isfinite(z['g1_mean'])  # held-out edges
    if view == 'cortex':
        t &= z['cortex_i'] & z['cortex_j']
    A = {k: v[t] for k, v in z.items() if isinstance(v, np.ndarray) and v.shape[:1] == t.shape}
    y = A['y'].astype(np.float64)
    A['err'], A['err_raw'] = {}, {}
    for m in MODELS:
        p = A['pred_decay' if m == 'decay' else f'pred_{m}'].astype(np.float64)
        b, a0 = np.polyfit(p, y, 1)
        A['err'][m], A['err_raw'][m] = np.abs(y - (a0 + b * p)), np.abs(y - p)
    cov = {'variability': A['var_sd'], 'distance': A['distance'], 'interhemispheric': A['interhemispheric'].astype(float),
           'hierarchy mean': A['g1_mean'], 'hierarchy |Δ|': A['g1_diff'], 'strength |y|': np.abs(y)}
    if target == 'SC':
        cov['consensus'] = A['consensus']
    A['cov'] = {k: np.asarray(v, np.float64) for k, v in cov.items()}
    A['groups'] = {'variability': ['variability'], 'distance': ['distance', 'interhemispheric'],
                   'hierarchy': ['hierarchy mean', 'hierarchy |Δ|'], 'strength': ['strength |y|'] + (['consensus'] if target == 'SC' else [])}
    A['target'], A['tag'], A['view'] = target, tag, view
    return A


def boot_weights(pairs, n_boot, seed=0):
    """Region bootstrap: per replicate, an edge's weight = c_i * c_j (counts of its regions in the resample)."""
    regions = np.unique(pairs)
    pos = np.searchsorted(regions, pairs)
    rng = np.random.default_rng(seed)
    W = np.empty((n_boot, len(pairs)))
    for b in range(n_boot):
        c = np.bincount(rng.integers(0, len(regions), len(regions)), minlength=len(regions))
        W[b] = c[pos[:, 0]] * c[pos[:, 1]]
    return W


def wls(Xs, e, w):
    """Weighted least squares with intercept; returns coefficients (no intercept) and weighted R2."""
    X1 = np.column_stack([np.ones(len(e)), Xs])
    sw = np.sqrt(w)
    beta = np.linalg.lstsq(X1 * sw[:, None], e * sw, rcond=None)[0]
    r = e - X1 @ beta
    mu = np.sum(w * e) / np.sum(w)
    return beta[1:], 1 - np.sum(w * r ** 2) / np.sum(w * (e - mu) ** 2)


def standardise(A):
    names = list(A['cov'])
    Z = np.column_stack([(A['cov'][k] - A['cov'][k].mean()) / A['cov'][k].std() for k in names])
    return names, Z


def commonality(Z, names, groups, e, w):
    """Commonality coefficients C_T = sum_{S in T} (-1)^(|S|+|T|+1) R2(U minus S) over predictor groups."""
    G = list(groups)
    cols = {g: [names.index(c) for c in groups[g]] for g in G}
    r2 = {}
    for k in range(len(G) + 1):
        for S in itertools.combinations(G, k):
            keep = [c for g in G if g not in S for c in cols[g]]
            r2[frozenset(S)] = wls(Z[:, keep], e, w)[1] if keep else 0.0
    C = {}
    for k in range(1, len(G) + 1):
        for T in itertools.combinations(G, k):
            C[T] = sum((-1) ** (len(S) + len(T) + 1) * r2[frozenset(S)] for j in range(len(T) + 1) for S in itertools.combinations(T, j))
    full = r2[frozenset()]
    assert abs(sum(C.values()) - full) < 1e-8, 'commonality does not sum to R2'
    out = {f'unique {g}': C[(g,)] for g in G}
    out['shared variability-hierarchy'] = C[('variability', 'hierarchy')]
    out['other shared'] = full - sum(out.values())
    out['total R2'] = full
    # variability-centred partition (sums to total R2): variability alone, with each other group, with 3+ groups, none
    for g in G[1:]:
        out[f'variability & {g}'] = C[('variability', g)]
    out['variability & 3+ groups'] = sum(v for T, v in C.items() if 'variability' in T and len(T) >= 3)
    out['without variability'] = sum(v for T, v in C.items() if 'variability' not in T)
    out['variability total'] = sum(v for T, v in C.items() if 'variability' in T)  # = R2 of error ~ variability alone
    return out


def quantile_bins(v, n):
    return np.clip(np.searchsorted(np.quantile(v, np.linspace(0, 1, n + 1)[1:-1]), v, side='right'), 0, n - 1)


def wmean_bins(e, b, n, W):
    """Bin means of e under each bootstrap weight vector -> (point estimate, 2.5%, 97.5%) per bin."""
    pt = np.array([e[b == k].mean() for k in range(n)])
    bw = np.stack([[np.sum(w[b == k] * e[b == k]) / max(np.sum(w[b == k]), 1e-12) for k in range(n)] for w in W])
    return pt, np.percentile(bw, 2.5, 0), np.percentile(bw, 97.5, 0)


def analyse(A, n_boot):
    pairs = A['pairs']
    W = boot_weights(pairs, n_boot)
    w1 = np.ones(len(pairs))
    v = A['cov']['variability']
    names, Z = standardise(A)
    bins, coefs, comm = [], [], []
    qv = quantile_bins(v, NQ)
    outcomes = {**{m: A['err'][m] for m in MODELS},
                'gain_smt': A['err']['smt_null'] - A['err']['smt_true'], 'gain_blr': A['err']['blr_null'] - A['err']['blr_true']}
    for m, e in outcomes.items():
        pt, lo, hi = wmean_bins(e, qv, NQ, W)
        bins += [{'tag': A['tag'], 'outcome': m, 'stratum': 'all', 'level': 'all', 'q': k, 'v_mid': np.median(v[qv == k]),
                  'mean': pt[k], 'lo': lo[k], 'hi': hi[k], 'n': int((qv == k).sum())} for k in range(NQ)]
    for m in ('smt_true', 'blr_true', 'decay'):  # tier 2: matched within strata
        e = A['err'][m]
        for sname, s in (('distance', A['cov']['distance']), ('hierarchy |Δ|', A['cov']['hierarchy |Δ|']), ('strength |y|', A['cov']['strength |y|'])):
            sb = quantile_bins(s, NS)
            for lev in range(NS):
                msk = sb == lev
                q = quantile_bins(v[msk], NQ)
                pt, lo, hi = wmean_bins(e[msk], q, NQ, W[:, msk])
                bins += [{'tag': A['tag'], 'outcome': m, 'stratum': sname, 'level': ['low', 'mid', 'high'][lev], 'q': k,
                          'v_mid': np.median(v[msk][q == k]), 'mean': pt[k], 'lo': lo[k], 'hi': hi[k], 'n': int((q == k).sum())} for k in range(NQ)]
    for m, e in outcomes.items():  # tier 3 and 4
        es = (e - e.mean()) / e.std()
        b0, r2 = wls(Z, es, w1)
        bb = np.stack([wls(Z, es, w)[0] for w in W])
        coefs += [{'tag': A['tag'], 'outcome': m, 'predictor': k, 'beta': b0[i], 'lo': np.percentile(bb[:, i], 2.5),
                   'hi': np.percentile(bb[:, i], 97.5), 'p_boot': 2 * min((bb[:, i] <= 0).mean(), (bb[:, i] >= 0).mean()),
                   'r2': r2, 'n_edges': len(e), 'n_regions': len(np.unique(pairs))} for i, k in enumerate(names)]
        if m in ('smt_true', 'blr_true', 'decay', 'gain_smt'):
            c0 = commonality(Z, names, A['groups'], es, w1)
            cb = pd.DataFrame([commonality(Z, names, A['groups'], es, w) for w in W[:min(n_boot, 200)]])
            pb = 100 * cb.div(cb['total R2'], axis=0)  # % of total R2, per replicate
            comm += [{'tag': A['tag'], 'outcome': m, 'component': k, 'r2': val, 'lo': np.percentile(cb[k], 2.5),
                      'hi': np.percentile(cb[k], 97.5), 'pct': 100 * val / c0['total R2'], 'pct_lo': np.percentile(pb[k], 2.5),
                      'pct_hi': np.percentile(pb[k], 97.5)} for k, val in c0.items()]
    return pd.DataFrame(bins), pd.DataFrame(coefs), pd.DataFrame(comm)


def spins(n=1000):
    df = pd.read_csv(paths.REPO_ROOT / 'data' / 'enigma' / '10000_null_spins.csv', nrows=n, usecols=['cortical_spins'])
    return np.array([json.loads(s) for s in df['cortical_spins']])


def where(A, true_idx, spin_idx):
    """Regional mean error (SMT) and variability over each test region's held-out edges; spin test on cortex."""
    p, e, v = A['pairs'], A['err']['smt_true'], A['cov']['variability']
    n = max(int(true_idx.max()) + 1, 456)
    E, V, N = np.zeros(n), np.zeros(n), np.zeros(n)
    for col in (0, 1):
        ti = true_idx[p[:, col]]
        np.add.at(E, ti, e); np.add.at(V, ti, v); np.add.at(N, ti, 1)
    with np.errstate(invalid='ignore'):
        E, V = E / N, V / N
    E[N == 0], V[N == 0] = np.nan, np.nan
    ok = np.isfinite(E[:400]) & np.isfinite(V[:400])
    rho = spearmanr(E[:400][ok], V[:400][ok])[0]
    null = []
    for s in spin_idx:
        Es = E[:400][s]
        m = np.isfinite(Es) & np.isfinite(V[:400])
        null.append(spearmanr(Es[m], V[:400][m])[0] if m.sum() > 10 else np.nan)
    null = np.array(null)
    p_spin = (1 + np.sum(np.abs(null) >= abs(rho))) / (1 + np.isfinite(null).sum())
    return E, V, rho, p_spin


def netpair(A, nets_i, nets_j, x):
    M = np.full((len(NET_ORDER), len(NET_ORDER)), np.nan)
    for a, na in enumerate(NET_ORDER):
        for b, nb in enumerate(NET_ORDER):
            m = ((nets_i == na) & (nets_j == nb)) | ((nets_i == nb) & (nets_j == na))
            if m.sum() >= 10:
                M[a, b] = x[m].mean()
    return M


def fig_main(target, R, view):
    cols = ['Tier 1: all edges', 'Tier 2: within distance', 'Tier 2: within |ΔG1|', 'Tier 2: within strength', 'Null gain']
    fig, axes = plt.subplots(len(R), 5, figsize=(31, 7 * len(R)), constrained_layout=True, squeeze=False)
    for r, (split, (A, B, _, _)) in enumerate(R.items()):
        ax = axes[r]
        for m, (lab, c, ls) in MODELS.items():
            s = B[(B.outcome == m) & (B.stratum == 'all')]
            ax[0].plot(s.q + 1, s['mean'], ls, color=c, lw=3, marker='o', ms=7, label=lab)
            ax[0].fill_between(s.q + 1, s.lo, s.hi, color=c, alpha=0.12)
        for k, strat in enumerate(['distance', 'hierarchy |Δ|', 'strength |y|']):
            for m in ('smt_true', 'blr_true', 'decay'):
                lab, c, _ = MODELS[m]
                for lev, alpha in zip(['low', 'mid', 'high'], [0.35, 0.65, 1.0]):
                    s = B[(B.outcome == m) & (B.stratum == strat) & (B.level == lev)]
                    ax[k + 1].plot(s.q + 1, s['mean'], '-', color=c, alpha=alpha, lw=2.5, marker='o', ms=5)
        for m, c in (('gain_smt', '#B64342'), ('gain_blr', '#3775BA')):
            s = B[(B.outcome == m) & (B.stratum == 'all')]
            ax[4].plot(s.q + 1, s['mean'], '-o', color=c, lw=3, ms=7, label=MODELS[m.replace('gain', '') .strip('_') + '_true'][0])
            ax[4].fill_between(s.q + 1, s.lo, s.hi, color=c, alpha=0.12)
        ax[4].axhline(0, color='k', lw=1, alpha=0.5)
        for k, a in enumerate(ax):
            a.set_xticks(range(1, NQ + 1), ['low', '', '', '', 'high'])
            a.set_xlabel('Population variability (quintile)')
            a.set_title(f'{cols[k]}\n{SPLIT_LABEL[split]}', fontsize=17)
        ax[0].set_ylabel(f'|error| (recalibrated, {target})')
        ax[4].set_ylabel('|error| null − |error| true')
    axes[0, 0].legend(fontsize=12, loc='upper left')
    from matplotlib.lines import Line2D
    proxy = [Line2D([], [], color=MODELS[m][1], lw=3, label=MODELS[m][0]) for m in ('smt_true', 'blr_true', 'decay')]
    proxy += [Line2D([], [], color='k', alpha=al, lw=3, label=f'{lev} stratum') for lev, al in (('low', 0.35), ('mid', 0.65), ('high', 1.0))]
    axes[0, 1].legend(handles=proxy, fontsize=11, loc='upper left')
    axes[0, 4].legend(fontsize=12)
    fig.suptitle(f'{target}: is prediction error larger for connections that vary more between people? (held-out {VIEW_LABEL[view]}; 95% region-bootstrap CIs)', fontsize=21)
    return fig


def fig_stats(target, R, view):
    fig, axes = plt.subplots(len(R), 2, figsize=(22, 7 * len(R)), constrained_layout=True, squeeze=False)
    comp_order = ['unique variability', 'unique distance', 'unique hierarchy', 'unique strength', 'shared variability-hierarchy', 'other shared']
    for r, (split, (A, _, C, K)) in enumerate(R.items()):
        ax = axes[r, 0]
        preds = list(dict.fromkeys(C.predictor))
        for k, (m, off) in enumerate((('smt_true', -0.25), ('blr_true', -0.08), ('decay', 0.08), ('gain_smt', 0.25))):
            s = C[C.outcome == m].set_index('predictor').loc[preds]
            lab, c = (MODELS[m][0], MODELS[m][1]) if m in MODELS else ('SMT null gain', '#E0A030')
            y = np.arange(len(preds)) + off
            ax.errorbar(s.beta, y, xerr=[s.beta - s.lo, s.hi - s.beta], fmt='o', color=c, ms=8, lw=2.5, capsize=3, label=f'{lab} (R² {s.r2.iloc[0]:.2f})')
        ax.axvline(0, color='k', lw=1)
        ax.set_yticks(range(len(preds)), preds)
        ax.invert_yaxis()
        ax.set_xlabel('Standardised coefficient (error SD per predictor SD)')
        ax.set_title(f'Tier 3: joint regression, {SPLIT_LABEL[split]} ({C.n_edges.iloc[0]} edges, {C.n_regions.iloc[0]} regions)', fontsize=17)
        ax.legend(fontsize=12, loc='lower right')
        ax = axes[r, 1]
        for k, (m, off) in enumerate((('smt_true', -0.27), ('blr_true', -0.09), ('decay', 0.09), ('gain_smt', 0.27))):
            s = K[K.outcome == m].set_index('component').loc[comp_order]
            lab, c = (MODELS[m][0], MODELS[m][1]) if m in MODELS else ('SMT null gain', '#E0A030')
            x = np.arange(len(comp_order)) + off
            ax.bar(x, s.r2, width=0.17, color=c, label=f'{lab} (total R² {K[(K.outcome == m) & (K.component == "total R2")].r2.iloc[0]:.3f})')
            ax.errorbar(x, s.r2, yerr=[s.r2 - s.lo, s.hi - s.r2], fmt='none', color='k', lw=1.2, capsize=2)
        ax.set_xticks(range(len(comp_order)), [c.replace(' ', '\n', 1) for c in comp_order], fontsize=13)
        ax.axhline(0, color='k', lw=1)
        ax.set_ylabel('R² of |error|')
        ax.set_title(f'Tier 4: commonality (unique vs shared), {SPLIT_LABEL[split]}', fontsize=17)
        ax.legend(fontsize=12)
    fig.suptitle(f'{target}: variability net of distance, hierarchy and strength ({VIEW_LABEL[view]}; 95% region-bootstrap CIs)', fontsize=21)
    return fig


def fig_where(target, split, A, E, V, rho, p_spin, coords):
    fig, axes = plt.subplots(1, 5, figsize=(36, 7.2), constrained_layout=True)
    Me = netpair(A, A['net_i'], A['net_j'], A['err']['smt_true'])
    Mv = netpair(A, A['net_i'], A['net_j'], A['cov']['variability'])
    for ax, M, title, cmap in ((axes[0], Me, 'SMT |error|', 'Reds'), (axes[1], Mv, 'Population variability', VAR_CMAP)):
        im = ax.imshow(M, cmap=cmap)
        for a in range(len(NET_ORDER)):
            for b in range(len(NET_ORDER)):
                if np.isfinite(M[a, b]):
                    ax.text(b, a, f'{M[a, b]:.3f}', ha='center', va='center', fontsize=10)
        ax.set_xticks(range(len(NET_ORDER)), NET_ORDER, rotation=45, ha='right', fontsize=13)
        ax.set_yticks(range(len(NET_ORDER)), NET_ORDER, fontsize=13)
        ax.set_title(f'{title} by network pair', fontsize=16)
        fig.colorbar(im, ax=ax, shrink=0.7)
    ok = np.isfinite(Me) & np.isfinite(Mv)
    axes[0].set_xlabel(f'ρ(network-pair error, variability) = {spearmanr(Me[ok], Mv[ok])[0]:.2f}', fontsize=14)
    ax = axes[2]
    m = np.isfinite(E[:400]) & np.isfinite(V[:400])
    ax.scatter(V[:400][m], E[:400][m], s=40, color='#B64342', alpha=0.7)
    ax.set_xlabel('Regional mean variability (held-out edges)')
    ax.set_ylabel('Regional mean SMT |error|')
    ax.set_title(f'Regions: ρ = {rho:.2f}, p_spin = {p_spin:.3f} (1,000 spins)', fontsize=16)
    for ax, val, title, cmap in ((axes[3], E, 'SMT |error|', 'Reds'), (axes[4], V, 'variability', VAR_CMAP)):
        mm = np.isfinite(val[:len(coords)])
        ax.scatter(coords[~mm, 0], coords[~mm, 1], s=12, color='#DDDDDD')
        sc = ax.scatter(coords[mm, 0], coords[mm, 1], c=val[:len(coords)][mm], cmap=cmap, s=55, edgecolor='k', lw=0.3)
        ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(f'Held-out regions (axial): {title}', fontsize=16)
        fig.colorbar(sc, ax=ax, shrink=0.7)
    fig.suptitle(f'{target}, {SPLIT_LABEL[split]}, {VIEW_LABEL[A["view"]]}: where are the errors?', fontsize=21)
    return fig


def main(a):
    use_style('slides')
    for v in VIEWS:
        (OUT / v).mkdir(parents=True, exist_ok=True)
    spin_idx = spins()
    coords = load_coords(parcellation='S456', omit_subcortical=False, hemisphere='both')
    for target in a.targets:
        for view in a.views:
            R = {}
            for split in runs.SPLITS:
                tag = runs.tag(target, split)
                if not (CH4 / 'cache' / f'edge_attrs_{tag}.npz').exists():
                    print(f'{tag}: no attributes yet; skipping')
                    continue
                A = load(tag, view)
                B, C, K = analyse(A, a.boot)
                true_idx = np.load(CH4 / 'cache' / 'edges' / f'{tag}.npz', allow_pickle=True)['region_true_idx']
                E, V, rho, p_spin = where(A, true_idx, spin_idx)
                vt = f'{tag}_{view}'
                B.to_csv(TAB / f'h1_bins_{vt}.csv', index=False); C.to_csv(TAB / f'h1_coefs_{vt}.csv', index=False)
                K.to_csv(TAB / f'h1_commonality_{vt}.csv', index=False)
                pd.DataFrame([{'tag': tag, 'view': view, 'rho_region': rho, 'p_spin': p_spin}]).to_csv(TAB / f'h1_where_{vt}.csv', index=False)
                f = fig_where(target, split, A, E, V, rho, p_spin, coords)
                f.savefig(OUT / view / f'ch4_h1_where_{vt}.png', dpi=200); plt.close(f)
                print(f"{vt}: {len(A['y'])} edges; SMT variability beta {C[(C.outcome == 'smt_true') & (C.predictor == 'variability')].beta.iloc[0]:.3f}; "
                      f'region rho {rho:.2f} (p_spin {p_spin:.3f})', flush=True)
                R[split] = (A, B, C, K)
            if R:
                for name, fig in ((f'ch4_h1_main_{target}_{view}', fig_main(target, R, view)),
                                  (f'ch4_h1_stats_{target}_{view}', fig_stats(target, R, view))):
                    fig.savefig(OUT / view / f'{name}.png', dpi=200); plt.close(fig)
    print(f'wrote {OUT}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--targets', nargs='+', default=list(runs.TARGETS))
    p.add_argument('--views', nargs='+', default=list(VIEWS), choices=VIEWS)
    p.add_argument('--boot', type=int, default=500)
    main(p.parse_args())
