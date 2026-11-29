"""Ch4 H1, analysis 3 (CPU; sbatch STEP=herit, ~5 min): is SMT error larger for more or less heritable FC edges?

Edge heritability after Raghav et al. 2026 (arXiv 2604.24614; extended twin model ACEE / ADEE), FC only, Schaefer-400
cortex (first 400 S456 parcels), all at the session (day) level:
  FC per day      Conn2Conn_data/fc/parc-4S456Parcels_hemi-both_session{1,2}: (LR + RL) / 2 of one day, the Conn2Conn
                  test-retest oracle (TestRetestPrecomputed). Subjects with both days only.
  twins           HCP1200_RESTRICTED.csv: ZygosityGT, else ZygositySR (NotMZ -> DZ); a pair = exactly two twins of the
                  same zygosity in a Family_ID (families with one or 3+ such twins are dropped).
  r_TR            per edge, corr across subjects of day 1 vs day 2 (all subjects with both days).
  r_MZ, r_DZ      per edge and day, cross-twin Pearson r: mean over 500 draws of 80% of the pairs with twin 1 / twin 2
                  labels randomly assigned (Raghav); then averaged over the two days.
  model           not applicable unless r_MZ > r_DZ > 0; ACEE if r_MZ <= 2 r_DZ (A = 2(r_MZ - r_DZ), C = 2 r_DZ - r_MZ);
                  ADEE if 2 r_DZ < r_MZ < 4 r_DZ (A = 4 r_DZ - r_MZ, D = 2 r_MZ - 4 r_DZ); epistatic if r_MZ >= 4 r_DZ
                  (no decomposition). E = r_TR - r_MZ, measurement error = 1 - r_TR. Also A / r_TR (reliability-scaled)
                  and Raghav's stricter per-day classification (same model on both days) as a flag.
  Main analyses use edges with A defined (ACEE or ADEE on the day-averaged correlations).

Outputs (cache/heritability/):
  edges_FC_S400.npz   per cortical edge (np.triu_indices(400, 1)): r_TR, r_MZ, r_DZ (+ per day), model, A, C, D, E,
                      err (measurement), A_rel, A_falconer = 2(r_MZ - r_DZ), mean FC, variability (SD), variability beyond
                      strength; meta (subjects, pairs)
  features.csv        split-free: Spearman among A / variability / beyond strength / r_TR / strength; A per decile of each
  FC_<kind>/          per split (pooled 4 folds of seed 42, held-out cortex edges with A defined): regional.csv (h2 per
                      parcel = mean A over its edges, + the h1 regional error / strength / variability / S-A), spin.csv,
                      regional_curves.csv, adjusted.csv (error vs A: raw / beyond strength / beyond strength + variability,
                      added-variable, decile means, region-bootstrap CIs), slopes.csv (standardised), fits.csv,
                      fit_bands.csv, error_matrix.npy (400 x 400 pooled held-out |error|), meta.json

  sa_h2_grid.csv / sa_h2_types.csv / sa_h2_tests.csv   split-free: A on the S-A x S-A decile grid, per tercile edge type
                      (S-S / S-A / A-A), A-A - S-S and ends - cross with region-bootstrap CIs and spin tests (--stage sa)

  python notebooks/NI_talk/04_connection_embeddings/scripts/heritability_stats.py [--stage edges bundles sa] [--force]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h1_story_stats as hs  # noqa: E402  (enters the repo root; bootstrap / residualisation / fit helpers)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

CACHE = hs.CH4 / 'cache' / 'heritability'
EDGES = CACHE / 'edges_FC_S400.npz'
FC_DIR = Path('/scratch/asr655/neuroinformatics/Conn2Conn_data/fc')
RESTRICTED = Path('/scratch/asr655/neuroinformatics/GeneEx2Conn_data/HCP1200/HCP1200_RESTRICTED.csv')
N = 400
N_ITER, FRAC = 500, 0.8
MODELS = {0: 'not applicable', 1: 'ACEE', 2: 'ADEE', 3: 'epistatic'}
ADJ_H2 = {'raw': [], 'strength': ['strength'], 'strength_variability': ['strength', 'variability']}
OUTCOMES = hs.OUTCOMES
IU = np.triu_indices(N, 1)


# --------------------------------------------------------------------------------------------- twins / FC
def twin_pairs(subjects):
    R = pd.read_csv(RESTRICTED, usecols=['Subject', 'ZygosityGT', 'ZygositySR', 'Family_ID'])
    gt = R.ZygosityGT.fillna('').str.strip()
    R['zyg'] = np.where(gt != '', gt, R.ZygositySR.fillna('').str.strip().replace({'NotMZ': 'DZ', 'NotTwin': ''}))
    R = R[R.Subject.isin(subjects) & R.zyg.isin(['MZ', 'DZ'])]
    g = R.groupby(['Family_ID', 'zyg']).Subject.apply(sorted)
    g = g[g.apply(len) == 2].reset_index()
    return {z: np.array(g[g.zyg == z].Subject.tolist()) for z in ('MZ', 'DZ')}


def cortex_cols():
    """Columns of the 456-node upper triangle (np.triu_indices(456, 1)) that are cortex-cortex, in triu(400) order."""
    i, j = np.triu_indices(456, 1)
    return np.flatnonzero((i < N) & (j < N))


def load_days():
    cols = cortex_cols()
    ids = [np.load(FC_DIR / f'parc-4S456Parcels_hemi-both_session{d}' / 'subject_ids.npy') for d in (1, 2)]
    both = np.intersect1d(*ids)
    X = []
    for d, s in zip((1, 2), ids):
        U = np.load(FC_DIR / f'parc-4S456Parcels_hemi-both_session{d}' / 'upper_triangles.npy', mmap_mode='r')
        X.append(np.asarray(U[np.searchsorted(s, both)][:, cols], np.float32))
    return both, X


def colcorr(a, b):
    """Per-column Pearson r between two (n, E) arrays."""
    a = a - a.mean(0); b = b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))


def cross_twin_r(X, pos, rng):
    """Raghav: mean over N_ITER draws of 80% of the pairs, twin labels randomly assigned, of the cross-twin r per edge."""
    T1, T2 = X[pos[:, 0]], X[pos[:, 1]]
    k = int(round(FRAC * len(pos)))
    acc = np.zeros(X.shape[1], np.float64)
    for _ in range(N_ITER):
        sel = rng.choice(len(pos), k, replace=False)
        sw = rng.random(k) < 0.5
        a = np.where(sw[:, None], T2[sel], T1[sel])
        b = np.where(sw[:, None], T1[sel], T2[sel])
        acc += colcorr(a, b)
    return acc / N_ITER


def decompose(rmz, rdz, rtr):
    model = np.zeros(len(rmz), np.int8)
    ok = (rmz > rdz) & (rdz > 0)
    model[ok & (rmz <= 2 * rdz)] = 1
    model[ok & (rmz > 2 * rdz) & (rmz < 4 * rdz)] = 2
    model[ok & (rmz >= 4 * rdz)] = 3
    nan = np.full(len(rmz), np.nan)
    A, C, D = nan.copy(), nan.copy(), nan.copy()
    a, d = model == 1, model == 2
    A[a], C[a] = 2 * (rmz[a] - rdz[a]), 2 * rdz[a] - rmz[a]
    A[d], D[d] = 4 * rdz[d] - rmz[d], 2 * rmz[d] - 4 * rdz[d]
    C[d], D[a] = 0.0, 0.0
    return dict(model=model, A=A, C=C, D=D, E=rtr - rmz, err=1 - rtr)


def strength_resid(v, s, n=20):
    q = hs.qbins(s, n)
    m = np.bincount(q, weights=v, minlength=n) / np.maximum(np.bincount(q, minlength=n), 1)
    return v - m[q] + v.mean()


def build_edges(force):
    if EDGES.exists() and not force:
        print(f'{EDGES.name}: exists', flush=True)
        return
    t = time.perf_counter()
    subj, X = load_days()
    pairs = twin_pairs(subj)
    print(f'loaded {len(subj)} subjects with both days, {len(pairs["MZ"])} MZ / {len(pairs["DZ"])} DZ pairs '
          f'({time.perf_counter() - t:.1f} s)', flush=True)
    rtr = colcorr(X[0], X[1])
    rng = np.random.default_rng(0)
    r = {}
    for z, P in pairs.items():
        pos = np.searchsorted(subj, P)
        for d in (0, 1):
            r[z, d] = cross_twin_r(X[d], pos, rng)
        print(f'  r_{z} done ({time.perf_counter() - t:.1f} s)', flush=True)
    rmz, rdz = (r['MZ', 0] + r['MZ', 1]) / 2, (r['DZ', 0] + r['DZ', 1]) / 2
    out = decompose(rmz, rdz, rtr)
    day_models = [decompose(r['MZ', d], r['DZ', d], rtr)['model'] for d in (0, 1)]
    Y, SD = hs.population('FC')
    fc, var = np.asarray(Y, float)[IU], np.asarray(SD, float)[IU]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(EDGES, rtr=rtr, rmz=rmz, rdz=rdz, rmz_d1=r['MZ', 0], rmz_d2=r['MZ', 1], rdz_d1=r['DZ', 0], rdz_d2=r['DZ', 1],
             model_d1=day_models[0], model_d2=day_models[1], consistent=(day_models[0] == day_models[1]) & (day_models[0] > 0),
             A_rel=out['A'] / rtr, A_falconer=2 * (rmz - rdz), mean_fc=fc, variability=var,
             variability_after_strength=strength_resid(var, np.abs(fc)), **out,
             meta=json.dumps(dict(n_subjects=int(len(subj)), n_mz=int(len(pairs['MZ'])), n_dz=int(len(pairs['DZ'])),
                                  n_iter=N_ITER, frac=FRAC, r_fc_day_mean_vs_pop=float(np.corrcoef(X[0].mean(0), fc)[0, 1]))))
    m = out['model']
    print(f'{EDGES.name}: models ' + ', '.join(f'{MODELS[k]} {np.mean(m == k):.1%}' for k in MODELS) +
          f'; A median {np.nanmedian(out["A"]):.3f}; r_TR mean {rtr.mean():.3f} ({time.perf_counter() - t:.1f} s)', flush=True)


# ------------------------------------------------------------------------------------------------ bundles
def edge_index():
    L = np.full((N, N), -1)
    L[IU] = np.arange(len(IU[0]))
    return np.maximum(L, L.T)


def features(H):
    ok = np.isfinite(H['A'])
    cols = {'A': H['A'], 'variability': H['variability'], 'variability_after_strength': H['variability_after_strength'],
            'rtr': H['rtr'], 'strength': np.abs(H['mean_fc'])}
    rows = [dict(kind='spearman', a=a, b=b, value=spearmanr(cols[a][ok], cols[b][ok])[0]) for a in cols for b in cols]
    for f in list(cols)[1:]:
        q = hs.qbins(cols[f][ok], 10)
        a = cols['A'][ok]
        rows += [dict(kind='A_by', a=f, q=k, x_mid=np.median(cols[f][ok][q == k]), value=a[q == k].mean(),
                      lo=np.percentile(a[q == k], 25), hi=np.percentile(a[q == k], 75)) for k in range(10)]
    rows += [dict(kind='model_fraction', a=MODELS[k], value=float(np.mean(H['model'] == k))) for k in MODELS]
    return pd.DataFrame(rows)


def regional_h2(H):
    M = np.full((N, N), np.nan)
    M[IU] = H['A']
    M = np.fmax(M, M.T)
    return np.nanmean(M, 1)


def adjusted_h2(D, W):
    """Added-variable curves, fits and standardised slopes of |error| on A, raw / beyond strength / beyond strength +
    variability (as h1_story_stats.adjusted / fits, with A in place of variability)."""
    rows, slopes, fits, bands = [], [], [], []
    folds, w1 = D['fold'], np.ones(len(D['fold']))
    for adj, ctrl in ADJ_H2.items():
        C = hs.demean(hs.zcols(D, ctrl), folds, w1) if ctrl else np.zeros((len(folds), 0))
        v = hs.demean(D['h2'], folds, w1)
        xv = v - C @ hs.wls(C, v, w1)[0] + D['h2'].mean()
        q = hs.qbins(xv, 10)
        for m in OUTCOMES:
            e = hs.demean(D[m], folds, w1)
            ye = e - C @ hs.wls(C, e, w1)[0] + D[m].mean()
            pt, lo, hi = hs.bin_means(ye, q, 10, W)
            rows += [dict(adjust=adj, outcome=m, nbins=10, q=k, x_mid=np.median(xv[q == k]), mean=pt[k], lo=lo[k], hi=hi[k])
                     for k in range(10)]
            B = np.array([hs.line_fit(xv, ye, w) for w in W])
            b0, a0 = hs.line_fit(xv, ye)
            g = np.linspace(*np.percentile(xv, [2, 98]), hs.FIT_GRID)
            Y = B[:, :1] * g + B[:, 1:]
            fits.append(dict(level='edge', x='h2', y='err', model=m, adjust=adj, slope=b0, intercept=a0,
                             lo=np.percentile(B[:, 0], 2.5), hi=np.percentile(B[:, 0], 97.5),
                             p_boot=2 * min((B[:, 0] <= 0).mean(), (B[:, 0] >= 0).mean()), r=float(np.corrcoef(xv, ye)[0, 1]),
                             n=len(xv)))
            bands += [dict(level='edge', x='h2', y='err', model=m, adjust=adj, xg=x, fit=a0 + b0 * x, lo=l, hi=h)
                      for x, l, h in zip(g, np.percentile(Y, 2.5, 0), np.percentile(Y, 97.5, 0))]

            def slope(w):
                Z = hs.demean(hs.zcols(D, ['h2'] + ctrl), folds, w)
                es = hs.demean((D[m] - D[m].mean()) / D[m].std(), folds, w)
                return hs.wls(Z, es, w)[0][0]
            sb = np.array([slope(w) for w in W[:200]])
            slopes.append(dict(adjust=adj, outcome=m, beta=slope(w1), lo=np.percentile(sb, 2.5), hi=np.percentile(sb, 97.5),
                               p_boot=2 * min((sb <= 0).mean(), (sb >= 0).mean())))
    return pd.DataFrame(rows), pd.DataFrame(slopes), pd.DataFrame(fits), pd.DataFrame(bands)


REG_PAIRS = (('h2', 'err_smt_true'), ('h2_res_strength', 'err_smt_true_res_strength'), ('variability', 'h2'), ('sa', 'h2'))


def regional(R, spin_idx, n_boot=1000, seed=0):
    import h1_smt_figures as sf
    rng = np.random.default_rng(seed)
    c = R.iloc[:N]
    spin = []
    for y, x in [(b, a) for a, b in REG_PAIRS] + [('h2', 'strength')]:
        rho, p = sf.spin_corr(c[y].values, c[x].values, spin_idx)
        spin.append(dict(a=y, b=x, rho=rho, p_spin=p, n=int((np.isfinite(c[x]) & np.isfinite(c[y])).sum())))
    curves, fits, bands = [], [], []
    for x, y in REG_PAIRS:
        ok = np.isfinite(c[x]) & np.isfinite(c[y])
        xv, yv = c[x][ok].values.astype(float), c[y][ok].values.astype(float)
        q = hs.qbins(xv, hs.REG_BINS)
        idx = [rng.integers(0, len(xv), len(xv)) for _ in range(n_boot)]
        bs = np.array([[yv[i][q[i] == k].mean() if (q[i] == k).any() else np.nan for k in range(hs.REG_BINS)] for i in idx])
        curves += [dict(x=x, y=y, q=k, x_mid=np.median(xv[q == k]), mean=yv[q == k].mean(), lo=np.nanpercentile(bs[:, k], 2.5),
                        hi=np.nanpercentile(bs[:, k], 97.5), n=int((q == k).sum())) for k in range(hs.REG_BINS)]
        B = np.array([hs.line_fit(xv[i], yv[i]) for i in idx])
        b0, a0 = hs.line_fit(xv, yv)
        g = np.linspace(*np.percentile(xv, [2, 98]), hs.FIT_GRID)
        Y = B[:, :1] * g + B[:, 1:]
        fits.append(dict(level='region', x=x, y=y, model='smt_true' if 'err' in y else '', adjust='', slope=b0, intercept=a0,
                         lo=np.percentile(B[:, 0], 2.5), hi=np.percentile(B[:, 0], 97.5),
                         p_boot=2 * min((B[:, 0] <= 0).mean(), (B[:, 0] >= 0).mean()), r=float(np.corrcoef(xv, yv)[0, 1]),
                         n=len(xv)))
        bands += [dict(level='region', x=x, y=y, model=fits[-1]['model'], adjust='', xg=xx, fit=a0 + b0 * xx, lo=l, hi=h)
                  for xx, l, h in zip(g, np.percentile(Y, 2.5, 0), np.percentile(Y, 97.5, 0))]
    return pd.DataFrame(spin), pd.DataFrame(curves), pd.DataFrame(fits), pd.DataFrame(bands)


def run_bundle(kind, H, spin_idx, n_boot, scope='seed', target='FC'):
    """Error vs HCP twin heritability for one h1 bundle; target UKBB reuses the HCP A (UKBB has no twins)."""
    t = time.perf_counter()
    out = CACHE / (f'{target}_{kind}' if scope == 'seed' else f'{target}_{kind}_{scope}')
    out.mkdir(parents=True, exist_ok=True)
    D, tags, missing = hs.load_bundle_edges(target, kind, scope, 'cortex')
    if D is None:
        print(f'{target}_{kind}: missing {missing}', flush=True)
        return
    L = edge_index()
    ei = L[D['reg'][:, 0], D['reg'][:, 1]]
    Emat = np.full((N, N), np.nan)
    Emat[D['reg'][:, 0], D['reg'][:, 1]] = D['smt_true']
    Emat[D['reg'][:, 1], D['reg'][:, 0]] = D['smt_true']
    np.save(out / 'error_matrix.npy', Emat.astype(np.float32))
    D['h2'] = H['A'][ei]
    keep = np.isfinite(D['h2'])
    Dk = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in D.items()}
    W = hs.boot_weights(Dk['reg'], Dk['fold'], n_boot)
    adj, sl, f_e, b_e = adjusted_h2(Dk, W)
    R = pd.read_csv(hs.CACHE / f'{target}_{kind}_{scope}_cortex' / 'regional.csv')
    R['h2'] = np.r_[regional_h2(H), np.full(len(R) - N, np.nan)]
    ok = np.zeros(len(R), bool); ok[:N] = True
    ok &= np.isfinite(R.err_smt_true) & np.isfinite(R.h2) & np.isfinite(R.strength)
    X = np.column_stack([np.ones(ok.sum()), R.strength[ok]])
    r = np.full(len(R), np.nan)
    r[ok] = R.h2[ok] - X @ np.linalg.lstsq(X, R.h2[ok].values, rcond=None)[0] + R.h2[ok].mean()
    R['h2_res_strength'] = r
    sp, rc, f_r, b_r = regional(R, spin_idx)
    for name, df in (('regional', R), ('spin', sp), ('regional_curves', rc), ('adjusted', adj), ('slopes', sl),
                     ('fits', pd.concat([f_r, f_e])), ('fit_bands', pd.concat([b_r, b_e]))):
        df.to_csv(out / f'{name}.csv', index=False)
    meta = dict(target=target, kind=kind, tags=tags, n_edges_tested=int(len(keep)), n_edges_h2=int(keep.sum()), frac_h2=float(keep.mean()),
                n_boot=n_boot)
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    s = sl.set_index(['outcome', 'adjust'])
    fe = f_e.set_index(['model', 'adjust'])
    spi = sp.set_index(['a', 'b'])
    print(f"{target}_{kind}: {keep.sum()} / {len(keep)} held-out edges with A; regional rho(err, h2) "
          f"{spi.rho[('err_smt_true', 'h2')]:.2f} p_spin {spi.p_spin[('err_smt_true', 'h2')]:.3f}, beyond strength "
          f"{spi.rho[('err_smt_true_res_strength', 'h2_res_strength')]:.2f} p_spin "
          f"{spi.p_spin[('err_smt_true_res_strength', 'h2_res_strength')]:.3f}", flush=True)
    for m in OUTCOMES:
        print('  ' + m + ': ' + '; '.join(f"{a} slope {fe.slope[(m, a)]:.3f} [{fe.lo[(m, a)]:.3f}, {fe.hi[(m, a)]:.3f}] "
                                          f"(std beta {s.beta[(m, a)]:.3f})" for a in ADJ_H2), flush=True)
    print(f'  ({time.perf_counter() - t:.1f} s)', flush=True)


def sa_h2(H, spin_idx, n_boot, seed=0):
    """Heritability along the S-A axis (split-free; every cortical edge with A defined): S-A x S-A decile grid of mean A,
    mean A per tercile edge type (S-S / S-A / A-A, as hs.sa_edge_types; middle-third edges excluded), region-bootstrap
    CIs and spin tests (S-A ranks rotated across parcels, 1,000 spins; edge types re-assigned, A fixed). Contrasts:
    A-A - S-S, ends - cross."""
    S = hs.sa_axis()
    ok = np.isfinite(H['A'])
    reg, a = np.column_stack(IU)[ok], H['A'][ok]
    cuts = np.quantile(S[:N], np.linspace(0, 1, hs.GRID_N + 1)[1:-1])
    t = np.searchsorted(cuts, S[reg], side='right')
    lo, hi = t.min(1), t.max(1)
    grid = pd.DataFrame([dict(lo=i, hi=j, n=int(m.sum()), h2=a[m].mean()) for i in range(hs.GRID_N) for j in range(i, hs.GRID_N)
                         if (m := (lo == i) & (hi == j)).any()])
    n = 3
    tc = np.quantile(S[:N], [1 / 3, 2 / 3])
    labels = ['S–S', 'M–M', 'A–A', 'S–A']

    def means(typ, w=None):
        k = typ >= 0
        ww = np.ones(k.sum()) if w is None else w[k]
        return np.bincount(typ[k], weights=ww * a[k], minlength=n + 1) / np.maximum(np.bincount(typ[k], weights=ww, minlength=n + 1), 1e-12)

    def contrasts(m):
        return {'A-A - S-S': m[2] - m[0], 'ends - cross': (m[0] + m[2]) / 2 - m[3]}

    typ = hs.edge_type_of(S, reg, tc)
    W = hs.boot_weights(reg, np.zeros(len(a), int), n_boot, seed)
    m0, mb = means(typ), np.stack([means(typ, w) for w in W])
    types = pd.DataFrame([dict(type=labels[k], k=k, mean=m0[k], lo=np.percentile(mb[:, k], 2.5), hi=np.percentile(mb[:, k], 97.5),
                               n=int((typ == k).sum())) for k in range(n + 1)])
    cn = []
    for sp in spin_idx:
        Ss = S.copy(); Ss[:N] = S[:N][sp]
        cn.append(contrasts(means(hs.edge_type_of(Ss, reg, tc))))
    cn, cb, c0 = pd.DataFrame(cn), pd.DataFrame([contrasts(x) for x in mb]), contrasts(m0)
    tests = pd.DataFrame([dict(contrast=k, value=v, lo=np.percentile(cb[k], 2.5), hi=np.percentile(cb[k], 97.5),
                               p_spin=(1 + np.sum(np.abs(cn[k] - cn[k].mean()) >= abs(v - cn[k].mean()))) / (1 + len(cn)),
                               null_mean=cn[k].mean(), n_boot=n_boot, n_edges=int(len(a))) for k, v in c0.items()])
    return grid, types, tests


def main(a):
    if 'sa' in a.stage:
        t = time.perf_counter()
        z = np.load(EDGES, allow_pickle=True)
        H = {k: z[k] for k in z.files if k != 'meta'}
        import h1_variability as h1
        g, ty, te = sa_h2(H, h1.spins(), a.boot)
        g.to_csv(CACHE / 'sa_h2_grid.csv', index=False); ty.to_csv(CACHE / 'sa_h2_types.csv', index=False)
        te.to_csv(CACHE / 'sa_h2_tests.csv', index=False)
        print('h2 by S-A tercile type: ' + '; '.join(f'{r.type} {r.mean:.3f}' for r in ty.itertuples()) + '; ' +
              '; '.join(f'{r.contrast} {r.value:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] p_spin {r.p_spin:.3f}' for r in te.itertuples()) +
              f' ({time.perf_counter() - t:.1f} s)', flush=True)
    if 'edges' in a.stage:
        build_edges(a.force)
    if 'bundles' in a.stage:
        z = np.load(EDGES, allow_pickle=True)
        H = {k: z[k] for k in z.files if k != 'meta'}
        features(H).to_csv(CACHE / 'features.csv', index=False)
        import h1_variability as h1
        spin_idx = h1.spins()
        for kind in a.kinds:
            for target in a.targets:
                run_bundle(kind, H, spin_idx, a.boot, a.scope, target)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stage', nargs='+', default=['edges', 'bundles'], choices=('edges', 'bundles', 'sa'))
    p.add_argument('--kinds', nargs='+', default=['spatial', 'random'])
    p.add_argument('--boot', type=int, default=500)
    p.add_argument('--scope', default='seed', choices=('seed', 'pooled'), help='h1 bundle scope (pooled -> FC_<kind>_pooled/)')
    p.add_argument('--targets', nargs='+', default=['FC'], help='h1 bundle targets; UKBB uses the HCP heritability')
    p.add_argument('--force', action='store_true')
    main(p.parse_args())
