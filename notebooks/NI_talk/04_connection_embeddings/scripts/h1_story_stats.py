"""Ch4 H1 story, stage 1 (CPU, login; ~1 min per bundle): every number the H1 story figures draw, cached as small CSVs.

Question: is SMT error larger for connections that vary more between people, and does that survive the edge properties
variability travels with (strength, distance, S-A axis)? h1_story.py only reads these bundles, so figure iterations
never recompute statistics.

Bundle = (target, split kind, scope, view) -> cache/h1/<T>_<random|spatial>_<single|seed>_<cortex|full>/
  scope single   the representative split (r42f0 | s42f3; the figures shown so far)
        seed     all four folds of seed 42 pooled (runs.SEED_SPLITS; every region held out once). Fold fixed effects in
                 every regression (weighted within-fold demeaning) and a fold-stratified region bootstrap.
        pooled   all four folds of every seed (42 + runs.EXTRA_SEEDS + runs.EXTRA_SEEDS_2; 10 seeds), one error per edge: per model (seed x fold) the
                 recalibrated |error| minus that model's mean (the fold effect), averaged over the seeds that tested the
                 edge, grand mean added back (n_tests kept). Folds no longer nest, so one group and a plain region
                 bootstrap; each seed's spin null averaged the same way.
  view  cortex   cortex-cortex held-out edges; full adds subcortex / cerebellum (embedded on the cortical S-A axis)
Error = |y - (a + b pred)|, the 2-parameter recalibration fitted per fold on its test edges. Uncertainty: region
bootstrap (resample each fold's test regions; an edge counts c_i * c_j times), never edge resampling.

Files per bundle:
  meta.json      inputs + fingerprint, edges / regions / folds, test r per fold
  regional.csv   456 parcels: held-out regional |error| (SMT, spin null, gain = null - true), population strength
                 (mean |y| over partners), variability (mean across-subject SD over partners), S-A G1, network
  spin.csv       400 cortical parcels, 1,000 spins: rho / p_spin for variability~G1, error~variability, error~G1,
                 error~strength, strength~variability, and error~variability both residualised on regional strength
  curves.csv     mean SMT (and null) |error| per quantile of each feature (variability, strength, distance, S-A mean,
                 S-A |diff|), quintiles and deciles, pooled + per fold, with 95% CIs
  adjusted.csv   added-variable curves: |error| vs variability, raw / beyond strength (both residualised on strength,
                 means added back, so units stay), quintiles + deciles. Strength is the one control (distance: own analysis)
  slopes.csv     standardised variability slope, raw / beyond strength, 95% CI, p_boot; per fold
  fits.csv, fit_bands.csv  linear trendlines for the correlation panels: regions (400 parcels, parcel bootstrap) and edges
                 (added-variable error vs variability, region bootstrap); slope CI, r, 95% band on a 30-point x grid
  commonality.csv  commonality over {variability, distance, S-A, strength}: variability-centred segments + unique per
                 group + total R2, SMT and spin null, % of total, 95% CIs; per fold point estimates
  features.csv   Spearman correlations among the features on the analysed edges; variability per feature decile
  regional_curves.csv  decile means over cortical parcels (S-A -> error / variability / strength, variability -> error,
                 strength -> error), parcel bootstrap 95% CIs
  sa_grid.csv    edges by (lower, higher) endpoint decile of the S-A axis: strength, variability, SMT / spin-null |error|,
                 each also beyond strength (minus the mean of edges of similar strength)
  sa_edge_types.csv, sa_edge_types_tests.csv  edge types along the axis (S-A quintiles of both endpoints: within-band
                 S-S, 2-2, 3-3, 4-4, A-A, plus cross-axis S-A): SMT and spin-null error, raw and beyond strength, bootstrap
                 CIs; ramp / A-A - S-S / ends - cross contrasts, spin-tested (S-A ranks rotated), also SMT - null
  sa_profile.csv (supplementary) error per decile of the edge's mean S-A rank, all edges / short / long span
S-A axis (--sa-axis): sydnor (default) = Sydnor 2021 (neuromaps sydnor2021 SAaxis, fsLR 32k -> Schaefer-400 means,
ranked; cache/sa_axis/), subcortex embedded by FC weighting; g1 = the original FC G1 axis (edge_attributes.py), written to
<key>_g1/ bundles. rho(Sydnor, G1) = 0.83 across the 400 parcels. Both ends = |axis - median|.

  python notebooks/NI_talk/04_connection_embeddings/scripts/h1_story_stats.py [--targets FC SC] [--kinds random spatial]
         [--scopes single seed] [--views cortex full] [--boot 500] [--force] [--only sa fits]
"""
import argparse
import functools
import hashlib
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import paths  # noqa: E402
import runs  # noqa: E402

paths.enter_repo()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

CH4 = paths.chapter_dir(4)
CACHE = CH4 / 'cache' / 'h1'
KINDS = {'random': ('r42f0', 'r42'), 'spatial': ('s42f3', 's42')}  # kind -> (single split, seed key)
SCOPES = ('single', 'seed', 'pooled') + tuple(f'seed{n}' for n in runs.EXTRA_SEEDS + runs.EXTRA_SEEDS_2)  # seed<N>: one extra seed's 4 folds
VIEWS = ('cortex', 'full')
NON_CORTEX = ('Subcortical', 'Cerebellum')
# features shown on the error / variability panels (key -> attribute); S-A: mean G1 of the endpoints and |dG1|
FEATS = ('variability', 'strength', 'distance', 'sa_mean', 'sa_diff')
GROUPS = {'variability': ['variability'], 'distance': ['distance', 'interhemispheric'], 'hierarchy': ['sa_mean', 'sa_diff'],
          'strength': ['strength']}  # SC adds consensus to strength
ADJUST = {'raw': [], 'strength': ['strength']}  # strength is the one control (mean-variance coupling); distance: own analysis
BINS = (5, 10)
OUTCOMES = ('smt_true', 'smt_null')
SA_FILE = CH4 / 'cache' / 'sa_axis' / 'sydnor2021_SAaxis_schaefer400.csv'  # neuromaps sydnor2021 SAaxis, Schaefer-400 means
GRID_N = 10      # S-A x S-A grid: deciles of the cortical axis
SA_BANDS = (3, 5)  # S-A edge types: terciles and quintiles of the cortical axis (within-band S-S ... A-A, plus cross S-A)
FIT_GRID = 30    # x points on which fitted lines and their bootstrap bands are stored
REG_BINS = 10    # regional binned curves (deciles of parcels)


# ------------------------------------------------------------------------------------------------- load
def pooled_seeds():
    return [42] + sorted(runs.EXTRA_SEEDS + runs.EXTRA_SEEDS_2)


def tags_for(target, kind, scope):
    single, seed = KINDS[kind]
    if scope == 'pooled':  # seed 42 first: region tables / indices come from tags[0]
        return [runs.tag(target, s) for sd in pooled_seeds() for s in runs.SEED_SPLITS[f'{kind[0]}{sd}']]
    if scope.startswith('seed') and scope != 'seed':  # per-seed replication bundles
        seed = f'{kind[0]}{scope[4:]}'
    splits = [single] if scope == 'single' else runs.SEED_SPLITS[seed]
    return [runs.tag(target, s) for s in splits]


def fingerprint(tags, n_boot):
    h = hashlib.md5(str(n_boot).encode())
    for t in tags:
        f = CH4 / 'cache' / f'edge_attrs_{t}.npz'
        h.update(f'{t}{f.stat().st_size}{f.stat().st_mtime_ns}'.encode())
    h.update(Path(__file__).read_bytes() + SA_SOURCE.encode())
    return h.hexdigest()[:12]


SA_SOURCE = 'sydnor'  # --sa-axis: 'sydnor' (default) | 'g1' (the original FC G1 axis of edge_attributes.py)


def sa_suffix():
    return '' if SA_SOURCE == 'sydnor' else f'_{SA_SOURCE}'


@functools.lru_cache(None)
def sa_axis():
    """S-A axis per parcel (456). sydnor: Sydnor 2021 rank (1 = sensorimotor, 400 = association) on cortex; subcortex /
    cerebellum embedded on it as the FC-weighted mean rank of their top-10% positive cortical partners (as for G1).
    g1: the original axis, FC G1 (diffusion map on cortex, subcortex embedded; tables/ch4_region_axes_<TAG>.csv)."""
    if SA_SOURCE == 'g1':
        tag = runs.tag('FC', 'r42f0')  # G1 is computed on group FC, identical for every split / target
        S = np.full(456, np.nan)
        S[np.load(CH4 / 'cache' / 'edges' / f'{tag}.npz', allow_pickle=True)['region_true_idx']] = \
            pd.read_csv(CH4 / 'tables' / f'ch4_region_axes_{tag}.csv').fc_g1.values
        return S
    from scipy.stats import rankdata
    S = np.full(456, np.nan)
    S[:400] = rankdata(pd.read_csv(SA_FILE).sydnor_sa_rank.values)
    F = np.array(population('FC')[0], float)
    for r in range(400, 456):
        w = F[r, :400].copy()
        w[w < max(np.quantile(w, 0.9), 0)] = 0
        S[r] = np.sum(w * S[:400]) / np.sum(w) if w.sum() > 0 else np.nan
    return S


def load_fold(tag, view, fold):
    """Held-out edges of one fold: recalibrated |error| per model, features, region ids (parcellation index)."""
    target = tag.split('_')[0]
    z = np.load(CH4 / 'cache' / f'edge_attrs_{tag}.npz', allow_pickle=True)
    true_idx = np.load(CH4 / 'cache' / 'edges' / f'{tag}.npz', allow_pickle=True)['region_true_idx']
    t = (z['split'] == 'test') & np.isfinite(z['g1_mean'])
    if view == 'cortex':
        t &= z['cortex_i'] & z['cortex_j']
    y = z['y'][t].astype(np.float64)
    d = {'fold': np.full(t.sum(), fold), 'reg': true_idx[z['pairs'][t]], 'y': y}
    r = {}
    for m in OUTCOMES:
        p = z[f'pred_{m}'][t].astype(np.float64)
        b, a0 = np.polyfit(p, y, 1)
        d[m] = np.abs(y - (a0 + b * p))
        r[m] = float(np.corrcoef(p, y)[0, 1])
    Sa = sa_axis()[d['reg']]  # S-A position of the two endpoints (Sydnor rank or G1; G1 also kept as g1_*)
    d.update(variability=z['var_sd'][t], strength=np.abs(y), distance=z['distance'][t],
             interhemispheric=z['interhemispheric'][t].astype(float), sa_mean=Sa.mean(1), sa_diff=np.abs(Sa[:, 0] - Sa[:, 1]),
             sa_lo=Sa.min(1), sa_hi=Sa.max(1), g1_mean=z['g1_mean'][t], g1_diff=z['g1_diff'][t])
    if target == 'SC':
        d['consensus'] = z['consensus'][t]
    return {k: np.asarray(v, np.float64) if k not in ('reg', 'fold') else v for k, v in d.items()}, r


def load_bundle_edges(target, kind, scope, view):
    tags = tags_for(target, kind, scope)
    missing = [t for t in tags if not (CH4 / 'cache' / f'edge_attrs_{t}.npz').exists()]
    if missing:
        return None, tags, missing
    parts, rs = [], {}
    for k, t in enumerate(tags):
        d, r = load_fold(t, view, k)
        parts.append(d)
        rs[t] = r
    D = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    D['test_r'] = rs
    if scope == 'pooled':
        D = one_per_edge(D)
    return D, tags, []


def one_per_edge(D):
    """Pooled scope: each model's (seed x fold) |error| minus its mean, averaged per edge over the models that tested it,
    grand mean added back; edge features are per edge (population target), so the first copy is kept. fold -> 0."""
    reg = np.sort(D['reg'], 1)
    key = reg[:, 0] * 10000 + reg[:, 1]
    u, first, inv, cnt = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
    out = {k: v[first] for k, v in D.items() if isinstance(v, np.ndarray) and len(v) == len(key) and k not in OUTCOMES}
    for m in OUTCOMES:
        e = D[m].copy()
        for f in np.unique(D['fold']):
            s = D['fold'] == f
            e[s] -= e[s].mean()
        out[m] = np.bincount(inv, weights=e) / cnt + D[m].mean()
    out['reg'], out['fold'], out['n_tests'] = reg[first], np.zeros(len(u), int), cnt.astype(np.float64)
    out['test_r'] = D['test_r']
    return out


# ------------------------------------------------------------------------------------------ bootstrap
def boot_weights(reg, fold, n_boot, seed=0):
    """Fold-stratified region bootstrap: per fold, resample its test regions; edge weight = c_i * c_j."""
    rng = np.random.default_rng(seed)
    key = fold[:, None] * 10000 + reg  # (fold, region) ids
    ids = np.unique(key)
    pos = np.searchsorted(ids, key)
    fold_of = ids // 10000
    W = np.empty((n_boot, len(reg)))
    for b in range(n_boot):
        c = np.zeros(len(ids))
        for f in np.unique(fold_of):
            idx = np.flatnonzero(fold_of == f)
            c[idx] = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx))
        W[b] = c[pos[:, 0]] * c[pos[:, 1]]
    return W


def demean(X, fold, w):
    """Weighted within-fold demeaning (fold fixed effects); X (n,) or (n, k)."""
    X = np.array(X, np.float64)
    for f in np.unique(fold):
        m = fold == f
        sw = w[m].sum()
        if sw > 0:
            X[m] = X[m] - (w[m] @ X[m]) / sw
    return X


def wls(X, e, w):
    """Weighted least squares on demeaned data (no intercept); coefficients and weighted R2."""
    sw = np.sqrt(w)
    if X.shape[1] == 0:
        return np.zeros(0), 0.0
    beta = np.linalg.lstsq(X * sw[:, None], e * sw, rcond=None)[0]
    r = e - X @ beta
    return beta, 1 - np.sum(w * r ** 2) / np.sum(w * e ** 2)


def bin_means(e, b, n, W):
    pt = np.array([e[b == k].mean() for k in range(n)])
    if W is None:
        return pt, None, None
    M = np.stack([np.bincount(b, weights=w * e, minlength=n) / np.maximum(np.bincount(b, weights=w, minlength=n), 1e-12) for w in W])
    return pt, np.percentile(M, 2.5, 0), np.percentile(M, 97.5, 0)


def qbins(v, n):
    return np.clip(np.searchsorted(np.quantile(v, np.linspace(0, 1, n + 1)[1:-1]), v, side='right'), 0, n - 1)


# ------------------------------------------------------------------------------------------- analyses
def zcols(D, names):
    return np.column_stack([(D[k] - D[k].mean()) / D[k].std() for k in names])


def curves(D, W):
    rows = []
    folds = np.unique(D['fold'])
    for feat in FEATS:
        x = D[feat]
        for nb in BINS:
            q = qbins(x, nb)
            for m in OUTCOMES:
                pt, lo, hi = bin_means(D[m], q, nb, W)
                rows += [dict(feature=feat, nbins=nb, outcome=m, fold='pooled', q=k, x_mid=np.median(x[q == k]), mean=pt[k],
                              lo=lo[k], hi=hi[k], n=int((q == k).sum())) for k in range(nb)]
                if len(folds) > 1:
                    for f in folds:
                        s = D['fold'] == f
                        qf = qbins(x[s], nb)
                        ptf = bin_means(D[m][s], qf, nb, None)[0]
                        rows += [dict(feature=feat, nbins=nb, outcome=m, fold=int(f), q=k, x_mid=np.median(x[s][qf == k]),
                                      mean=ptf[k], n=int((qf == k).sum())) for k in range(nb)]
    return pd.DataFrame(rows)


def adjusted(D, W, target):
    """Added-variable curves (FWL): residualise error and variability on the controls (+ fold effects); add means back."""
    rows, slopes = [], []
    folds = D['fold']
    w1 = np.ones(len(folds))
    for adj, ctrl in ADJUST.items():
        ctrl = ctrl + (['consensus'] if target == 'SC' and adj != 'raw' else [])
        C = demean(zcols(D, ctrl), folds, w1) if ctrl else np.zeros((len(folds), 0))
        v = demean(D['variability'], folds, w1)
        bv = wls(C, v, w1)[0]
        xv = v - C @ bv + D['variability'].mean()
        for m in OUTCOMES:
            e = demean(D[m], folds, w1)
            be = wls(C, e, w1)[0]
            ye = e - C @ be + D[m].mean()
            for nb in BINS:
                q = qbins(xv, nb)
                pt, lo, hi = bin_means(ye, q, nb, W)
                rows += [dict(adjust=adj, outcome=m, nbins=nb, q=k, x_mid=np.median(xv[q == k]), mean=pt[k], lo=lo[k], hi=hi[k])
                         for k in range(nb)]
            # standardised partial slope of variability (error SD per variability SD), bootstrap CI with refits
            def slope(w, idx=None):
                Z = demean(zcols(D, ['variability'] + ctrl), folds, w)
                es = demean((D[m] - D[m].mean()) / D[m].std(), folds, w)
                return wls(Z, es, w)[0][0]
            s0 = slope(w1)
            sb = np.array([slope(w) for w in W[:200]])
            slopes.append(dict(adjust=adj, outcome=m, fold='pooled', beta=s0, lo=np.percentile(sb, 2.5), hi=np.percentile(sb, 97.5),
                               p_boot=2 * min((sb <= 0).mean(), (sb >= 0).mean())))
            for f in np.unique(folds) if len(np.unique(folds)) > 1 else []:
                s = folds == f
                Z = zcols({k: D[k][s] for k in ['variability'] + ctrl}, ['variability'] + ctrl)
                es = (D[m][s] - D[m][s].mean()) / D[m][s].std()
                Z = Z - Z.mean(0)
                slopes.append(dict(adjust=adj, outcome=m, fold=int(f), beta=wls(Z, es, np.ones(s.sum()))[0][0]))
    return pd.DataFrame(rows), pd.DataFrame(slopes)


def commonality_one(Zd, cols, e, w):
    G = list(cols)
    r2 = {}
    for k in range(len(G) + 1):
        for S in itertools.combinations(G, k):
            keep = [c for g in G if g not in S for c in cols[g]]
            r2[frozenset(S)] = wls(Zd[:, keep], e, w)[1] if keep else 0.0
    C = {}
    for k in range(1, len(G) + 1):
        for T in itertools.combinations(G, k):
            C[T] = sum((-1) ** (len(S) + len(T) + 1) * r2[frozenset(S)] for j in range(len(T) + 1) for S in itertools.combinations(T, j))
    full = r2[frozenset()]
    out = {f'unique {g}': C[(g,)] for g in G}
    for g in G[1:]:
        out[f'variability & {g}'] = C[('variability', g)]
    out['variability & 3+ groups'] = sum(v for T, v in C.items() if 'variability' in T and len(T) >= 3)
    out['without variability'] = sum(v for T, v in C.items() if 'variability' not in T)
    out['variability total'] = sum(v for T, v in C.items() if 'variability' in T)  # = R2 of error ~ variability alone
    out['total R2'] = full
    return out


def commonality(D, W, target, n_comm):
    groups = {g: list(c) for g, c in GROUPS.items()}
    if target == 'SC':
        groups['strength'] = groups['strength'] + ['consensus']
    names = [c for g in groups.values() for c in g]
    cols = {g: [names.index(c) for c in groups[g]] for g in groups}
    Z = zcols(D, names)
    folds = D['fold']
    rows = []

    def run(m, w, sel=None):
        s = slice(None) if sel is None else sel
        e = (D[m][s] - D[m][s].mean()) / D[m][s].std()
        return commonality_one(demean(Z[s], folds[s], w), cols, demean(e, folds[s], w), w)

    for m in OUTCOMES:
        w1 = np.ones(len(folds))
        c0 = run(m, w1)
        cb = pd.DataFrame([run(m, w) for w in W[:n_comm]])
        pb = 100 * cb.div(cb['total R2'], axis=0)
        rows += [dict(outcome=m, fold='pooled', component=k, r2=v, lo=np.percentile(cb[k], 2.5), hi=np.percentile(cb[k], 97.5),
                      pct=100 * v / c0['total R2'], pct_lo=np.percentile(pb[k], 2.5), pct_hi=np.percentile(pb[k], 97.5))
                 for k, v in c0.items()]
        if len(np.unique(folds)) > 1:
            for f in np.unique(folds):
                s = folds == f
                cf = run(m, np.ones(s.sum()), s)
                rows += [dict(outcome=m, fold=int(f), component=k, r2=v, pct=100 * v / cf['total R2']) for k, v in cf.items()]
    return pd.DataFrame(rows)


def features(D, target):
    names = list(FEATS) + (['consensus'] if target == 'SC' else [])
    rows = [dict(kind='spearman', a=a, b=b, value=spearmanr(D[a], D[b])[0]) for a in names for b in names]
    for feat in names[1:]:
        q = qbins(D[feat], 10)
        rows += [dict(kind='variability_by', a=feat, q=k, x_mid=np.median(D[feat][q == k]), value=D['variability'][q == k].mean(),
                      lo=np.percentile(D['variability'][q == k], 25), hi=np.percentile(D['variability'][q == k], 75))
                 for k in range(10) if (q == k).any()]  # tied values (SC consensus) can leave bins empty
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------- regional
def population(target):
    import h1_smt_figures as sf  # cached population target / across-subject SD (456 x 456)
    return sf.population(target)


def region_frame(D, target, view, tags):
    Y, SD = population(target)
    axes = pd.read_csv(CH4 / 'tables' / f'ch4_region_axes_{tags[0]}.csv')
    true_idx = np.load(CH4 / 'cache' / 'edges' / f'{tags[0]}.npz', allow_pickle=True)['region_true_idx']
    nets = np.full(456, '', dtype=object)
    nets[true_idx] = axes['network'].values
    g1 = np.full(456, np.nan)
    g1[true_idx] = axes['fc_g1'].values
    partners = np.ones(456, bool) if view == 'full' else ~np.isin(nets, NON_CORTEX)
    A, V = np.abs(np.array(Y, float)), np.array(SD, float)
    np.fill_diagonal(A, np.nan); np.fill_diagonal(V, np.nan)
    sa = sa_axis()
    out = pd.DataFrame({'parcel': np.arange(456), 'network': nets, 'g1': g1, 'sa': sa, 'sa_abs': np.abs(sa - np.nanmedian(sa[:400])),
                        'strength': np.nanmean(A[:, partners], 1), 'variability': np.nanmean(V[:, partners], 1)})
    for m in OUTCOMES:
        s, n = np.zeros(456), np.zeros(456)
        for c in (0, 1):
            np.add.at(s, D['reg'][:, c], D[m]); np.add.at(n, D['reg'][:, c], 1)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[f'err_{m}'] = np.where(n > 0, s / n, np.nan)
        out['n_edges'] = n
    out['gain'] = out['err_smt_null'] - out['err_smt_true']
    fold = np.full(456, -1)
    for c in (0, 1):
        fold[D['reg'][:, c]] = D['fold']
    out['fold'] = fold
    # regional analogue of the edge analysis: error and variability residualised on strength (cortex, tested parcels)
    c = np.zeros(456, bool); c[:400] = True
    ok = c & np.isfinite(out['err_smt_true']) & np.isfinite(out['variability']) & np.isfinite(out['strength'])
    X = np.column_stack([np.ones(ok.sum()), out['strength'][ok]])
    for col in ('err_smt_true', 'variability'):
        r = np.full(456, np.nan)
        yv = out[col][ok].values
        r[ok] = yv - X @ np.linalg.lstsq(X, yv, rcond=None)[0] + yv.mean()
        out[f'{col}_res_strength'] = r
    return out


def spin_tests(R, spin_idx):
    import h1_smt_figures as sf
    c = R.iloc[:400]
    tests = [('variability', 'g1'), ('err_smt_true', 'variability'), ('err_smt_true', 'g1'), ('err_smt_true', 'strength'),
             ('strength', 'variability'), ('gain', 'variability'), ('gain', 'g1'),
             ('err_smt_true_res_strength', 'variability_res_strength'),  # partial: net of regional strength
             ('variability', 'sa'), ('err_smt_true', 'sa'), ('strength', 'sa'),  # Sydnor S-A axis
             ('variability', 'sa_abs'), ('err_smt_true', 'sa_abs'),  # distance from the axis midpoint (both ends)
             ('err_smt_true_res_strength', 'sa')]
    rows = []
    for a, b in tests:
        rho, p = sf.spin_corr(c[a].values, c[b].values, spin_idx)
        rows.append(dict(a=a, b=b, rho=rho, p_spin=p, n=int((np.isfinite(c[a]) & np.isfinite(c[b])).sum())))
    return pd.DataFrame(rows)


def regional_curves(R, n_boot=1000, seed=0):
    """Binned regional relationships (cortical parcels with a held-out error): decile means of y per x, parcel bootstrap."""
    rng = np.random.default_rng(seed)
    c = R.iloc[:400]
    rows = []
    for x, y in (('sa', 'err_smt_true'), ('sa', 'variability'), ('variability', 'err_smt_true'), ('strength', 'err_smt_true'),
                 ('sa', 'strength'), ('variability_res_strength', 'err_smt_true_res_strength')):
        ok = np.isfinite(c[x]) & np.isfinite(c[y])
        xv, yv = c[x][ok].values, c[y][ok].values
        q = qbins(xv, REG_BINS)
        pt = np.array([yv[q == k].mean() for k in range(REG_BINS)])
        bs = []
        for _ in range(n_boot):
            i = rng.integers(0, len(xv), len(xv))
            bs.append([yv[i][q[i] == k].mean() if (q[i] == k).any() else np.nan for k in range(REG_BINS)])
        bs = np.array(bs)
        rows += [dict(x=x, y=y, q=k, x_mid=np.median(xv[q == k]), mean=pt[k], lo=np.nanpercentile(bs[:, k], 2.5),
                      hi=np.nanpercentile(bs[:, k], 97.5), n=int((q == k).sum())) for k in range(REG_BINS)]
    return pd.DataFrame(rows)


def after_strength(D, v, n=20):
    """v minus the mean v of edges of similar strength (per fold, strength ventiles); global mean added back, so units stay."""
    v = np.asarray(v, np.float64)
    res = np.empty_like(v)
    for f in np.unique(D['fold']):
        s = D['fold'] == f
        qs = qbins(D['strength'][s], n)
        m = np.bincount(qs, weights=v[s], minlength=n) / np.maximum(np.bincount(qs, minlength=n), 1)
        res[s] = v[s] - m[qs]
    return res + v.mean()


def err_after_strength(D, n=20):
    return after_strength(D, D['smt_true'], n)


def edge_type_of(S, reg, cuts):
    """Edge type by the S-A bands (quantiles of the cortical axis) of its two endpoints: k when both endpoints sit in band
    k (0 = S-S ... n-1 = A-A); n for the cross-axis type (one endpoint in the bottom band, one in the top); -1 otherwise."""
    t = np.searchsorted(cuts, S[reg], side='right')
    lo, hi = t.min(1), t.max(1)
    n = len(cuts) + 1
    return np.where(lo == hi, lo, np.where((lo == 0) & (hi == n - 1), n, -1))


def type_labels(n):
    mid = ['M–M'] if n == 3 else [f'{k}–{k}' for k in range(2, n)]
    return ['S–S'] + mid + ['A–A', 'S–A']


def sa_edge_types(D, W, spin_idx, n):
    """Error by edge type along the S-A axis: within-band edges for each of n bands (S-S ... A-A) plus the cross-axis type
    (S-A), raw and beyond strength, for the SMT and the spin-null SMT. Contrasts: ramp (least-squares slope of the n
    within-band means per band), A-A - S-S, and ends - cross (mean(S-S, A-A) - S-A); bootstrap CIs (fold-stratified region
    bootstrap) and spin tests (S-A ranks rotated across cortical parcels, 1,000 spins; edge types re-assigned, errors
    fixed). 'smt_true - smt_null' rows test whether the SMT's pattern differs from the spin-null SMT's."""
    S = sa_axis()
    cuts = np.quantile(S[:400], np.linspace(0, 1, n + 1)[1:-1])
    labels = type_labels(n)
    E = {(m, o): (D[m] if o == 'raw' else after_strength(D, D[m])) for m in OUTCOMES for o in ('raw', 'after_strength')}
    xb = np.arange(n) - (n - 1) / 2

    def means(typ, e, w=None):
        k = typ >= 0
        ww = np.ones(k.sum()) if w is None else w[k]
        return np.bincount(typ[k], weights=ww * e[k], minlength=n + 1) / np.maximum(np.bincount(typ[k], weights=ww, minlength=n + 1), 1e-12)

    def contrasts(m):
        return {'ramp (per band)': float(xb @ m[:n] / (xb @ xb)), 'A-A - S-S': m[n - 1] - m[0], 'ends - cross': (m[0] + m[n - 1]) / 2 - m[n]}

    typ = edge_type_of(S, D['reg'], cuts)
    null_types = []
    for sp in spin_idx:
        Ss = S.copy()
        Ss[:400] = S[:400][sp]
        null_types.append(edge_type_of(Ss, D['reg'], cuts))
    rows, C0, CB, CN = [], {}, {}, {}
    for (m, o), e in E.items():
        m0 = means(typ, e)
        mb = np.stack([means(typ, e, w) for w in W])
        rows += [dict(bands=n, type=labels[k], k=k, model=m, outcome=o, mean=m0[k], lo=np.percentile(mb[:, k], 2.5),
                      hi=np.percentile(mb[:, k], 97.5), n=int((typ == k).sum())) for k in range(n + 1)]
        C0[m, o] = contrasts(m0)
        CB[m, o] = pd.DataFrame([contrasts(x) for x in mb])
        CN[m, o] = pd.DataFrame([contrasts(means(nt, e)) for nt in null_types])
    for o in ('raw', 'after_strength'):
        C0['smt_true - smt_null', o] = {k: C0['smt_true', o][k] - C0['smt_null', o][k] for k in C0['smt_true', o]}
        CB['smt_true - smt_null', o] = CB['smt_true', o] - CB['smt_null', o]
        CN['smt_true - smt_null', o] = CN['smt_true', o] - CN['smt_null', o]
    tests = []
    for (m, o), c0 in C0.items():
        cb, cn = CB[m, o], CN[m, o]
        tests += [dict(bands=n, contrast=k, model=m, outcome=o, value=v, lo=np.percentile(cb[k], 2.5), hi=np.percentile(cb[k], 97.5),
                       p_boot=2 * min((cb[k] <= 0).mean(), (cb[k] >= 0).mean()),
                       p_spin=(1 + np.sum(np.abs(cn[k] - cn[k].mean()) >= abs(v - cn[k].mean()))) / (1 + len(cn)),
                       null_mean=cn[k].mean()) for k, v in c0.items()]
    return pd.DataFrame(rows), pd.DataFrame(tests)


def sa_profile(D, W, n=10):
    """Supplementary: error vs the edge's position on the S-A axis (mean rank of its endpoints, deciles over edges), raw and
    beyond strength, SMT and spin-null SMT; for all edges and split by span (|S-A difference| below / above its median)."""
    b = qbins(D['sa_mean'], n)
    short = D['sa_diff'] <= np.median(D['sa_diff'])
    rows = []
    for m in OUTCOMES:
        for o in ('raw', 'after_strength'):
            e = D[m] if o == 'raw' else after_strength(D, D[m])
            for span, k in (('all', np.ones(len(e), bool)), ('short', short), ('long', ~short)):
                pt, lo, hi = bin_means(e[k], b[k], n, W[:, k])
                rows += [dict(model=m, outcome=o, span=span, q=q, x_mid=float(np.median(D['sa_mean'][k][b[k] == q])), mean=pt[q],
                              lo=lo[q], hi=hi[q], n=int((b[k] == q).sum())) for q in range(n)]
    return pd.DataFrame(rows)


def sa_grid(D):
    """Edges on the S-A axis: cell (lower endpoint decile, higher endpoint decile) of the cortical Sydnor rank; mean
    strength, variability and SMT / spin-null |error|, raw and beyond strength (per fold, minus the mean of edges of
    similar strength, strength ventiles; global mean added back)."""
    cuts = np.quantile(sa_axis()[:400], np.linspace(0, 1, GRID_N + 1)[1:-1])
    lo, hi = np.searchsorted(cuts, D['sa_lo'], side='right'), np.searchsorted(cuts, D['sa_hi'], side='right')
    cols = {'variability': D['variability'], 'variability_after_strength': after_strength(D, D['variability']),
            'err': D['smt_true'], 'err_after_strength': err_after_strength(D), 'err_null': D['smt_null'],
            'err_null_after_strength': after_strength(D, D['smt_null']), 'strength': D['strength']}
    rows = []
    for a in range(GRID_N):
        for b in range(a, GRID_N):
            m = (lo == a) & (hi == b)
            if m.sum():
                rows.append(dict(lo=a, hi=b, n=int(m.sum()), **{k: v[m].mean() for k, v in cols.items()}))
    return pd.DataFrame(rows)


def write_sa(D, W, spin_idx, out, key):
    sa_grid(D).to_csv(out / 'sa_grid.csv', index=False)
    sa_profile(D, W).to_csv(out / 'sa_profile.csv', index=False)
    parts = [sa_edge_types(D, W, spin_idx, n) for n in SA_BANDS]
    et, tt = pd.concat([p[0] for p in parts]), pd.concat([p[1] for p in parts])
    et.to_csv(out / 'sa_edge_types.csv', index=False); tt.to_csv(out / 'sa_edge_types_tests.csv', index=False)
    for f in ('sa_blocks.csv', 'sa_blocks_tests.csv'):  # superseded by sa_edge_types (terciles -> SA_BANDS bands)
        (out / f).unlink(missing_ok=True)
    t = tt.set_index(['bands', 'contrast', 'model', 'outcome'])
    for n in SA_BANDS:
        msg = []
        for m in ('smt_true', 'smt_null', 'smt_true - smt_null'):
            r = t.loc[(n, 'A-A - S-S', m, 'after_strength')]
            msg.append(f'{m} {r.value:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] p_spin {r.p_spin:.3f}')
        print(f"{key}: {n} bands, A-A - S-S beyond strength: " + '; '.join(msg), flush=True)


REG_FITS = (('variability', 'err_smt_true'), ('variability_res_strength', 'err_smt_true_res_strength'), ('strength', 'err_smt_true'),
            ('sa', 'variability'), ('sa', 'err_smt_true'), ('sa', 'strength'))


def line_fit(x, y, w=None):
    w = np.ones(len(x)) if w is None else w
    sw = w.sum()
    mx, my = w @ x / sw, w @ y / sw
    b = (w * (x - mx)) @ (y - my) / max((w * (x - mx)) @ (x - mx), 1e-300)
    return b, my - b * mx


def fits(D, W, R, n_boot=1000, seed=0):
    """Linear trendlines for the correlation panels, through the underlying data: OLS slope / intercept, Pearson r, 95%
    bootstrap CIs (slope) and a 95% band on FIT_GRID x points. Regions: 400 cortical parcels, parcel bootstrap. Edges:
    added-variable error vs variability (raw / beyond strength; residualised as in adjusted(), fold effects removed, means
    added back), fold-stratified region bootstrap. Returns (fits, bands)."""
    rng = np.random.default_rng(seed)
    rows, bands = [], []

    def add(level, x, y, model, adj, xv, yv, B):
        b0, a0 = line_fit(xv, yv)
        g = np.linspace(*np.percentile(xv, [2, 98]), FIT_GRID)
        Y = B[:, :1] * g + B[:, 1:]
        p = 2 * min((B[:, 0] <= 0).mean(), (B[:, 0] >= 0).mean())
        rows.append(dict(level=level, x=x, y=y, model=model, adjust=adj, slope=b0, intercept=a0, lo=np.percentile(B[:, 0], 2.5),
                         hi=np.percentile(B[:, 0], 97.5), p_boot=p, r=float(np.corrcoef(xv, yv)[0, 1]), n=len(xv)))
        bands.extend(dict(level=level, x=x, y=y, model=model, adjust=adj, xg=xg, fit=a0 + b0 * xg, lo=l, hi=h)
                     for xg, l, h in zip(g, np.percentile(Y, 2.5, 0), np.percentile(Y, 97.5, 0)))

    c = R.iloc[:400]
    for x, y in REG_FITS:
        ok = np.isfinite(c[x]) & np.isfinite(c[y])
        xv, yv = c[x][ok].values.astype(float), c[y][ok].values.astype(float)
        B = np.array([line_fit(xv[i], yv[i]) for i in (rng.integers(0, len(xv), len(xv)) for _ in range(n_boot))])
        add('region', x, y, 'smt_true' if 'err' in y else '', '', xv, yv, B)
    folds, w1 = D['fold'], np.ones(len(D['fold']))
    for adj, ctrl in ADJUST.items():
        ctrl = ctrl + (['consensus'] if 'consensus' in D and adj != 'raw' else [])
        C = demean(zcols(D, ctrl), folds, w1) if ctrl else np.zeros((len(folds), 0))
        v = demean(D['variability'], folds, w1)
        xv = v - C @ wls(C, v, w1)[0] + D['variability'].mean()
        for m in OUTCOMES:
            e = demean(D[m], folds, w1)
            ye = e - C @ wls(C, e, w1)[0] + D[m].mean()
            add('edge', 'variability', 'err', m, adj, xv, ye, np.array([line_fit(xv, ye, w) for w in W]))
    return pd.DataFrame(rows), pd.DataFrame(bands)


def write_fits(D, W, R, out, key):
    F, Bn = fits(D, W, R)
    F.to_csv(out / 'fits.csv', index=False); Bn.to_csv(out / 'fit_bands.csv', index=False)
    e = F[F.level == 'edge'].set_index(['model', 'adjust'])
    print(f"{key}: edge fit slope (|error| per SD variability) SMT raw {e.slope[('smt_true', 'raw')]:.3f}, beyond strength "
          f"{e.slope[('smt_true', 'strength')]:.3f} [{e.lo[('smt_true', 'strength')]:.3f}, {e.hi[('smt_true', 'strength')]:.3f}]; "
          f"null beyond strength {e.slope[('smt_null', 'strength')]:.3f}", flush=True)


# ------------------------------------------------------------------------------------------------- main
def run_bundle(target, kind, scope, view, a, spin_idx):
    key = f'{target}_{kind}_{scope}_{view}{sa_suffix()}'
    out = CACHE / key
    D, tags, missing = load_bundle_edges(target, kind, scope, view)
    if D is None:
        print(f'{key}: missing {missing}; skipping', flush=True)
        return
    if a.only:  # add / refresh analyses in an existing bundle (no full recompute)
        W = boot_weights(D['reg'], D['fold'], a.boot)
        if 'sa' in a.only:
            write_sa(D, W, spin_idx, out, key)
        if 'regional' in a.only:
            regional_curves(pd.read_csv(out / 'regional.csv')).to_csv(out / 'regional_curves.csv', index=False)
        if 'fits' in a.only:
            write_fits(D, W, pd.read_csv(out / 'regional.csv'), out, key)
        return
    fp = fingerprint(tags, a.boot)
    if (out / 'meta.json').exists() and not a.force and json.loads((out / 'meta.json').read_text()).get('fingerprint') == fp:
        print(f'{key}: up to date', flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    W = boot_weights(D['reg'], D['fold'], a.boot)
    curves(D, W).to_csv(out / 'curves.csv', index=False)
    adj, sl = adjusted(D, W, target)
    adj.to_csv(out / 'adjusted.csv', index=False); sl.to_csv(out / 'slopes.csv', index=False)
    K = commonality(D, W, target, a.n_comm)
    K.to_csv(out / 'commonality.csv', index=False)
    features(D, target).to_csv(out / 'features.csv', index=False)
    R = region_frame(D, target, view, tags)
    R.to_csv(out / 'regional.csv', index=False)
    S = spin_tests(R, spin_idx)
    S.to_csv(out / 'spin.csv', index=False)
    regional_curves(R).to_csv(out / 'regional_curves.csv', index=False)
    write_sa(D, W, spin_idx, out, key)
    write_fits(D, W, R, out, key)
    meta = dict(key=key, target=target, kind=kind, scope=scope, view=view, tags=tags, fingerprint=fp, n_boot=a.boot,
                n_comm=a.n_comm, n_edges=int(len(D['y'])), n_regions=int(len(np.unique(D['reg']))), n_folds=len(tags),
                n_tests=(np.bincount(D['n_tests'].astype(int)).tolist() if 'n_tests' in D else None),
                test_r=D['test_r'])
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    k = K[(K.outcome == 'smt_true') & (K.fold == 'pooled')].set_index('component').r2
    s = sl[(sl.outcome == 'smt_true') & (sl.fold == 'pooled')].set_index('adjust').beta
    print(f"{key}: {meta['n_edges']} edges, {meta['n_regions']} regions; R2 variability {k['variability total']:.3f} "
          f"(unique {k['unique variability']:.3f}), all {k['total R2']:.3f}; slope raw {s['raw']:.3f} | strength {s['strength']:.3f} "
          f"; rho(err, var) {S.rho[1]:.2f} p_spin {S.p_spin[1]:.3f}", flush=True)


def main(a):
    global SA_SOURCE
    SA_SOURCE = a.sa_axis
    import h1_variability as h1
    spin_idx = h1.spins()
    for target, kind, scope, view in itertools.product(a.targets, a.kinds, a.scopes, a.views):
        run_bundle(target, kind, scope, view, a, spin_idx)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--targets', nargs='+', default=['FC'], help='SC retired 2026-11-25 (bundles kept)')
    p.add_argument('--kinds', nargs='+', default=list(KINDS), choices=list(KINDS))
    p.add_argument('--scopes', nargs='+', default=list(SCOPES), choices=SCOPES)
    p.add_argument('--views', nargs='+', default=list(VIEWS), choices=VIEWS)
    p.add_argument('--boot', type=int, default=500)
    p.add_argument('--n-comm', type=int, default=200, help='bootstrap replicates for commonality (16 fits each)')
    p.add_argument('--force', action='store_true')
    p.add_argument('--only', nargs='+', choices=('sa', 'fits', 'regional'), help='add / refresh analyses in existing bundles: regional (regional_curves), sa (sa_grid, sa_profile, sa_edge_types), fits (fits, fit_bands) in existing bundles (no full recompute)')
    p.add_argument('--sa-axis', default='sydnor', choices=('sydnor', 'g1'),
                   help='S-A axis: sydnor (Sydnor 2021 rank; bundles <key>/) or g1 (original FC G1; bundles <key>_g1/)')
    main(p.parse_args())
