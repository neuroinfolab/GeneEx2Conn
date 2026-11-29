"""CGE-vs-distance curves for the true brain and all 10,000 spin nulls (CGE of the 95%-variance PCs, cortex + subcortex).

Spun brain row i takes region p[i], p = cortical spin ++ (subcortical spin + 400), exactly as data_load.load_transcriptome
(null_model='spin'). Spinning only permutes regions, so the spun CGE-PCA matrix is C[p][:, p] (PCA fit once on the true
456 regions, as the PCA-input models see it). Bins are the Ch1 shared 2.5 mm bins; fits match sim/null.py on bin means:
  exp:   SA_inf + (1 - SA_inf) exp(-d / SA_lambda), curve_fit p0 (0, 10), bounds ([-1, 0], [1, 100])
  poly3: Polynomial.fit(deg=3) in the standard basis

Selection metrics are copied from the spins file (computed on raw CGE): mean_error_rank (mean of the ranks of spin cost,
exp-fit error and cubic-fit error), the standardized errors and total cost. The same errors are recomputed here in
CGE-PCA space (z-score each parameter across the 10k nulls, L1 distance to the true brain's z) for comparison.

--space pca95 (default) | full (all PCs, as the stored *_PCA errors) | raw (raw genes, as the ranking); --bin-mm.
--space raw --bin-mm 5 --archive-bins should reproduce the spins file's stored errors (the ranking's own bins).
  cache/null_curves[_<space>][_bin<mm>mm].npz   edges, centers, n, true_{mean,sd,exp,poly}, null_{mean,exp,poly} (CSV row order),
                          csv metrics, pca_{sa,poly}_error, curve_mae (mean |null - true| over bin means)
Run from the repo root in main_env (CPU, ~1-2 min):
  python notebooks/NI_talk/01_distance_trends/scripts/null_curves.py [--space raw --bin-mm 5]
"""
import argparse
import ast
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numpy.polynomial import Polynomial  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from _shared import paths  # noqa: E402
from _shared import data as sd  # noqa: E402
from _shared import decay  # noqa: E402
from sim.null import exp_decay  # noqa: E402

CH = paths.chapter_dir(1)
SPINS = paths.REPO_ROOT / 'data/enigma/10000_null_spins.csv'


def fit(centers, mean):
    ok = np.isfinite(mean)
    e, _ = curve_fit(exp_decay, centers[ok], mean[ok], p0=[0, 10], bounds=([-1, 0], [1, 100]), maxfev=5000)
    return e, Polynomial.fit(centers[ok], mean[ok], deg=3).convert().coef


SPACES = {'pca95': '95var', 'full': 'full', 'raw': None}  # CGE of 95%-var PCs (models' input) | all PCs | raw genes


def out_path(space='pca95', bin_mm=decay.BIN_MM, archive=False):
    """cache/null_curves.npz for the default (pca95, 2.5 mm); otherwise cache/null_curves_<space>[_bin<mm>mm].npz."""
    tag = ('' if space == 'pca95' else f'_{space}') + ('' if bin_mm == decay.BIN_MM else f'_bin{bin_mm:g}mm') \
        + ('_archivebins' if archive else '')
    return CH / 'cache' / f'null_curves{tag}.npz'


def main(a):
    t0 = time.time()
    C = sd.load_cge('all', run_PCA=SPACES[a.space])
    D = sd.load_dist('all')
    iu = np.triu_indices(len(C), 1)
    edges = (np.arange(0, D[iu].max() + a.bin_mm, a.bin_mm) if a.archive_bins  # generate_null_spins' own bins
             else decay.shared_bins(D[iu], bin_mm=a.bin_mm))
    nb = len(edges) - 1
    b = np.digitize(D[iu], edges) - 1
    keep = (b >= 0) & (b < nb)
    I, J, b = iu[0][keep], iu[1][keep], b[keep]
    centers = (edges[:-1] + edges[1:]) / 2

    def binned(Cm):
        y = Cm[I, J]
        ok = np.isfinite(y)
        n = np.bincount(b[ok], minlength=nb)
        with np.errstate(invalid='ignore'):
            m = np.bincount(b[ok], y[ok], minlength=nb) / n
            s = np.sqrt(np.bincount(b[ok], y[ok] ** 2, minlength=nb) / n - m ** 2)
        return m, s, n

    tm, ts, tn = binned(C)
    te, tp = fit(centers, tm)
    print(f'true: lambda {te[1]:.1f} mm, SA_inf {te[0]:.3f}; load {time.time() - t0:.0f} s', flush=True)

    S = pd.read_csv(SPINS)
    N = len(S)
    nm = np.empty((N, nb), np.float32)
    ne, npl = np.empty((N, 2)), np.empty((N, 4))
    for i in range(N):
        p = np.r_[ast.literal_eval(S.cortical_spins[i]), np.asarray(ast.literal_eval(S.subcortical_spins[i])) + 400]
        m, _, _ = binned(C[np.ix_(p, p)])
        nm[i] = m
        ne[i], npl[i] = fit(centers, m)
        if i % 2000 == 0:
            print(f'spin {i} ({time.time() - t0:.0f} s)', flush=True)

    # this space's selection errors, same recipe as the archive generate_null_spins (z across nulls, L1 to true)
    P = np.c_[ne[:, ::-1], npl]  # (lambda, inf, a1..a4) to mirror the CSV column order
    Pt = np.r_[te[::-1], tp]
    mu, sdv = P.mean(0), P.std(0, ddof=1)
    res = np.abs((P - mu) / sdv - (Pt - mu) / sdv)
    pca_sa, pca_poly = res[:, :2].sum(1), res[:, 2:].sum(1)
    mae = np.nanmean(np.abs(nm - tm), axis=1)
    raw = (S.standardized_SA_error + S.standardized_poly_error).to_numpy()
    sp = lambda x, y: spearmanr(x, y)[0]  # noqa: E731
    print(f'[{a.space}, {a.bin_mm:g} mm] Spearman vs stored raw errors: exp {sp(S.standardized_SA_error, pca_sa):.3f}, '
          f'cubic {sp(S.standardized_poly_error, pca_poly):.3f}, combined {sp(raw, pca_sa + pca_poly):.3f}, '
          f'curve MAE {sp(raw, mae):.3f}; vs stored all-PC errors: combined '
          f'{sp(S.standardized_SA_PCA_error + S.standardized_poly_PCA_error, pca_sa + pca_poly):.3f}')
    sel = np.arange(10)
    for nm_, v in (('combined error', pca_sa + pca_poly), ('curve MAE', mae)):
        r = v.argsort().argsort()[sel] / len(v) * 100
        print(f'  selected 10 by {nm_} in this space: median top {np.median(r):.1f} %, worst top {r.max():.1f} %')
    out = out_path(a.space, a.bin_mm, a.archive_bins)
    np.savez_compressed(
        out, space=a.space, edges=edges, centers=centers, n=tn, true_mean=tm, true_sd=ts, true_exp=te,
        true_poly=tp, null_mean=nm, null_exp=ne, null_poly=npl, mean_error_rank=S.mean_error_rank.to_numpy(),
        sa_error=S.standardized_SA_error.to_numpy(), poly_error=S.standardized_poly_error.to_numpy(),
        total_cost=S.total_cost.to_numpy(), cost_rank=S.total_cost_rank.to_numpy(),
        sa_rank=S.SA_error_rank.to_numpy(), poly_rank=S.poly_error_rank.to_numpy(),
        pca_sa_error=pca_sa, pca_poly_error=pca_poly, curve_mae=mae)
    print('wrote', out, f'({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--space', choices=list(SPACES), default='pca95')
    ap.add_argument('--bin-mm', type=float, default=decay.BIN_MM)
    ap.add_argument('--archive-bins', action='store_true', help='bins 0..max distance (generate_null_spins), not 0..p99')
    main(ap.parse_args())
