"""Distance-decay fits on shared bins. Wraps the sim/null.py fits (global exp / poly3, focal exp).

Forms:
- 'exp':     exp_decay, SA_inf + (1 - SA_inf) exp(-d / SA_lambda); value 1 at d = 0 (correlations: FC, CGE).
- 'exp_amp': exp_decay_amp, SA_inf + SA_amp exp(-d / SA_lambda); free amplitude (SC).
- 'poly3':   cubic polynomial (standard-basis coefficients c0..c3).
All global fits are least squares on bin means; focal fits use each region's unbinned edges (as the OHBM targets).
"""
import numpy as np
from numpy.polynomial import polynomial as P
from scipy import stats
from scipy.optimize import curve_fit

from _shared import paths

paths.enter_repo()
from sim.null import (exp_decay, exp_decay_amp, compute_exponential_distance_decay,  # noqa: E402
                      compute_distance_decay_poly3, compute_focal_exponential_decay)

BIN_MM = 2.5
FORMS = {
    'exp': dict(func=exp_decay, names=('SA_inf', 'SA_lambda'),
                p0_global=(0, 10), p0_focal=(-0.2, 15), bounds=([-1, 0], [1, 100])),
    'exp_amp': dict(func=exp_decay_amp, names=('SA_inf', 'SA_lambda', 'SA_amp'),
                    p0_global=(0.2, 20, 0.5), p0_focal=(0.2, 20, 0.5), bounds=([-1, 0.1, 0], [1, 200, 5])),
}


def bin_tag(bin_mm):
    """Folder name for a bin width: 'bin_2.5mm', 'bin_5mm'."""
    return f'bin_{bin_mm:g}mm'


def out_dirs(chapter_dir, bin_mm):
    """(cache, tables) dirs for a bin width. The default BIN_MM keeps the top-level cache/ and tables/."""
    if bin_mm == BIN_MM:
        return chapter_dir / 'cache', chapter_dir / 'tables'
    return chapter_dir / 'cache' / bin_tag(bin_mm), chapter_dir / 'tables' / bin_tag(bin_mm)


def shared_bins(dist_vec, bin_mm=BIN_MM, pct=99):
    """Bin edges from 0 to the pct-th percentile distance (rounded up to a whole bin)."""
    top = np.ceil(np.percentile(dist_vec, pct) / bin_mm) * bin_mm
    return np.arange(0, top + bin_mm / 2, bin_mm)


def binned_stats(d, y, edges):
    """Per-bin centers, mean, SD and edge count (empty bins: NaN mean/SD, n = 0)."""
    mean, _, _ = stats.binned_statistic(d, y, 'mean', bins=edges)
    sd, _, _ = stats.binned_statistic(d, y, 'std', bins=edges)
    n, _ = np.histogram(d, bins=edges)
    return dict(centers=(edges[:-1] + edges[1:]) / 2, mean=mean, sd=sd, n=n)


def predict(form, params, x):
    if form == 'poly3':
        return P.polyval(x, params)
    return FORMS[form]['func'](x, *params)


def _r2(y, yhat):
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - np.mean(y)) ** 2)


def fit_global(d, y, edges, form, p0=None, bounds=None, on='bins'):
    """Fit one form to the bin means of (d, y) within the bin range.

    on='edges' (opt-in, 'exp_amp' only) fits every edge instead of the bin means: nonlinear least squares on all
    pairs, as Fulcher & Fornito 2016 / Fulcher 2021 do (their 'exp': A exp(-d n) + B). Bin means weight sparse
    long-distance bins as much as dense ones; the edge fit is dominated by the dense middle range.

    p0: optional start values for 'exp_amp' (default FORMS p0_global, set for human mm scales; the mouse brain
    needs lambda ~ 1 mm); bounds: optional ([lo...], [hi...]) for 'exp_amp'. 'exp' and 'poly3' use the sim/null.py
    fits unchanged.

    Returns dict(params, names, r2_edges, r2_bins, n_edges, n_bins).
    """
    inr = (d >= edges[0]) & (d <= edges[-1])
    d, y = d[inr], y[inr]
    b = binned_stats(d, y, edges)
    ok = b['n'] > 0
    if on == 'edges' and form != 'exp_amp':
        raise ValueError("on='edges' is implemented for 'exp_amp' only")
    if form == 'exp':
        lam, inf = compute_exponential_distance_decay(d, y, bin_edges=edges)
        params, names = np.array([inf, lam]), FORMS['exp']['names']
    elif form == 'poly3':
        params, names = compute_distance_decay_poly3(d, y, bin_edges=edges), ('c0', 'c1', 'c2', 'c3')
    else:
        f = FORMS[form]
        if on not in ('bins', 'edges'):
            raise ValueError(f"on must be 'bins' or 'edges', got {on!r}")
        xs, ys = (b['centers'][ok], b['mean'][ok]) if on == 'bins' else (d, y)
        params, _ = curve_fit(f['func'], xs, ys,
                              p0=f['p0_global'] if p0 is None else p0, bounds=f['bounds'] if bounds is None else bounds, maxfev=5000)
        names = f['names']
    return dict(params=np.asarray(params), names=names,
                r2_edges=_r2(y, predict(form, params, d)),
                r2_bins=_r2(b['mean'][ok], predict(form, params, b['centers'][ok])),
                n_edges=len(d), n_bins=int(ok.sum()))


def fit_focal(D, M, edge_mask, form):
    """Per-region fits of `form` (see compute_focal_exponential_decay). Returns (params, failed, at_bound)."""
    f = FORMS[form]
    params, failed = compute_focal_exponential_decay(D, M, edge_mask=edge_mask, func=f['func'],
                                                     p0=f['p0_focal'], bounds=f['bounds'])
    lo, hi = (np.array(b, dtype=float) for b in f['bounds'])
    with np.errstate(invalid='ignore'):
        at_bound = (np.isclose(params, lo, atol=1e-3) | np.isclose(params, hi, rtol=1e-3)).any(axis=1)
    return params, failed, at_bound & ~failed
