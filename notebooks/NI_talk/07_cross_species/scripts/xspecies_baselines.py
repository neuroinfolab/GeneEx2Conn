"""Mouse-fit baselines for the cross-species FC test (D7.3), shared by eval_xspecies.py and plot_xspecies.py.

All are fit on the mouse test set itself (in-sample), so they are optimistic references:
  distance        exponential decay of FC on CCFv3 distance (_shared/decay.py 'exp', fit to bin means, 0.25 mm bins)
  CGE             FC ~ a + b CGE, CGE = Pearson r between mouse X rows (combZ)
  CGE + distance  FC ~ a + b CGE + c exp(-d / lambda_distance)
baseline_matrices(T) -> {name: 77 x 77 symmetric prediction (diagonal 0)}, distance fit params.
"""
import numpy as np

from _shared import decay

BIN_MM = 0.25


def baseline_matrices(T):
    Y, D = T['Y'].astype(float), T['D'].astype(float)
    n = len(Y)
    iu = np.triu_indices(n, 1)
    y, d = Y[iu], D[iu]
    fit = decay.fit_global(d, y, decay.shared_bins(d, bin_mm=BIN_MM, pct=99), 'exp')
    lam = fit['params'][1]
    cge = np.corrcoef(T['X_combZ'].astype(float))[iu]
    A = np.column_stack([np.ones_like(y), cge, np.exp(-d / lam)])
    preds = {'distance': decay.predict('exp', fit['params'], d),
             'CGE': np.polyval(np.polyfit(cge, y, 1), cge),
             'CGE + distance': A @ np.linalg.lstsq(A, y, rcond=None)[0]}
    out = {}
    for k, p in preds.items():
        M = np.zeros((n, n))
        M[iu] = p
        out[k] = M + M.T
    return out, fit['params']
