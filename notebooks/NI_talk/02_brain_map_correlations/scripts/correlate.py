"""Ch2 step 2: edgewise Spearman correlations between modalities (reads cache/modalities_S400.npz only).

Method (Hansen 2023, code/01_show_networks.py: corr_spin and the SC scatter): Spearman rho over
upper-triangle edges (i < j); when SC is one of the pair, only edges with SC > 0.

Grids (y = reference modality, x = connectome):
  ours    x: our HCP-YA SC (log SC), FC       y: our AHBA CGE, receptor, laminar, metabolic, MEG   <- main result
  hansen  x: Hansen consensus SC_wei, FC      y: Hansen CGE,   receptor, laminar, metabolic, MEG   <- check
Cross-check: our SC / FC / CGE vs Hansen's versions of the same modality.

Writes tables/corr_grid.csv and tables/crosscheck_ours_vs_hansen.csv.

  python notebooks/NI_talk/02_brain_map_correlations/scripts/correlate.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from _shared import paths  # noqa: E402

CH = paths.chapter_dir(2)
Y_ROWS = ['CGE', 'receptor', 'laminar', 'metabolic', 'MEG']
GRIDS = {
    'ours': dict(x={'SC': 'SC', 'FC': 'FC'}, y={**{k: k for k in Y_ROWS}}),
    'hansen': dict(x={'SC': 'hansen_SC', 'FC': 'hansen_FC'}, y={**{k: k for k in Y_ROWS}, 'CGE': 'hansen_CGE'}),
}
SC_KEYS = {'SC', 'hansen_SC', 'hansen_SC_bin'}
CROSSCHECK = [('SC', 'hansen_SC'), ('FC', 'hansen_FC'), ('CGE_pca', 'hansen_CGE'), ('CGE_zscore', 'hansen_CGE'),
              ('CGE_raw', 'hansen_CGE')]


def edge_corr(mats, a, b):
    """Spearman rho over i<j edges, finite in both, SC > 0 where SC is involved. Returns (rho, n)."""
    iu = np.triu_indices(400, 1)
    x, y = mats[a][iu], mats[b][iu]
    keep = np.isfinite(x) & np.isfinite(y)
    for key, v in ((a, x), (b, y)):
        if key in SC_KEYS:
            keep &= v > 0
    rho, _ = spearmanr(x[keep], y[keep])
    return float(rho), int(keep.sum())


def main():
    (CH / 'tables').mkdir(exist_ok=True)
    mats = dict(np.load(CH / 'cache/modalities_S400.npz'))

    rows = []
    for grid, spec in GRIDS.items():
        for xl, xk in spec['x'].items():
            for yl, yk in spec['y'].items():
                rho, n = edge_corr(mats, xk, yk)
                rows.append(dict(grid=grid, x=xl, y=yl, x_key=xk, y_key=yk, rho=round(rho, 4), n_edges=n))
    grid = pd.DataFrame(rows)
    grid.to_csv(CH / 'tables/corr_grid.csv', index=False)

    iu = np.triu_indices(400, 1)
    checks = []
    for a, b in CROSSCHECK:
        rho, n = edge_corr(mats, a, b)
        row = dict(ours=a, hansen=b, rho=round(rho, 4), n_edges=n)
        if a == 'SC':  # also compare which edges exist
            ea, eb = mats['SC'][iu] > 0, mats['hansen_SC'][iu] > 0
            row.update(density_ours=round(float(ea.mean()), 4), density_hansen=round(float(eb.mean()), 4),
                       jaccard=round(float((ea & eb).sum() / (ea | eb).sum()), 4))
        checks.append(row)
    checks = pd.DataFrame(checks)
    checks.to_csv(CH / 'tables/crosscheck_ours_vs_hansen.csv', index=False)

    for g in GRIDS:
        print(f'\n[{g}] Spearman rho (n edges)')
        sub = grid[grid.grid == g]
        print(sub.pivot(index='y', columns='x', values='rho').loc[Y_ROWS, ['SC', 'FC']].to_string())
    print('\n[cross-check] ours vs Hansen\n' + checks.to_string(index=False))


if __name__ == '__main__':
    main()
