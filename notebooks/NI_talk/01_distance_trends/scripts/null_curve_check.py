"""Which curve setting tracks the spin ranking? CGE space x bin width x bin range (reads null_curves.py caches only).

The ranking (data/enigma/10000_null_spins.csv) used raw CGE, 5 mm bins from 0 to the maximum distance. For each cached
cell this recomputes the selection errors (z across the 10k nulls, L1 to the true brain; exp = lambda + SA_inf,
cubic = 4 coefficients) and reports:
  rho_exp / rho_cubic / rho_combined   Spearman with the stored raw errors (what the ranking used)
  rho_allpc                            Spearman with the stored all-PC errors (combined)
  sel_median / sel_worst               percentile of the 10 selected nulls on this cell's combined error (top x %)
  mae_sel_median                       the same for the direct curve distance (mean |null - true| over bin means)
  n_bins, tail_edges                   bins, and edges in the bins beyond 145 mm (the high-leverage tail for cubic fits)

  tables/null_curve_space_check.csv, figures/slide/curves/checks/space_grid.png
Run from the repo root in main_env (seconds):  python notebooks/NI_talk/01_distance_trends/scripts/null_curve_check.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from _shared import paths  # noqa: E402
from _shared.style import use_style  # noqa: E402

CH = paths.chapter_dir(1)
SPINS = paths.REPO_ROOT / 'data/enigma/10000_null_spins.csv'
SPACES = {'raw': 'raw genes', 'full': 'all PCs', 'pca95': '95 % PCs'}
COLS = [(2.5, False), (2.5, True), (5.0, False), (5.0, True)]  # (bin mm, archive range)


def cache(space, bin_mm, archive):
    tag = ('' if space == 'pca95' else f'_{space}') + ('' if bin_mm == 2.5 else f'_bin{bin_mm:g}mm') \
        + ('_archivebins' if archive else '')
    return CH / 'cache' / f'null_curves{tag}.npz'


def errors(Z):
    P = np.c_[Z['null_exp'][:, ::-1], Z['null_poly']]
    Pt = np.r_[Z['true_exp'][::-1], Z['true_poly']]
    mu, sd = P.mean(0), P.std(0, ddof=1)
    r = np.abs((P - mu) / sd - (Pt - mu) / sd)
    return r[:, :2].sum(1), r[:, 2:].sum(1)


def pct(v, idx):
    return v.argsort().argsort()[idx] / len(v) * 100


def main():
    use_style('slides')
    S = pd.read_csv(SPINS, usecols=['standardized_SA_error', 'standardized_poly_error', 'standardized_SA_PCA_error',
                                    'standardized_poly_PCA_error'])
    raw_e, raw_c = S.standardized_SA_error.to_numpy(), S.standardized_poly_error.to_numpy()
    allpc = (S.standardized_SA_PCA_error + S.standardized_poly_PCA_error).to_numpy()
    sel = np.arange(10)
    rows = []
    for space in SPACES:
        for bin_mm, arch in COLS:
            f = cache(space, bin_mm, arch)
            if not f.exists():
                print('missing', f.name)
                continue
            Z = np.load(f)
            e, c = errors(Z)
            mae = np.nanmean(np.abs(Z['null_mean'] - Z['true_mean']), axis=1)
            tail = int(Z['n'][Z['centers'] > 145].sum())
            rows.append(dict(space=space, bin_mm=bin_mm, range='max' if arch else 'p99', n_bins=len(Z['centers']),
                             tail_edges=tail, true_lambda=Z['true_exp'][1],
                             rho_exp=spearmanr(raw_e, e)[0], rho_cubic=spearmanr(raw_c, c)[0],
                             rho_combined=spearmanr(raw_e + raw_c, e + c)[0], rho_allpc=spearmanr(allpc, e + c)[0],
                             sel_median=np.median(pct(e + c, sel)), sel_worst=pct(e + c, sel).max(),
                             mae_sel_median=np.median(pct(mae, sel))))
    T = pd.DataFrame(rows)
    out = CH / 'tables' / 'null_curve_space_check.csv'
    T.round(3).to_csv(out, index=False)
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(T.round(3).to_string(index=False))
    print('wrote', out)
    # heatmap: combined rho with the stored ranking errors
    M = np.full((len(SPACES), len(COLS)), np.nan)
    for _, r in T.iterrows():
        M[list(SPACES).index(r.space), COLS.index((r.bin_mm, r['range'] == 'max'))] = r.rho_combined
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.imshow(M, cmap='Greens', vmin=0, vmax=1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=17,
                        color='white' if M[i, j] > 0.6 else '#222222')
    ax.set_xticks(range(len(COLS)), [f'{b:g} mm\n{"0–max" if a else "0–p99"}' for b, a in COLS], fontsize=15)
    ax.set_yticks(range(len(SPACES)), list(SPACES.values()), fontsize=15)
    ax.tick_params(length=0)
    [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title('ρ with the ranking\'s curve-fit error', fontsize=17)
    d = CH / 'figures' / 'slide' / 'curves' / 'checks'
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / 'space_grid.png', dpi=300, bbox_inches='tight', facecolor='white')
    print('wrote', d / 'space_grid.png')


if __name__ == '__main__':
    main()
