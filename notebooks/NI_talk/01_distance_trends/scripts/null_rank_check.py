"""Ch1 side analysis (read-only): do spin nulls that match the true CGE-distance curve in raw space also match in PCA space?

data/enigma/10000_null_spins.csv (sim/null.generate_null_spins) stores, for 10k spins, standardised curve errors in raw
CGE space and in PCA CGE space (exponential and cubic fits). Only the raw errors (plus spin cost) feed `mean_error_rank`;
this script ranks the stored PCA errors too and compares. Nothing in the null file or in the repo code is changed.

  python notebooks/NI_talk/01_distance_trends/scripts/null_rank_check.py   ->  tables/null_rank_check.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from _shared import paths  # noqa: E402

COLS = ['mean_error_rank', 'total_cost_rank', 'SA_error_rank', 'poly_error_rank',
        'standardized_SA_PCA_error', 'standardized_poly_PCA_error']
df = pd.read_csv(paths.REPO_ROOT / 'data/enigma/10000_null_spins.csv', usecols=COLS)
n = len(df)
df['SA_PCA_error_rank'] = df['standardized_SA_PCA_error'].rank()
df['poly_PCA_error_rank'] = df['standardized_poly_PCA_error'].rank()
df['curve_raw_rank'] = ((df.SA_error_rank + df.poly_error_rank) / 2).rank()
df['curve_pca_rank'] = ((df.SA_PCA_error_rank + df.poly_PCA_error_rank) / 2).rank()
df['mean_error_rank_pca'] = df[['total_cost_rank', 'SA_error_rank', 'poly_error_rank',
                                'SA_PCA_error_rank', 'poly_PCA_error_rank']].mean(axis=1)

rows = []
for a, b, lab in [('SA_error_rank', 'SA_PCA_error_rank', 'exponential error: raw vs PCA'),
                  ('poly_error_rank', 'poly_PCA_error_rank', 'cubic error: raw vs PCA'),
                  ('curve_raw_rank', 'curve_pca_rank', 'exp + cubic error: raw vs PCA'),
                  ('SA_error_rank', 'poly_error_rank', 'raw: exponential vs cubic'),
                  ('total_cost_rank', 'curve_raw_rank', 'spin cost vs raw curve error'),
                  ('mean_error_rank', 'mean_error_rank_pca', 'mean_error_rank vs + PCA terms')]:
    rows.append(dict(comparison=lab, stat='spearman_rho', value=spearmanr(df[a], df[b])[0]))
cr, cp = df.curve_raw_rank.rank(method='first'), df.curve_pca_rank.rank(method='first')
for k in [10, 100, 1000]:
    rows.append(dict(comparison=f'top-{k} overlap, curve error raw vs PCA', stat='fraction',
                     value=((cr <= k) & (cp <= k)).sum() / k))
top = df.nsmallest(100, 'mean_error_rank')
for q in [50, 90]:
    rows.append(dict(comparison=f'current top-100 nulls: PCA curve-error rank, {q}th pct', stat='percent_of_spins',
                     value=100 * np.percentile(top.curve_pca_rank, q) / n))
out = pd.DataFrame(rows)
out.to_csv(paths.chapter_dir(1) / 'tables/null_rank_check.csv', index=False, float_format='%.3f')
print(f'n spins = {n}\n' + out.to_string(index=False))
