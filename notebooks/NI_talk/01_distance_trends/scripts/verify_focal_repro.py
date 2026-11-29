"""Ch1 check: sim/null.compute_focal_exponential_decay reproduces the stored OHBM FC focal-decay target.

Recreates the OHBM procedure (notebooks/OHBM/ohbm_distance_analyze.ipynb, cells 12 and 17): S456 HCP FC,
x-coordinates folded to one hemisphere (-|x|), per-region unbinned exp fit, symmetrised prediction. Compares it with
data/HCP1200/HCP1200_S456_FC_focal_exp_decay.csv and writes tables/focal_repro_check.csv.

  python notebooks/NI_talk/01_distance_trends/scripts/verify_focal_repro.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402

from _shared import paths  # noqa: E402
from _shared import data as sd  # noqa: E402
from _shared import decay  # noqa: E402  (imports sim.null)
from sim.null import compute_focal_exponential_decay, focal_decay_matrix  # noqa: E402

TOL = 1e-3  # optimizer-level noise; observed max |diff| ~1e-4, mean ~1e-7

coords = sd.load_coords(parcellation='S456', omit_subcortical=False)
coords[:, 0] = -np.abs(coords[:, 0])
D = cdist(coords, coords)
FC = sd.load_hcp('FC')
params, failed = compute_focal_exponential_decay(D, FC)  # defaults = OHBM p0 / bounds
pred = focal_decay_matrix(D, params)
stored = pd.read_csv(paths.REPO_ROOT / 'data/HCP1200/HCP1200_S456_FC_focal_exp_decay.csv', header=None).to_numpy()

ok = ~failed
okk = ok[:, None] & ok[None, :]
diff = np.abs(pred - stored)[okk]
res = dict(n_regions=len(FC), n_failed=int(failed.sum()), max_abs_diff=float(diff.max()),
           mean_abs_diff=float(diff.mean()), pearson_r=float(np.corrcoef(pred[okk], stored[okk])[0, 1]),
           tol=TOL, passed=bool(diff.max() < TOL))
print(res)
pd.DataFrame([res]).to_csv(paths.chapter_dir(1) / 'tables/focal_repro_check.csv', index=False, float_format='%.3g')
sys.exit(0 if res['passed'] else 1)
