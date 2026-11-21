"""Build the HCP-YA QSIRecon SC population target + individual SC for target augmentation (S456).

Source: per-subject QSIRecon connectivity (MRtrix probabilistic tractography, SIFT2), the files Conn2Conn reads:
  GeneEx2Conn_data/HCP1200/HCP1200_DTI/qsirecon/sub-*/anat/sub-*_space-T1w_connectivity.mat
  key atlas_4S456Parcels_<metric>_connectivity; region order = atlas-4S456Parcels (checked label by label against
  data/atlases/atlas-4S456Parcels_dseg_reformatted.csv).
Per subject: log1p(<metric>) (Conn2Conn convention, sc_apply_log1p). Writes to
  GeneEx2Conn_data/HCP1200/HCP1200_DTI/npy_qsirecon/S456/<metric>/:
    population_mean.npy        456 x 456 mean over subjects of log1p(<metric>)  -> load_connectome(measure='SC_QSI')
    consensus_frac.npy         456 x 456 fraction of subjects with the edge > 0  (edge 'exists' at >= 0.5; Ch5 AUROC)
    connectomes_upper.npy      subjects x n(n-1)/2 float32 log1p values, upper triangle (np.triu_indices(456, 1))
    masks.npy, subject_ids.npy, upper_triangle_index_map.npy   same format as the FC npy dirs (RegionPairDataset)
    README.md                  provenance
Two target variants (load_connectome measures): SC_QSI = sift_radius2_count (SIFT2-weighted streamline count; default)
and SC_QSI_INVVOL = sift_invnodevol_radius2_count (also / node volume; Conn2Conn's S456 default). Same definition for
both; the volume-normalized one is strongly skewed after log1p (median 0.2% of max, skew 5.6; NI talk Ch5). Build each
with --metric. --scale median writes a third variant, <metric>_medlog/ (SC_QSI_INVVOL_MEDLOG): per-subject
log1p(w / c) with c = the median positive weight, a genuinely compressed log space for the tiny volume-normalised weights.

  python data/build_hcp_sc_qsirecon.py [--metric sift_radius2_count] [--parc 4S456Parcels]   (CPU, ~5 min)
"""
import argparse
import glob
import os
import subprocess
from datetime import date

import numpy as np
import pandas as pd
from scipy.io import loadmat

DATA = '/scratch/asr655/neuroinformatics/GeneEx2Conn_data/HCP1200/HCP1200_DTI'
ATLAS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'atlases', 'atlas-4S456Parcels_dseg_reformatted.csv')


def _make_dirs(path):
    """makedirs + chmod 755 on every level it creates. HCP1200_DTI carries an NFSv4 ACL whose only inheritable entry is
    a collaborator's, so new folders and files would otherwise get mode 000 for the owner, group and everyone."""
    missing = []
    while not os.path.isdir(path):
        missing.append(path)
        path = os.path.dirname(path)
    for d in reversed(missing):
        os.makedirs(d, exist_ok=True)
        os.chmod(d, 0o755)


def main(metric, parc, scale='none'):
    files = sorted(glob.glob(f'{DATA}/qsirecon/sub-*/anat/sub-*_space-T1w_connectivity.mat'))
    key = f'atlas_{parc}_{metric}_connectivity'
    first = loadmat(files[0])
    labels = [str(np.ravel(x)[0]).strip() for x in np.ravel(first[f'atlas_{parc}_region_labels'])]
    n = len(labels)
    if parc == '4S456Parcels':
        atlas = pd.read_csv(ATLAS)['label'].astype(str).tolist()
        assert labels == atlas, 'QSIRecon region order differs from the GeneEx2Conn S456 atlas'
    iu = np.triu_indices(n, 1)
    ids, rows, skipped = [], [], []
    for f in files:
        sid = os.path.basename(f).split('_')[0].replace('sub-', '')
        m = loadmat(f)
        if key not in m:
            skipped.append(sid)
            continue
        W = np.asarray(m[key], dtype=float)
        assert W.shape == (n, n) and np.all(np.isfinite(W)) and W.min() >= 0, f'bad matrix for {sid}'
        rows.append((W[iu] if scale == 'median' else np.log1p(W[iu])).astype(np.float32))
        ids.append(sid)
    U = np.stack(rows)
    c = None
    if scale == 'median':  # log1p(w / c), c = median positive weight over all subjects and edges
        c = float(np.median(U[U > 0]))
        np.log1p(U / np.float32(c), out=U)
    mean_u, frac_u = U.mean(0, dtype=np.float64), (U > 0).mean(0)
    mean, frac = np.zeros((n, n)), np.zeros((n, n))
    mean[iu], frac[iu] = mean_u, frac_u
    mean, frac = mean + mean.T, frac + frac.T

    out = f'{DATA}/npy_qsirecon/{parc.replace("4S", "S").replace("Parcels", "")}/{metric}' + ('_medlog' if scale == 'median' else '')
    _make_dirs(out)
    np.save(f'{out}/population_mean.npy', mean)
    np.save(f'{out}/consensus_frac.npy', frac)
    np.save(f'{out}/connectomes_upper.npy', U)
    np.save(f'{out}/masks.npy', np.ones(U.shape, dtype=bool))
    np.save(f'{out}/subject_ids.npy', np.array(ids))
    np.save(f'{out}/upper_triangle_index_map.npy', {(int(i), int(j)): k for k, (i, j) in enumerate(zip(*iu))})
    sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=os.path.dirname(os.path.abspath(__file__)),
                         capture_output=True, text=True).stdout.strip()
    with open(f'{out}/README.md', 'w') as fh:
        fh.write(f"""# HCP-YA QSIRecon SC, {parc}, {metric}

Built {date.today()} by `data/build_hcp_sc_qsirecon.py` (GeneEx2Conn git {sha}) from
`{DATA}/qsirecon/sub-*/anat/sub-*_space-T1w_connectivity.mat`, key `{key}`.
{len(ids)} subjects ({len(skipped)} without the key skipped: {skipped[:10]}).
Region order = QSIRecon atlas order{' = data/atlases/atlas-4S456Parcels_dseg_reformatted.csv (asserted label by label)' if parc == '4S456Parcels' else ''}.

| file | content |
|------|---------|
| population_mean.npy | {n} x {n}, mean over subjects of log1p({metric}); diagonal 0. `load_connectome(measure='SC_QSI')` divides by its max |
| consensus_frac.npy | {n} x {n}, fraction of subjects with the edge > 0 (edge exists at >= 0.5: {np.mean(frac_u >= 0.5):.3f} of edges) |
| connectomes_upper.npy | {U.shape[0]} x {U.shape[1]} float32 log1p values, upper triangle `np.triu_indices({n}, 1)` (target augmentation) |
| masks.npy | all True (no missing edges) |
| subject_ids.npy | HCP subject ids, row order of connectomes_upper |
| upper_triangle_index_map.npy | dict (i, j) -> column, i < j |

Population mean: density {np.mean(mean_u > 0):.3f}, max {mean_u.max():.3f}, median {np.median(mean_u):.3f}.
Per-subject transform: {'log1p(w / c), c = median positive weight over all subjects and edges = %.4g (--scale median)' % c if c else 'log1p(w)'}.
Same values as Conn2Conn's per-subject log1p upper triangles for the same metric (checked for sift_invnodevol on sub-100206).
""")
    for f in os.listdir(out):  # see _make_dirs: restore owner/group/other permissions on the new files
        os.chmod(f'{out}/{f}', 0o644)
    print(f'{len(ids)} subjects -> {out}; consensus>=0.5 density {np.mean(frac_u >= 0.5):.3f}; '
          f'mean max {mean_u.max():.3f} median {np.median(mean_u):.3f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--metric', default='sift_radius2_count')
    ap.add_argument('--parc', default='4S456Parcels')
    ap.add_argument('--scale', default='none', choices=['none', 'median'],
                    help="'median': per-subject log1p(w / c), c = median positive weight (writes <metric>_medlog/)")
    a = ap.parse_args()
    main(a.metric, a.parc, a.scale)
