"""Recover the exact sphere rotation behind each stored spin null (no change to the spins file).

data/enigma/10000_null_spins.csv was made by the archive sim/null.generate_null_spins(n_rotations=10000, seed=42):
netneurotools gen_spinsamples(method='vasa') on Schaefer-400 (7-net) centroids on the fsaverage sphere. Only the parcel
reassignments were stored, and the rows are saved sorted by mean_error_rank. The rotations come from one seed-42 random
stream (one draw per spin; right hemisphere = left reflected across the Y-Z plane), so for each requested row we:
  1. estimate its left rotation by orthogonal Procrustes on the reassignment,
  2. take the nearest regenerated rotations as candidates,
  3. re-run the Vasa assignment and keep the candidate that reproduces the stored spin exactly in both hemispheres.

  cache/sphere/schaefer400_fsaverage_sphere_centroids.npz   centroids (400, 3), hemi (built once, needs netneurotools)
  cache/sphere/spins.npz   rows, gen_index, R_l (n, 3, 3), perm (n, 400), mean_error_rank, sa_error, poly_error,
                           cost, seed (training seed using that row, -1 if none)

Seeds 1-9, 42 train on rows 0-8, 9 (data_load.seed_to_index). Pure numpy/scipy: runs in main_env or vformer_env.
Run from the repo root:  python notebooks/NI_talk/01_distance_trends/scripts/spin_geometry.py [--rows 0 1 ... 9999]
"""
import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import distance_matrix

CH = Path(__file__).resolve().parents[1]
SPH = CH / 'cache' / 'sphere'
SPINS = CH.parents[2] / 'data' / 'enigma' / '10000_null_spins.csv'
SEED_ROW = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 42: 9}
F = np.diag([-1., 1., 1.])


def gen_rotations(n, seed=42):
    """netneurotools.stats._gen_rotation, drawn n times from one RandomState (left-hemisphere rotations)."""
    rs = np.random.RandomState(seed)
    out = np.empty((n, 3, 3))
    for k in range(n):
        q, r = np.linalg.qr(rs.normal(size=(3, 3)))
        q = q @ np.diag(np.sign(np.diag(r)))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        out[k] = q
    return out


def vasa(c, R):
    """Vasa et al. 2018 assignment (netneurotools order): col[i] = parcel whose rotated centroid replaces parcel i."""
    d = distance_matrix(c, c @ R)
    col = np.zeros(len(c), int)
    for _ in range(len(d)):
        r = d.min(1).argmax()
        col[r] = d[r].argmin()
        d[r] = -np.inf
        d[:, col[r]] = np.inf
    return col


def procrustes(A, B):
    U, _, Vt = np.linalg.svd(A.T @ B)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ D @ Vt


def main(a):
    z = np.load(SPH / 'schaefer400_fsaverage_sphere_centroids.npz')
    X, hemi = z['coords'], z['hemi']
    cL, cR = X[hemi == 0], X[hemi == 1]
    S = pd.read_csv(SPINS, usecols=['cortical_spins', 'mean_error_rank', 'standardized_SA_error',
                                    'standardized_poly_error', 'total_cost'])
    rows = sorted(set(a.rows))
    Rall = gen_rotations(len(S))
    out = dict(rows=[], gen_index=[], R_l=[], perm=[])
    for row in rows:
        p = np.array(ast.literal_eval(S.cortical_spins[row]))
        Rp = procrustes(cL[p[:200]], cL)
        hit = None
        for k in np.argsort(np.linalg.norm(Rall - Rp, axis=(1, 2)))[:50]:
            if (vasa(cL, Rall[k]) == p[:200]).all() and (vasa(cR, F @ Rall[k] @ F) == p[200:] - 200).all():
                hit = k
                break
        if hit is None:
            raise RuntimeError(f'row {row}: no regenerated rotation reproduces the stored spin')
        out['rows'].append(row)
        out['gen_index'].append(hit)
        out['R_l'].append(Rall[hit])
        out['perm'].append(p)
    rows = np.array(out['rows'])
    seed_of = {r: s for s, r in SEED_ROW.items()}
    np.savez(SPH / 'spins.npz', rows=rows, gen_index=np.array(out['gen_index']), R_l=np.stack(out['R_l']),
             perm=np.stack(out['perm']), mean_error_rank=S.mean_error_rank.to_numpy()[rows],
             sa_error=S.standardized_SA_error.to_numpy()[rows], poly_error=S.standardized_poly_error.to_numpy()[rows],
             cost=S.total_cost.to_numpy()[rows], seed=np.array([seed_of.get(r, -1) for r in rows]))
    ang = [np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))) for R in out['R_l']]
    for r, g, t in zip(rows, out['gen_index'], ang):
        print(f'row {r:5d}  gen {g:5d}  angle {t:5.1f} deg  seed {seed_of.get(r, "-")}')
    print('exact match for all', len(rows), 'rows ->', SPH / 'spins.npz')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rows', type=int, nargs='+', default=list(range(10)) + [100, 1000, 5000, 9999])
    main(ap.parse_args())
