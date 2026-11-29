"""Ch6: dense representations of the within-mouse SC target (the mouse analogue of Ch5 build_sc_reps.py).

Regions: the 211 Oh regions of the benchmark (SUBd / SUBv dropped: no CCFv3 voxels, so no centroid).
Base: the Ch6 within-mouse target, directed (rows = source): W = Oh normalized connection strength kept where p < 0.05,
scaled log W = log10(W / 1e-4) / log10(W_max / 1e-4), 0 = no edge (mouse_data.sc_scaled).
Representations (data/sc_transforms.py, as Ch5; directed-ready): out-profile cosine, 2-hop and 3-hop
strength-normalised walks, weighted communicability (beta 0.5, D5.2 / D6.8).
Stats per rep: density, positive-edge median and skew, Pearson / Spearman with distance (all directed pairs) and with
mouse CGE (SRS). The cross-species target forms (median-log, volume-normalised, symmetrised) live in Ch7
(07_cross_species/scripts/prep_sc_forms_xspecies.py, D7.7).
Writes cache/sc_reps_mouse.npz and tables/sc_reps_mouse_stats.csv.

  python notebooks/NI_talk/06_mouse_prediction/scripts/prep_sc_reps_mouse.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import mouse_data as md  # noqa: E402
from _shared import paths  # noqa: E402

paths.enter_repo()
from data import sc_transforms as st  # noqa: E402

CH = paths.chapter_dir(6)
BETA = 0.5


def main():
    d = md.load(verbose=False)
    R = d['regions']
    keep = np.flatnonzero(R.n_voxels_ccf.to_numpy() > 0)
    ix = np.ix_(keep, keep)
    M6 = dict(np.load(CH / 'cache/mouse_matrices.npz'))
    W = md.sc(d, 'p05')
    base = md.sc_scaled(W, float(M6['w_min']))[ix]
    reps = {'cos': st.profile_cosine(base, profile='out'), 'hop2': st.n_hop(base, 2), 'hop3': st.n_hop(base, 3),
            f'comm_b{BETA:g}': st.communicability(base, beta=BETA)}

    D = d['dist_ipsi_mm'][ix]
    cge = M6['CGE_srs'][ix]
    off = ~np.eye(len(keep), dtype=bool)
    rows = []
    for k, M in {'W_scaled': base, **reps}.items():
        v = M[off]
        pos = v[v > 0]
        rows.append(dict(rep=k, frac_pos=float((v > 0).mean()), median_pos=float(np.median(pos)),
                         skew_pos=float(stats.skew(pos)), pearson_dist=stats.pearsonr(v, D[off])[0],
                         spearman_dist=stats.spearmanr(v, D[off])[0], pearson_cge=stats.pearsonr(v, cge[off])[0],
                         spearman_cge=stats.spearmanr(v, cge[off])[0]))
    tab = pd.DataFrame(rows)
    tab.to_csv(CH / 'tables/sc_reps_mouse_stats.csv', index=False, float_format='%.4f')
    np.savez_compressed(CH / 'cache/sc_reps_mouse.npz', W_scaled=base, **reps, exist=W[ix] > 0, dist=D,
                        division=R.major_region.to_numpy()[keep].astype('U'), acronym=R.acronym.to_numpy()[keep].astype('U'),
                        beta=BETA)
    print(tab.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
