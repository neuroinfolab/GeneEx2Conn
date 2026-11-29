"""Ch7: mouse SC target forms for cross-species work (moved from Ch6; D7.7).

Regions: the 211 Oh regions of the Ch6 benchmark (SUBd / SUBv dropped: no CCFv3 voxels, so no volume or centroid).
Forms (W = Oh normalized connection strength kept where p < 0.05; directed forms have rows = source):
  W_scaled        Ch6 within-mouse target (unchanged): log10(W / 1e-4) / log10(W_max / 1e-4), 0 = no edge
  W_medlog        log1p(W / c) / max, c = median positive W: the human SC_QSI_INVVOL_MEDLOG recipe (D5.4) on W
  NCD_medlog      NCD = W / target-region volume (Fulcher's normalized connection density, the analogue of the human
                  / node volume), then log1p(NCD / c) / max, c = median positive NCD
  NCD_medlog_sym  cross-species target: NCD symmetrised as (NCD + NCD^T) / 2 (edge in either direction; one-way edges
                  keep half their weight), then the same median-log with c = median positive symmetric NCD
  Volumes: CCFv3 voxel counts of each structure and its descendants (n_voxels_ccf, both hemispheres) / 2 x
  (0.025 mm)^3, i.e. one hemisphere in mm^3.
Stats per form: density, positive-edge median / q10 / q90 / skew, Pearson / Spearman with distance and mouse CGE (SRS).
Human reference: the SC_QSI_INVVOL median-log target (Ch5 cache) and its consensus-edge mask, for the overlays.
Writes cache/sc_forms_xspecies.npz and tables/sc_forms_xspecies_stats.csv.

  python notebooks/NI_talk/07_cross_species/scripts/prep_sc_forms_xspecies.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '06_mouse_prediction/scripts'))  # Ch6 mouse data layer
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import mouse_data as md  # noqa: E402
from _shared import paths  # noqa: E402

CH, CH5, CH6 = paths.chapter_dir(7), paths.chapter_dir(5), paths.chapter_dir(6)
VOX_MM3 = 0.025 ** 3


def medlog(W):
    """log1p(W / c) / max, c = median positive weight; zeros stay 0 (D5.4 recipe)."""
    c = float(np.median(W[W > 0]))
    M = np.log1p(W / c)
    np.fill_diagonal(M, 0)
    return M / M.max(), c


def main():
    d = md.load(verbose=False)
    R = d['regions']
    keep = np.flatnonzero(R.n_voxels_ccf.to_numpy() > 0)
    ix = np.ix_(keep, keep)
    M6 = dict(np.load(CH6 / 'cache/mouse_matrices.npz'))
    W = md.sc(d, 'p05')[ix]
    vol = R.n_voxels_ccf.to_numpy()[keep] / 2 * VOX_MM3
    ncd = W / vol[None, :]  # divide by the target (column) region's volume
    forms = {'W_scaled': md.sc_scaled(md.sc(d, 'p05'), float(M6['w_min']))[ix]}
    forms['W_medlog'], c_w = medlog(W)
    forms['NCD_medlog'], c_ncd = medlog(ncd)
    forms['NCD_medlog_sym'], c_sym = medlog((ncd + ncd.T) / 2)

    D = d['dist_ipsi_mm'][ix]
    cge = M6['CGE_srs'][ix]
    off = ~np.eye(len(keep), dtype=bool)
    rows = []
    for k, M in forms.items():
        v = M[off]
        pos = v[v > 0]
        q10, q90 = np.quantile(pos, [0.1, 0.9])
        rows.append(dict(form=k, frac_pos=float((v > 0).mean()), median_pos=float(np.median(pos)), q10_pos=q10,
                         q90_pos=q90, skew_pos=float(stats.skew(pos)), pearson_dist=stats.pearsonr(v, D[off])[0],
                         spearman_dist=stats.spearmanr(v, D[off])[0], pearson_cge=stats.pearsonr(v, cge[off])[0],
                         spearman_cge=stats.spearmanr(v, cge[off])[0]))
    tab = pd.DataFrame(rows)

    H = np.load(CH5 / 'cache/sc_reps_S456.npz')
    h = H['SC_QSI_INVVOL_SC_med'].astype(float)
    hE = H['SC_QSI_INVVOL_exist'].astype(bool)
    hoff = ~np.eye(len(h), dtype=bool)
    hv, hEv = h[hoff], hE[hoff]
    hq = np.quantile(hv[hEv], [0.1, 0.9])
    tab = pd.concat([tab, pd.DataFrame([dict(form='human_SC_QSI_INVVOL_medlog_consensus', frac_pos=float(hEv.mean()),
                                             median_pos=float(np.median(hv[hEv])), q10_pos=hq[0], q90_pos=hq[1],
                                             skew_pos=float(stats.skew(hv[hEv])))])], ignore_index=True)
    tab.to_csv(CH / 'tables/sc_forms_xspecies_stats.csv', index=False, float_format='%.4f')
    np.savez_compressed(CH / 'cache/sc_forms_xspecies.npz', **forms, dist=D, vol_mm3=vol,
                        division=R.major_region.to_numpy()[keep].astype('U'), acronym=R.acronym.to_numpy()[keep].astype('U'),
                        c_w=c_w, c_ncd=c_ncd, c_sym=c_sym, human_med=hv, human_med_exist=hEv)
    print(f'211 regions; volumes {vol.min():.3f}-{vol.max():.1f} mm^3; c: W {c_w:.3g}, NCD {c_ncd:.3g}, NCD sym {c_sym:.3g}')
    print(tab.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
