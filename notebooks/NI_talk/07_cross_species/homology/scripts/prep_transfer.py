"""Ch7 homology, checkpoint 2a: cross-species SC transfer inputs and targets -> cache/transfer_inputs.npz (no fitting).

Rows (D7.8; user decision 2026-11-20: train the human side on the matched domain only):
  human  the matched-domain S456 parcels (xspecies_inputs.matched_rows: RH cortex / subcortex + cerebellum in a group
         present in both species), in homolog-group order
  mouse  all 213 Oh regions in Oh order; SUBd / SUBv have no CCFv3 volume or centroid, so their target rows/columns
         are NaN and coords are 0 (excluded pairs)
X (both species, same gene columns): Beauchamp centring with matched-domain reference statistics (D7.9), then one
  global scale per species (RMS over its matched rows = 1; paired_inputs(scale='global')), the closest change to the
  Beauchamp recipe that removes the human/mouse scale gap (per-gene SD human 0.78 vs mouse 0.30 before). Genes: the
  3,324 paired ortholog genes trimmed to 3,300 (a multiple of the SMT's 60-gene tokens) by dropping the 24 genes with
  the smallest min(human SD, mouse SD) over the matched rows; human refgenome order kept.
E_dm_human (2026-11-20): density-matched human existence = top q of human matched pairs by Y, q = mouse matched edge
  density (0.14); the cross-species existence label (two-part training with human as source; scoring of human targets
  alongside E_human).
Y (D7.7 cross-species form, both [0, 1], symmetric, diagonal 0):
  human  SC_QSI_INVVOL_MEDLOG population mean / max over all 456 parcels (D5.4), subset to the rows; existence
         E = consensus_frac >= 0.5 (as Ch5)
  mouse  NCD_medlog_sym on the 211 regions with volume (07_cross_species/cache/sc_forms_xspecies.npz); E = Y > 0
coords: human MNI centroids (mm), mouse CCFv3 right-hemisphere centroids (mm). Different spaces: not comparable
  across species (the trainer should zero them or use within-species relative coordinates for transfer).
D: Euclidean distance between those centroids (mm), within species.

  python notebooks/NI_talk/07_cross_species/homology/scripts/prep_transfer.py   (after prep_pairs.py)
"""
import json
import sys
from datetime import date
from pathlib import Path

HOM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOM.parents[1]))  # NI_talk
sys.path.insert(0, str(HOM.parents[1] / '06_mouse_prediction/scripts'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import mouse_data as md  # noqa: E402
import xspecies_inputs as xi  # noqa: E402
from _shared import data as sd  # noqa: E402  (chdirs to the repo root)

N_GENES = 3300
CONSENSUS = 0.5  # as 05_sc_prediction/scripts/build_sc_reps.py
HUMAN_SC = 'SC_QSI_INVVOL_MEDLOG'
CH7 = HOM.parent


def main():
    paths_ = __import__('_shared.paths', fromlist=['enter_repo'])
    paths_.enter_repo()
    from data.data_load import load_connectome, qsirecon_sc_dir
    tab = HOM / 'tables'
    hh, hm = pd.read_csv(tab / 'homology_human.csv'), pd.read_csv(tab / 'homology_mouse.csv')
    B = xi.paired_base()
    H_rows, M_rows = xi.matched_rows()
    Hx, Mx = xi.paired_inputs('beau', 'matched', 'matched', scale='global')
    Hx0, Mx0 = xi.paired_inputs('beau', 'matched', 'matched')  # unscaled, for the figure

    # ---- genes: drop the lowest-variance genes to a multiple of 60
    sd_h, sd_m = Hx[H_rows].std(0), Mx[M_rows].std(0)
    drop = np.sort(np.argsort(np.minimum(sd_h, sd_m))[:Hx.shape[1] - N_GENES])
    keep = np.setdiff1d(np.arange(Hx.shape[1]), drop)
    print(f'genes {Hx.shape[1]} -> {len(keep)} (dropped {", ".join(B["genes_h"][drop][:6])}, ...)')

    # ---- human: matched rows only
    Yh_full = load_connectome(parcellation='S456', dataset='HCP', measure=HUMAN_SC)
    cf = np.load(f'{qsirecon_sc_dir("S456", HUMAN_SC)}/consensus_frac.npy')
    ix = np.ix_(H_rows, H_rows)
    Yh, Eh = Yh_full[ix].astype(float), (cf[ix] >= CONSENSUS)
    np.fill_diagonal(Yh, 0)
    np.fill_diagonal(Eh, False)
    ch = sd.load_coords(parcellation='S456', omit_subcortical=False)[H_rows]
    hlab = hh.set_index('s456_index').loc[H_rows]
    # ---- mouse: all 213, target on the 211 with volume
    f = np.load(CH7 / 'cache/sc_forms_xspecies.npz')
    reg = md.load(verbose=False)['regions']
    pos = {a: i for i, a in enumerate(reg.acronym)}
    k211 = np.array([pos[a] for a in f['acronym']])
    Ym = np.full((213, 213), np.nan)
    Ym[np.ix_(k211, k211)] = f['NCD_medlog_sym']
    Ym[k211, k211] = 0  # diagonal 0 where there is a target; SUBd / SUBv rows stay all-NaN
    Em = np.where(np.isnan(Ym), False, Ym > 0)
    # density-matched human existence (cross-species label): the top q of human matched pairs by Y, q = the mouse matched
    # edge density. Human consensus >= 0.5 marks 85% of pairs, which says little and is not comparable with mouse.
    km = np.zeros(213, bool)
    km[M_rows] = True
    km &= ~np.isnan(Ym).all(1)
    q_dm = float((Ym[np.ix_(km, km)][np.triu_indices(km.sum(), 1)] > 0).mean())
    ih = np.triu_indices(len(Yh), 1)
    thr = np.quantile(Yh[ih], 1 - q_dm)
    Edm = Yh >= thr
    np.fill_diagonal(Edm, False)
    cm = reg[['ccf_x_R', 'ccf_y_R', 'ccf_z_R']].to_numpy(float)
    cm = cm / 1000 if np.nanmax(cm) > 100 else cm  # um -> mm
    cm = np.nan_to_num(cm)
    Dm = np.sqrt(((cm[:, None] - cm[None]) ** 2).sum(-1))
    Dm[np.isnan(Ym)] = np.nan
    Dh = np.sqrt(((ch[:, None] - ch[None]) ** 2).sum(-1))
    mg = hm.set_index('oh213_index').loc[np.arange(213)]

    out = dict(
        genes=B['genes_h'][keep], genes_mouse=B['genes_m'][keep],
        X_human=Hx[H_rows][:, keep].astype(np.float32), X_mouse=Mx[:, keep].astype(np.float32),
        Y_human=Yh.astype(np.float32), Y_mouse=Ym.astype(np.float32), E_human=Eh, E_mouse=Em, E_dm_human=Edm, q_dm=np.float32(q_dm),
        coords_human=ch.astype(np.float32), coords_mouse=cm.astype(np.float32),
        D_human=Dh.astype(np.float32), D_mouse=Dm.astype(np.float32),
        matched_human=np.arange(len(H_rows)), matched_mouse=np.sort(M_rows),
        group_human=hlab.group.astype(str).to_numpy().astype('U'),
        group_mouse=np.where(mg.matched, mg.group, '').astype('U'),
        names_human=hlab.label.astype(str).to_numpy().astype('U'), names_mouse=mg.acronym.to_numpy().astype('U'),
        division_mouse=mg.major_region.to_numpy().astype('U'), structure_human=hlab.structure.to_numpy().astype('U'),
        s456_index_human=np.asarray(H_rows),
        X0_human=Hx0[H_rows][:, keep].astype(np.float32), X0_mouse=Mx0[:, keep].astype(np.float32),
        target_human=np.array(f'{HUMAN_SC} (HCP-YA S456 population mean / max over 456); E = consensus_frac >= 0.5'),
        target_human_dm=np.array(f'E_dm_human: top {q_dm:.4f} of human matched pairs by Y (= mouse matched edge density); '
                                 'the cross-species existence label'),
        target_mouse=np.array('D7.7 NCD_medlog_sym (Oh 211 with volume; SUBd/SUBv NaN); E = Y > 0'),
        norm=np.array('beau (matched-domain reference) + global RMS scale per species (D7.9, checkpoint 2a)'))
    np.savez_compressed(HOM / 'cache/transfer_inputs.npz', **out)
    (HOM / 'cache/manifest_transfer.json').write_text(json.dumps(dict(
        date=str(date.today()), script='homology/scripts/prep_transfer.py', n_genes=len(keep),
        n_human=len(H_rows), n_mouse=213, n_mouse_matched=len(M_rows), keys=sorted(out)), indent=1))

    # ---- report
    iu = lambda n: np.triu_indices(n, 1)  # noqa: E731
    yh, ym = Yh[iu(len(Yh))], Ym[iu(213)]
    print(f'X: human {out["X_human"].shape} SD/gene {sd_h[keep].mean():.2f} (unscaled {Hx0[H_rows].std(0).mean():.2f}); '
          f'mouse {out["X_mouse"].shape} SD/gene {sd_m[keep].mean():.2f} (unscaled {Mx0[M_rows].std(0).mean():.2f})')
    print(f'Y human: {len(yh)} pairs, E {Eh[iu(len(Yh))].mean():.2f}, Y>0 {(yh > 0).mean():.2f}, median {np.median(yh):.3f}')
    ok = ~np.isnan(ym)
    print(f'Y mouse: {ok.sum()} pairs, Y>0 {(ym[ok] > 0).mean():.3f}, median pos {np.median(ym[ok][ym[ok] > 0]):.3f}')
    mm = np.isin(np.arange(213), M_rows)
    print(f'E_dm_human: q = {q_dm:.4f} (mouse matched density), Y threshold {thr:.3f}, '
          f'{Edm[ih].sum()} human edges; overlap with consensus edges {(Edm[ih] & Eh[ih]).sum() / Edm[ih].sum():.2f}')
    has_y = ~np.isnan(Ym).all(1)
    print(f'mouse: {has_y.sum()}/213 with target; matched {mm.sum()} ({(mm & has_y).sum()} with target, '
          f'{(mm & has_y).sum() * ((mm & has_y).sum() - 1) // 2} pairs)')


if __name__ == '__main__':
    main()
