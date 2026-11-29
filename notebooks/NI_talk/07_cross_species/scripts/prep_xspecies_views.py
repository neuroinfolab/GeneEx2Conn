"""Ch7: aligned views of inputs, CGE and targets for both species -> cache/xspecies_views.npz (figures: plot_xspecies_views.py).

Genes: the 2,820 human 0.2 genes with a 1:1 mouse ortholog measured in all 77 FC ROIs (gene_list='mouse_orth'), human
refgenome order; the Oh 213 (SC) mouse set keeps those measured in all 213 regions (2,501).
Processing levels, the same operator per level for both species (D7.6):
  native  human: AHBA parcel means (default load_transcriptome); mouse: ISH raw expression energy (log10(1 + energy))
  z       per gene across regions (human gene_norm='zscore'; mouse combZ for FC 77, combZ for Oh 213)
  srs     per gene across regions, scaled robust sigmoid (human gene_norm='srs'; mouse SRS)  <- the model input
  pca     CGE of the 95%-variance PC scores of the z-level X (PCA fit within each species and region set)
Targets: human HCP FC and SC (SC_QSI_INVVOL_MEDLOG, D5.4) at S456; mouse FC (77 ROIs) and Oh SC p < 0.05 (213).
SC is shown as weighted communicability with the Ch5 default beta = 0.5 (D5.2) for both species: human on the [0, 1]
SC target, mouse on the scaled log W (mouse_data.sc_scaled); mouse SC is directed (rows = source).
Distances: human MNI centroids (S456), mouse CCFv3 centroids (FC ROIs) / Oh Dist_Matrix (213); CGE-distance uses human
intra-hemisphere pairs (L-L, R-R; cerebellum excluded) because the mouse data are one hemisphere.
CGE vs distance: per set and level, bin means on relative distance (d / d99) and an exponential fit pinned to 1 at
d = 0 (_shared/decay.py 'exp'); lambda is reported both relative and in mm (lambda_rel x d99).

  python notebooks/NI_talk/07_cross_species/scripts/prep_xspecies_views.py   (after build_xspecies.py and Ch6 prep_eda.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '06_mouse_prediction/scripts'))  # Ch6 mouse data layer
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

import mouse_data as md  # noqa: E402
from _shared import data as sd  # noqa: E402  (chdirs to the repo root)
from _shared import decay, paths  # noqa: E402
from data import sc_transforms as st  # noqa: E402
from data.data_load import load_connectome, load_transcriptome  # noqa: E402

CH, CH6 = paths.chapter_dir(7), paths.chapter_dir(6)
BETA = 0.5  # Ch5 SC default (D5.2), both species here
LEVELS = ('native', 'z', 'srs', 'pca')
REL_BIN = 0.04  # relative-distance bins (distance / 99th-percentile pair distance of each set)


def pca_scores(X):
    return PCA(n_components=0.95, svd_solver='full').fit_transform(X)


def srs(X):
    from abagen.correct import normalize_expression
    return normalize_expression(pd.DataFrame(X), norm='srs').to_numpy()


def main():
    T = dict(np.load(CH / 'cache/xspecies_test.npz'))
    out = {}

    # ---- human S456 (drop parcels without expression)
    Xn = np.asarray(load_transcriptome(parcellation='S456', gene_list='mouse_orth'), float)
    ok = ~np.isnan(Xn).any(1)
    Xz = np.asarray(load_transcriptome(parcellation='S456', gene_list='mouse_orth', gene_norm='zscore'), float)[ok]
    Xs = np.asarray(load_transcriptome(parcellation='S456', gene_list='mouse_orth', gene_norm='srs'), float)[ok]
    Xn = Xn[ok]
    at = sd.atlas('all').iloc[np.flatnonzero(ok)]
    D = sd.load_dist('all')[np.ix_(ok, ok)]
    intra = sd.edge_mask('intra', 'all')[np.ix_(ok, ok)]
    FC = load_connectome(parcellation='S456', dataset='HCP', measure='FC')[np.ix_(ok, ok)]
    SC = load_connectome(parcellation='S456', dataset='HCP', measure='SC_QSI_INVVOL_MEDLOG')[np.ix_(ok, ok)]
    out.update(h_X_native=Xn, h_X_z=Xz, h_X_srs=Xs, h_pca=pca_scores(Xz), h_D=D, h_intra=intra, h_FC=FC,
               h_SC_comm=st.communicability(SC, beta=BETA), h_hemisphere=at.hemisphere.to_numpy().astype('U1'),
               h_n_regions=ok.sum())

    # ---- mouse FC set (77 ROIs), same 2,820 genes in human order
    m_z = T['X_combZ'].astype(float)
    out.update(m_X_native=np.log10(1 + T['X_energy'].astype(float)), m_X_z=m_z, m_X_srs=T['X_srs'].astype(float),
               m_pca=pca_scores(m_z), m_D=T['D'].astype(float), m_FC=T['Y'].astype(float), m_division=T['division'])

    # ---- mouse SC set (Oh 213): orthologs measured in all 213 regions, human gene order
    d = md.load(verbose=False)
    gsym = d['genes'].acronym.astype(str).to_numpy()
    pos = {g: i for i, g in enumerate(gsym)}
    Z213, E213 = d['ish']['combZ_energy'], d['ish']['comb_energy']
    cols = np.array([pos[g] for g in T['genes_mouse']])
    full = ~np.isnan(Z213[:, cols]).any(0)
    cols = cols[full]
    M = dict(np.load(CH6 / 'cache/mouse_matrices.npz'))
    sc_in = md.sc_scaled(md.sc(d, 'p05'), float(M['w_min']))
    out.update(o_X_native=np.log10(1 + E213[:, cols]), o_X_z=Z213[:, cols], o_X_srs=srs(Z213[:, cols]),
               o_pca=pca_scores(Z213[:, cols]), o_D=d['dist_ipsi_mm'], o_SC_comm=st.communicability(sc_in, beta=BETA),
               o_division=d['regions'].major_region.to_numpy().astype('U'), o_n_genes=full.sum(), beta=BETA)
    # ---- CGE per set and level, and CGE vs relative distance
    for s_, mask in (('h', intra), ('m', None), ('o', None)):
        Dm = out[f'{s_}_D']
        sel = np.triu(np.ones_like(Dm, dtype=bool), 1) if mask is None else np.triu(mask, 1)
        d = Dm[sel]
        d99 = np.percentile(d, 99)
        edges = np.arange(0, 1 + REL_BIN / 2, REL_BIN)
        grid = np.linspace(0, 1, 200)
        for lvl in LEVELS:
            X = out[f'{s_}_pca'] if lvl == 'pca' else out[f'{s_}_X_{lvl}']
            C = np.corrcoef(X)
            out[f'{s_}_CGE_{lvl}'] = C
            y = C[sel]
            b = decay.binned_stats(d / d99, y, edges)
            r = decay.fit_global(d / d99, y, edges, 'exp')
            out.update({f'{s_}_{lvl}_bin_{k}': v for k, v in b.items()})
            out[f'{s_}_{lvl}_curve'] = decay.predict('exp', r['params'], grid)
            out[f'{s_}_{lvl}_fit'] = np.array([r['params'][0], r['params'][1], r['params'][1] * d99, r['r2_bins'], d99])
        out['rel_grid'] = grid
    np.savez_compressed(CH / 'cache/xspecies_views.npz', **out)
    for lvl in LEVELS:
        print(lvl, ' '.join(f"{s_}: lambda {out[f'{s_}_{lvl}_fit'][1]:.2f} rel ({out[f'{s_}_{lvl}_fit'][2]:.1f} mm), "
                            f"SA_inf {out[f'{s_}_{lvl}_fit'][0]:.2f}, R2 {out[f'{s_}_{lvl}_fit'][3]:.2f} |" for s_ in 'hmo'))
    print(f'human {ok.sum()} parcels x {Xn.shape[1]} genes; mouse FC 77 x {m_z.shape[1]}; mouse Oh 213 x {full.sum()} '
          f'(orthologs measured in all 213); PCs: human {out["h_pca"].shape[1]}, mouse 77 {out["m_pca"].shape[1]}, '
          f'Oh 213 {out["o_pca"].shape[1]}')


if __name__ == '__main__':
    main()
