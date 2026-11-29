"""Ch7 step 4: build the cross-species test set (mouse X, Y) and the human ortholog gene list.

Mouse X (D7.2): ISH unionized at the Gozzi ROIs (pull_mouse_ish.py), combined as Fulcher's combZ: each section dataset
z-scored across the ROIs it covers, then averaged over the gene's datasets in both planes. ROIs: the 77 right-hemisphere
ROIs with ISH (ProS, HATA, VISli, VISpor have none). Genes: measured in all 77 ROIs.

Gene list for the human models: human symbols of those genes -> data/enigma/gene_lists/mouse_orth_r0.2_gozzi77.txt
(read by load_transcriptome(gene_list='mouse_orth')). The human loader then fixes the final gene set and order (human
refgenome order, genes present in the S456 AHBA table); mouse X columns follow that order through the 1:1 orthologs.
The SMT encoder splits genes into tokens of 60 with no padding, so the list is trimmed to a multiple of 60 by dropping
the genes with the lowest variance across human S456 regions (the default 0.2 list is 7,380 = 123 x 60).

Harmonisation (mouse X variants, regions x genes):
  srs     per-gene scaled robust sigmoid across the 77 ROIs (abagen.correct.normalize_expression, as the human AHBA X)
  srs_qn  srs, then per-region quantile normalisation to the human reference distribution (mean sorted human row)
  srs_gqn srs, then per-gene quantile mapping onto the human re-SRS distribution of that gene (mouse -> human, D7.6)
  rank    per-gene ranks across ROIs scaled to [0, 1]
  combZ   the combined z values before any harmonisation
Y: mean awake FC (Fisher-z mean of 10 mice) on the 77 ROIs; per-mouse FC for the noise ceiling; CCFv3 distances.

  python notebooks/NI_talk/07_cross_species/scripts/build_xspecies.py   (after pull_mouse_ish.py and prep_fc.py)
"""
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '06_mouse_prediction/scripts'))  # Ch6 mouse data layer
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import mouse_data as md  # noqa: E402
from _shared import paths  # noqa: E402

CH = paths.chapter_dir(7)
CH6 = paths.chapter_dir(6)  # mouse data products: ISH pull, FC ROIs, mean FC
PULL = CH6 / 'cache/ish_unionize'
GENE_LIST = paths.REPO_ROOT / 'data/enigma/gene_lists/mouse_orth_r0.2_gozzi77.txt'
NO_ISH = md.NO_ISH_ROIS
TOKEN = 60  # SMT token_encoder_dim (shared_transformer best_parameters): the gene count must be a multiple of it


def quantile_to_reference(X, ref_sorted):
    """Per-row quantile normalisation: each row's values are replaced by the reference quantiles at their ranks."""
    out = np.empty_like(X)
    q = np.linspace(0, 1, X.shape[1])
    rq = np.interp(q, np.linspace(0, 1, len(ref_sorted)), ref_sorted)
    for i, row in enumerate(X):
        out[i, np.argsort(row, kind='stable')] = rq
    return out


def main():
    from abagen.correct import normalize_expression
    rois = pd.read_csv(CH6 / 'tables/fc_rois_right.csv')
    genes = pd.read_csv(PULL / 'genes.csv')
    ids = rois.ID_ALLEN.astype(int).tolist()

    CZ, EN, n_sets = md.load_gozzi_ish(ids, genes.mouse_symbol)  # ROIs x genes (Ch6 data layer)
    covered = ~np.isnan(CZ).all(1)
    assert set(rois.ACRO[~covered]) == NO_ISH, f'unexpected ROIs without ISH: {set(rois.ACRO[~covered])}'
    keep_roi = np.flatnonzero(covered)
    full = ~np.isnan(CZ[keep_roi]).any(0)
    kept = genes[full].reset_index(drop=True)
    GENE_LIST.write_text('\n'.join(kept.human_symbol) + '\n')
    print(f'{covered.sum()} ROIs with ISH; {full.sum()} of {len(genes)} ortholog genes measured in all of them '
          f'-> {GENE_LIST.relative_to(paths.REPO_ROOT)}')

    # human reference: final gene set and order come from the human loader
    paths.enter_repo()
    from data.data_load import load_transcriptome
    Xh, hgenes = load_transcriptome(parcellation='S456', gene_list='mouse_orth', sort_genes='refgenome',
                                    return_valid_genes=True)
    hgenes = list(hgenes)
    n_drop = len(hgenes) % TOKEN
    if n_drop:  # trim to whole tokens: drop the lowest-variance genes across human regions
        var = np.nanvar(np.asarray(Xh, dtype=float), axis=0)
        dropped = [hgenes[k] for k in np.argsort(var, kind='stable')[:n_drop]]
        keep_h = set(hgenes) - set(dropped)
        GENE_LIST.write_text('\n'.join(h for h in kept.human_symbol if h in keep_h) + '\n')
        Xh, hgenes = load_transcriptome(parcellation='S456', gene_list='mouse_orth', sort_genes='refgenome',
                                        return_valid_genes=True)
        hgenes = list(hgenes)
        print(f'trimmed {n_drop} lowest-variance genes to reach {len(hgenes)} = {len(hgenes) // TOKEN} x {TOKEN}')
    assert len(hgenes) % TOKEN == 0
    h2m = dict(zip(kept.human_symbol, kept.mouse_symbol))
    col = {m: j for j, m in enumerate(genes.mouse_symbol)}
    order = [col[h2m[h]] for h in hgenes]
    Xc = CZ[np.ix_(keep_roi, order)]
    print(f'human loader keeps {len(hgenes)} genes (refgenome order); human X {Xh.shape}; mouse X {Xc.shape}')

    X_srs = normalize_expression(pd.DataFrame(Xc), norm='srs').to_numpy()
    ref = np.sort(np.asarray(Xh, dtype=float), axis=1)
    ref = np.nanmean(ref, axis=0)
    X_qn = quantile_to_reference(X_srs, ref)
    X_rank = (pd.DataFrame(Xc).rank(axis=0).to_numpy() - 1) / (len(keep_roi) - 1)
    # human inputs for comparison: current training X (AHBA SRS across samples, then parcel means) and the proposed
    # harmonised X (SRS per gene across the human parcels, mirroring the mouse SRS across the 77 ROIs)
    Xh = np.asarray(Xh, dtype=float)
    ok_h = ~np.isnan(Xh).any(1)
    Xh_srs = np.full_like(Xh, np.nan)
    Xh_srs[ok_h] = normalize_expression(pd.DataFrame(Xh[ok_h]), norm='srs').to_numpy()

    # Y: mean and per-mouse FC on the 77 ROIs (right hemisphere)
    C = dict(np.load(CH6 / 'cache/mouse_fc.npz'))
    g = md.load_gozzi(verbose=False)
    rh = np.flatnonzero(g['rois'].hemisphere == 'R')[keep_roi]
    fc_mice = np.array([np.corrcoef(t[rh]) for t in g['ts']])
    Y = C['F81'][np.ix_(keep_roi, keep_roi)]
    Ym = np.tanh(np.arctanh(np.clip(fc_mice, -0.999999, 0.999999)).mean(0))
    off = ~np.eye(len(rh), dtype=bool)
    assert np.allclose(Y[off], Ym[off], atol=1e-6), 'per-mouse FC does not reproduce the cached mean FC (ROI order?)'
    D = C['D81'][np.ix_(keep_roi, keep_roi)]
    R77 = rois.iloc[keep_roi].reset_index(drop=True)

    # mouse -> human per-gene quantile mapping (D7.6): each mouse gene's 77 SRS values are replaced by the human re-SRS
    # quantiles of that gene at the same ranks; within-gene ordering across ROIs (division structure) is kept
    Hs = Xh_srs[ok_h]
    q = (pd.DataFrame(X_srs).rank(axis=0).to_numpy() - 0.5) / len(X_srs)
    X_gqn = np.column_stack([np.quantile(Hs[:, j], q[:, j]) for j in range(Hs.shape[1])])

    np.savez_compressed(
        CH / 'cache/xspecies_test.npz', X_srs=X_srs.astype(np.float32), X_srs_qn=X_qn.astype(np.float32),
        X_srs_gqn=X_gqn.astype(np.float32),
        X_rank=X_rank.astype(np.float32), X_combZ=Xc.astype(np.float32), Y=Y.astype(np.float32), D=D.astype(np.float32),
        fc_mice=fc_mice.astype(np.float32), genes_human=np.array(hgenes, dtype='U'),
        genes_mouse=np.array([h2m[h] for h in hgenes], dtype='U'), acronym=R77.ACRO.to_numpy().astype('U'),
        allen_id=R77.ID_ALLEN.to_numpy().astype(int), division=C['division81'][keep_roi],
        coords_mm=R77[['ccf_x_mm', 'ccf_y_mm', 'ccf_z_mm']].to_numpy(), human_ref_sorted=ref.astype(np.float32),
        X_human=Xh.astype(np.float32), X_human_srs=Xh_srs.astype(np.float32),
        X_energy=EN[np.ix_(keep_roi, order)].astype(np.float32))
    cov = pd.DataFrame([dict(step='human 0.2 genes with a 1:1 mouse ortholog (queried)', n=len(genes)),
                        dict(step='with any ISH dataset at the ROIs', n=int((np.array(n_sets) > 0).sum())),
                        dict(step='measured in all 77 ROIs (combZ)', n=int(full.sum())),
                        dict(step='also in the human S456 AHBA table', n=len(hgenes) + n_drop),
                        dict(step=f'trimmed to whole {TOKEN}-gene tokens (final)', n=len(hgenes))])
    cov.to_csv(CH / 'tables/xspecies_gene_coverage.csv', index=False)
    (CH / 'cache/manifest_xspecies.json').write_text(json.dumps(dict(
        date=str(date.today()), script='scripts/build_xspecies.py', n_rois=len(keep_roi), n_genes=len(hgenes),
        gene_list=str(GENE_LIST.relative_to(paths.REPO_ROOT)), dropped_rois=sorted(NO_ISH)), indent=1))
    print(cov.to_string(index=False))
    for k, X in [('human', np.asarray(Xh)), ('mouse srs', X_srs), ('mouse srs_qn', X_qn), ('mouse combZ', Xc)]:
        print(f'{k:12s} mean {np.nanmean(X):.3f}  sd {np.nanstd(X):.3f}  q05/50/95 {np.round(np.nanquantile(X, [.05, .5, .95]), 3)}')


if __name__ == '__main__':
    main()
