"""Ch7 homology, step 2: paired cross-species transcriptomes and mouse x human region similarity -> cache/pairs.npz.

Genes: human S456 `0.2` genes (refgenome order) with an MGI one-to-one mouse ortholog whose Oh ISH (combZ energy) is
measured in all 213 regions. One gene set for every view below, so differences come from regions and normalisation.

Regions: homology_{mouse,human}.csv (build_homology.py). 'matched' = regions in a homolog group present in both species
(human: S456 right hemisphere + cerebellum). 'full' = each species' whole atlas (human: all 455 S456 parcels with
expression; mouse: Oh 213).

Normalisations (rows = regions, columns = genes), applied separately per species:
  beau_matched  Beauchamp et al. 2022 (eLife 11:e79418) Fig 1 recipe: each region z-scored across genes, then each
                gene centred over the matched regions. Base X: human = AHBA S456 parcel means (default loader); mouse =
                log2(1 + ISH comb energy) (Beauchamp used log2 ISH energy).
  srs_matched   per-gene scaled robust sigmoid across the matched regions (the model-input operator, D7.6, re-fit
                within the matched domain). Base X: human = loader output; mouse = combZ energy.
  srs_full      per-gene SRS across each species' full atlas (current Ch7 convention), then the matched rows.
  beau_full     Beauchamp recipe over the full atlases (for the all-regions view).
Similarity: Pearson r between every mouse and human region profile across genes (Beauchamp Fig 1A).
Homolog scores: for each matched mouse region, mean r to each human group's parcels; rank of its own group (1 = best).
The same in reverse for each matched human parcel against the mouse groups.
CGE vs relative distance (d / d99) within the matched and full domains, per normalisation (beau, srs), exponential
pinned to 1 at d = 0. `main_norm` = xspecies_inputs.XSPECIES_NORM (D7.9) drives the default views in the figures.

  python notebooks/NI_talk/07_cross_species/homology/scripts/prep_pairs.py   (after build_homology.py)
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
from _shared import decay  # noqa: E402

REL_BIN = 0.04  # as prep_xspecies_views.py


def cross_corr(A, B):
    """Pearson r between every row of A and every row of B."""
    a = (A - A.mean(1, keepdims=True)) / A.std(1, keepdims=True)
    b = (B - B.mean(1, keepdims=True)) / B.std(1, keepdims=True)
    return a @ b.T / A.shape[1]


def group_scores(S, row_groups, col_groups, order):
    """For each row: mean r to each column group (in `order`), and the rank of its own group (1 = most similar)."""
    G = np.column_stack([S[:, col_groups == g].mean(1) for g in order])
    own = np.array([order.index(g) for g in row_groups])
    rank = (G > G[np.arange(len(G)), own][:, None]).sum(1) + 1
    return G, rank


def cge_distance(X, D):
    iu = np.triu_indices(len(X), 1)
    d, y = D[iu], np.corrcoef(X)[iu]
    d99 = np.percentile(d, 99)
    edges = np.arange(0, 1 + REL_BIN / 2, REL_BIN)
    b = decay.binned_stats(d / d99, y, edges)
    r = decay.fit_global(d / d99, y, edges, 'exp')
    grid = np.linspace(0, 1, 200)
    return dict(centers=b['centers'], mean=b['mean'], sd=b['sd'], n=b['n'], curve=decay.predict('exp', r['params'], grid),
                grid=grid, fit=np.array([r['params'][0], r['params'][1], r['params'][1] * d99, r['r2_bins'], d99]))


def main():
    tab = HOM / 'tables'
    hm, hh, hg = (pd.read_csv(tab / f'homology_{k}.csv') for k in ('mouse', 'human', 'groups'))
    order = hg.group[hg.matched].tolist()

    # ---- genes, bases and normalisations: xspecies_inputs (repo normalize_genes_across_regions, D7.9)
    B = xi.paired_base()
    genes_h, genes_m = B['genes_h'], B['genes_m']
    print('genes: human 0.2 {} -> 1:1 ortholog in ISH table {} -> measured in all 213 {}'.format(*B['n_counts']))
    H_rows, M_rows = xi.matched_rows()
    h_valid = ~np.isnan(B['H']).any(1)
    hh = hh[h_valid[hh.s456_index]].reset_index(drop=True)
    hrow = hh.s456_index.to_numpy()                       # human RH + cerebellum rows with expression (display set)
    hpos = {r: k for k, r in enumerate(hrow)}
    hm_idx = np.array([hpos[r] for r in H_rows])
    mm_idx = M_rows
    assert (hm.oh213_index.to_numpy() == np.arange(213)).all()
    N = {k: xi.paired_inputs(k.split('_')[0], *(('matched', 'matched') if k.endswith('matched') else (None, None)))
         for k in ('beau_matched', 'srs_matched', 'srs_full', 'beau_full')}
    X = {k: (N[k][0][H_rows], N[k][1][M_rows]) for k in ('beau_matched', 'srs_matched', 'srs_full', 'beau_full')}
    out = dict(genes_human=genes_h, genes_mouse=genes_m, h_rows=H_rows, m_rows=M_rows, group_order=np.array(order),
               h_group=hh.group.to_numpy()[hm_idx].astype('U'), m_group=hm.group.to_numpy()[mm_idx].astype('U'),
               m_division=hm.major_region.to_numpy()[mm_idx].astype('U'),
               h_structure=hh.structure.to_numpy()[hm_idx].astype('U'),
               h_sampled=hh.ahba_sampled.to_numpy()[hm_idx], h_label=hh.label.to_numpy()[hm_idx].astype('U'),
               m_acronym=hm.acronym.to_numpy()[mm_idx].astype('U'))
    scores = []
    for k, (H, M) in X.items():
        S = cross_corr(H, M)                                # human x mouse
        out[f'H_{k}'], out[f'M_{k}'], out[f'S_{k}'] = H.astype(np.float32), M.astype(np.float32), S.astype(np.float32)
        Gm, rm = group_scores(S.T, out['m_group'], out['h_group'], order)   # mouse region -> human groups
        Gh, rh = group_scores(S, out['h_group'], out['m_group'], order)     # human parcel -> mouse groups
        B = np.array([[S[np.ix_(out['h_group'] == a, out['m_group'] == b)].mean() for b in order] for a in order])
        out[f'G_{k}'], out[f'rank_m_{k}'], out[f'rank_h_{k}'] = B, rm, rh
        own = np.array([Gm[i, order.index(g)] for i, g in enumerate(out['m_group'])])
        scores.append(pd.DataFrame(dict(norm=k, species='mouse', region=out['m_acronym'], group=out['m_group'],
                                        division=out['m_division'], rank=rm, r_own=own, r_best=Gm.max(1),
                                        best_group=np.array(order)[Gm.argmax(1)])))
        own_h = np.array([Gh[i, order.index(g)] for i, g in enumerate(out['h_group'])])
        scores.append(pd.DataFrame(dict(norm=k, species='human', region=out['h_label'], group=out['h_group'],
                                        division=out['h_structure'], rank=rh, r_own=own_h, r_best=Gh.max(1),
                                        best_group=np.array(order)[Gh.argmax(1)])))
    sc = pd.concat(scores, ignore_index=True)
    sc['n_groups'] = len(order)
    sc.to_csv(tab / 'ch7_homology_scores.csv', index=False)

    # ---- all-regions Beauchamp view: every human RH (+ cerebellum) parcel x every Oh region, full-atlas centring
    out['S_beau_full'] = cross_corr(N['beau_full'][0][hrow], N['beau_full'][1]).astype(np.float32)
    out['full_h_group'] = hh.group.to_numpy().astype('U')
    out['full_h_structure'] = hh.structure.to_numpy().astype('U')
    out['full_m_group'] = hm.group.to_numpy().astype('U')
    out['full_m_division'] = hm.major_region.to_numpy().astype('U')

    # ---- CGE vs relative distance per normalisation: matched domain vs full atlas (over the display sets)
    Dh = sd.load_dist('all')
    Dm = md.load(verbose=False)['dist_ipsi_mm']
    out['main_norm'] = np.array(xi.XSPECIES_NORM)
    for nm in ('beau', 'srs'):
        for dom, (Hx, hr, Mx, mr) in {
                'matched': (X[f'{nm}_matched'][0], H_rows, X[f'{nm}_matched'][1], M_rows),
                'full': (N[f'{nm}_full'][0][hrow], hrow, N[f'{nm}_full'][1], np.arange(213))}.items():
            for sp, (Xx, Dx) in {'h': (Hx, Dh[np.ix_(hr, hr)]), 'm': (Mx, Dm[np.ix_(mr, mr)])}.items():
                for kk, v in cge_distance(Xx, Dx).items():
                    out[f'cge_{nm}_{dom}_{sp}_{kk}'] = v
    np.savez_compressed(HOM / 'cache/pairs.npz', **out)
    (HOM / 'cache/manifest_pairs.json').write_text(json.dumps(dict(
        date=str(date.today()), script='homology/scripts/prep_pairs.py', n_genes=len(genes_h),
        n_human_matched=len(H_rows), n_mouse_matched=len(M_rows), groups=order), indent=1))

    # ---- report
    print(f'matched: human {len(H_rows)} parcels x mouse {len(M_rows)} regions, {len(order)} groups')
    for k in X:
        s = sc[sc.norm == k]
        for sp in ('mouse', 'human'):
            t = s[s.species == sp]
            print(f'{k:13s} {sp:5s}: top-1 {np.mean(t["rank"] == 1):.2f}, top-3 {np.mean(t["rank"] <= 3):.2f}, '
                  f'median rank {t["rank"].median():.0f}/{len(order)}, mean r own {t.r_own.mean():.3f}')
    for nm in ('beau', 'srs'):
        for dom in ('matched', 'full'):
            print(f'CGE-distance {nm} {dom}: ' + ' | '.join(
                f"{sp}: lambda_rel {out[f'cge_{nm}_{dom}_{sp}_fit'][1]:.2f}, "
                f"SA_inf {out[f'cge_{nm}_{dom}_{sp}_fit'][0]:.2f}, R2 {out[f'cge_{nm}_{dom}_{sp}_fit'][3]:.2f}"
                for sp in 'hm'))
    print(f'\nmouse, {xi.XSPECIES_NORM}_matched, by group (mean rank):')
    t = sc[(sc.norm == f'{xi.XSPECIES_NORM}_matched') & (sc.species == 'mouse')]
    print(t.groupby('group', sort=False)['rank'].agg(['mean', 'min', 'max', 'size']).round(1).to_string())


if __name__ == '__main__':
    main()
