"""Ch6 step 4: mouse EDA cache (matrices, edge tables, distance-decay fits) -> cache/ and tables/.

SC views (directed, rows = source; diagonal zeroed):
  SC_p05  Fulcher's default and the main modelling target: W kept where p < 0.05 (3,063 edges, as in Fulcher &
          Fornito 2016)
  SC_all  every W > 0 (no p threshold)
  shown on a human-comparable [0, 1] scale: log10(W / W_MIN) / log10(W_max / W_MIN), 0 = no edge (mouse_data.sc_scaled)
  SC_p05_sym  (W + W^T) / 2 of SC_p05, then scaled: the symmetric view the human SMT is trained on
  SC_p05_cos  connection-profile cosine similarity of SC_p05 out-profiles (rows: which targets two sources share;
          sc_transforms.profile_cosine, pair's own entries excluded). Symmetric; the 12 no-output regions are 0
  SC_p05_comm weighted communicability of the directed SC_p05 (data/sc_transforms.py, beta = COMM_BETA, below the human
          Ch5 0.5 of D5.2): input is the scaled log W above (log-compressed, like human log1p counts); raw values (plots show
          them / max on a linear scale, distribution on a log axis). Directed: entry (i, j) sums walks source i -> target j; the 12 regions with no p < 0.05 output stay 0
CGE (Pearson r between regional profiles over genes measured in all 213 regions):
  CGE_z    from combZ energy (each gene z-scored across regions; Fulcher's normalisation) -> default
  CGE_raw  from comb energy (not z-scored; dominated by the shared mean profile, r ~ 0.7-1)
  CGE_srs  from X_srs: combZ renormalised per gene across the 213 regions with the scaled robust sigmoid (abagen),
           the 'native mouse SRS' model input (same operator as the human gene_norm='srs')
  CGE_pca  from the 95%-variance PC scores of combZ (as CGE_pca in Ch1 / the PCA-input models)
  CGE_fulcher  Fulcher 2021 (GCEA code) replication: combZ energy, genes measured in >= 50% of regions,
           pairwise-complete Pearson r (corr(..., 'rows', 'pairwise'))
Distance: dist_ipsi_mm from the source file (complete for all 213 regions; CCFv3 centroids reproduce it, r 0.99).
Fits (shared _shared/decay.py, bins of BIN_MM up to the 99th-percentile distance):
  SC strength (edges present only): exp_amp; P(edge) per bin: exp_amp on the 0/1 presence; CGE: exp + poly3.
  CGE also gets Fulcher's fit, 'exp_amp@edges': A exp(-d / lambda) + B by least squares on every pair, with his
  bounds (A in [0, 1], B in [-0.5, 1]); ours ('exp') is pinned to 1 at d = 0 and fit to bin means.
  Fits use bins with >= MIN_N edges, mouse-scale start values, and SA_inf >= 0 for SC; `at_bound` flags fits that
  end on a parameter bound (not identified within the 0-9 mm range).

Run from anywhere (CPU, ~2 min; uses the built data, or rebuilds it in memory from raw/):
  python notebooks/NI_talk/06_mouse_prediction/scripts/prep_eda.py [--bin-mm 0.25]
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

import mouse_data as md  # noqa: E402
from _shared import decay, paths  # noqa: E402
from data import sc_transforms as st  # noqa: E402  (decay import puts the repo root on sys.path)

CH = paths.chapter_dir(6)
W_MIN = 1e-4  # shared colour/scale floor: below the p < 0.05 minimum (2.9e-4), above the bulk of tiny weights
GENE_LISTS = paths.REPO_ROOT / 'data/enigma/gene_lists'
N_GRID = 200
COMM_BETA = 0.5  # Ch5 SC default (D5.2), both species (D6.8, 2026-11-19); was 0.25 (ranking unchanged for beta 0.1-1)
P0_EXP_AMP = (0.0, 2.0, 1.0)  # SA_inf, SA_lambda (mm), SA_amp: mouse scale (distances 0-12 mm)
BOUNDS_EXP_AMP = ([0, 0.05, 0], [1, 50, 5])  # SC strength / P(edge) are >= 0, so SA_inf >= 0
BOUNDS_FULCHER = ([-0.5, 0.01, 0], [1, 100, 1])  # (B, lambda mm, A): GiveMeFit 'exp' bounds, n = 1/lambda
MIN_N = 20  # fit only on bins with at least this many edges (the first, near-empty bins are noise)


def cge(X):
    with np.errstate(invalid='ignore'):
        return np.corrcoef(X)


def ortholog_coverage(genes, measured):
    """Human SMT gene lists -> one-to-one mouse ortholog -> in the ISH gene set -> measured in all 213 regions."""
    hom = md.load_homology()
    o2o = hom[hom.one_to_one].drop_duplicates('human_symbol').set_index('human_symbol')['mouse_symbol']
    ish = set(genes.acronym.astype(str))
    full = set(genes.acronym.astype(str)[measured])
    lists = {'stable_r0.2_S456 (SMT default)': GENE_LISTS / 'stable_r0.2_schaefer_400.txt'}
    lists.update({p.stem.replace('_genes', ''): p for p in sorted(GENE_LISTS.glob('*_var_genes.txt'))})
    rows = []
    for name, p in lists.items():
        g = pd.read_csv(p, header=None)[0].astype(str)
        m = o2o.reindex(g).dropna()
        rows.append(dict(gene_list=name, n_human=len(g), n_one_to_one=len(m), n_in_ish=int(m.isin(ish).sum()),
                         n_measured_all_regions=int(m.isin(full).sum())))
    return pd.DataFrame(rows)


def main(bin_mm, pct):
    for sub in ('cache', 'tables'):
        (CH / sub).mkdir(exist_ok=True)
    d = md.load()
    R = d['regions']
    n = len(R)

    # --- SC views
    W = {'SC_all': md.sc(d, 'all'), 'SC_p05': md.sc(d, 'p05')}
    S = {k: md.sc_scaled(v, W_MIN) for k, v in W.items()}
    sym = (W['SC_p05'] + W['SC_p05'].T) / 2
    S['SC_p05_sym'] = md.sc_scaled(sym, W_MIN)
    S['SC_p05_cos'] = st.profile_cosine(S['SC_p05'], profile='out')
    S['SC_p05_comm'] = st.communicability(S['SC_p05'], beta=COMM_BETA)

    # --- CGE views over genes measured in every region
    Z, C = d['ish']['combZ_energy'], d['ish']['comb_energy']
    measured = ~np.isnan(Z).any(0)
    pca = PCA(n_components=0.95, svd_solver='full').fit(Z[:, measured])
    scores = pca.transform(Z[:, measured])
    from abagen.correct import normalize_expression
    X_srs = normalize_expression(pd.DataFrame(Z[:, measured]), norm='srs').to_numpy()
    G = {'CGE_z': cge(Z[:, measured]), 'CGE_raw': cge(C[:, measured]), 'CGE_srs': cge(X_srs), 'CGE_pca': cge(scores)}
    good = np.isfinite(Z).mean(0) >= 0.5  # Fulcher minGoodPropGene (every region has >= 50% of genes)
    G['CGE_fulcher'] = pd.DataFrame(Z[:, good].T).corr(method='pearson', min_periods=100).to_numpy()

    # --- gene order for the X view: mouse GRCm39 refgenome order (as sort_genes='refgenome' for human)
    ref = md.load_refgenome().drop_duplicates('gene_id', keep='first')
    pos = dict(zip(ref.gene_id, ref.gene_index))
    gsym = d['genes'].acronym.astype(str).to_numpy().astype('U')[measured]
    in_ref = np.array([g in pos for g in gsym])
    gene_order = np.r_[np.flatnonzero(in_ref)[np.argsort([pos[g] for g in gsym[in_ref]], kind='stable')],
                       np.flatnonzero(~in_ref)]

    D = d['dist_ipsi_mm']
    off = ~np.eye(n, dtype=bool)
    di, dj = np.nonzero(off)  # directed pairs (SC)
    iu = np.triu_indices(n, 1)  # unordered pairs (CGE)
    edges = decay.shared_bins(D[iu], bin_mm=bin_mm, pct=pct)
    x_grid = np.linspace(0, edges[-1], N_GRID)

    np.savez_compressed(
        CH / 'cache/mouse_matrices.npz', D=D, dist_contra_mm=d['dist_contra_mm'], **S, **G,
        **{f'W_{k}': v for k, v in W.items()}, X_combZ=Z[:, measured][:, gene_order].astype(np.float32),
        X_srs=X_srs[:, gene_order].astype(np.float32),
        X_genes=gsym[gene_order], X_in_refgenome=in_ref[gene_order],
        acronym=R.acronym.to_numpy().astype(str), division=R.major_region.to_numpy().astype(str), w_min=W_MIN,
        comm_beta=COMM_BETA)
    np.savez_compressed(CH / 'cache/mouse_edges.npz', di=di, dj=dj, d_dir=D[off],
                        **{k: S[k][off] for k in ('SC_all', 'SC_p05')},
                        iu_i=iu[0], iu_j=iu[1], d_und=D[iu], **{k: G[k][iu] for k in G}, bin_edges=edges)

    rows = []

    def fit(name, dvec, y, form_list, extra=None):
        out = dict(bin_edges=edges, x_grid=x_grid)
        b = decay.binned_stats(dvec, y, edges)
        out.update({f'bin_{k}': v for k, v in b.items()})
        k_bin = np.clip(np.digitize(dvec, edges) - 1, 0, len(edges) - 2)
        dense = b['n'][k_bin] >= MIN_N  # drop edges in sparse bins before fitting (bins shown as they are)
        out['bin_fitted'] = b['n'] >= MIN_N
        for spec in form_list:
            form, _, on = spec.partition('@')
            amp = form == 'exp_amp'
            bnds = (BOUNDS_FULCHER if on == 'edges' else BOUNDS_EXP_AMP) if amp else None
            r = decay.fit_global(dvec[dense], y[dense], edges, form, p0=P0_EXP_AMP if amp else None,
                                 bounds=bnds, on=on or 'bins')
            out[f'curve_{spec}'] = decay.predict(form, r['params'], x_grid)
            lo, hi = (bnds if amp else decay.FORMS['exp']['bounds']) if form != 'poly3' else ([], [])
            at_bound = bool(np.any(np.isclose(r['params'][:len(lo)], lo, atol=1e-3) |
                                   np.isclose(r['params'][:len(hi)], hi, rtol=1e-3))) if len(lo) else False
            rows.append(dict(view=name, fit=spec, **dict(zip(r['names'], r['params'])), r2_bins=r['r2_bins'],
                             r2_edges=r['r2_edges'], n_edges=r['n_edges'], at_bound=at_bound, **(extra or {})))
        np.savez_compressed(CH / f'cache/fits_{name}.npz', **out)

    for k in ('SC_all', 'SC_p05'):
        y = S[k][off]
        pres = y > 0
        fit(k, D[off][pres], y[pres], ['exp_amp'], dict(edges_present=int(pres.sum()), density=pres.mean()))
        fit(f'Pedge_{k}', D[off], pres.astype(float), ['exp_amp'])
    cm = S['SC_p05_comm'] / S['SC_p05_comm'][off].max()  # communicability / max, directed pairs
    fit('SC_p05_comm', D[off], cm[off], ['exp_amp'])
    for k, M in G.items():
        y = M[iu]
        ok = np.isfinite(y)
        fit(k, D[iu][ok], y[ok], ['exp', 'poly3', 'exp_amp@edges'], dict(n_pcs=pca.n_components_) if k == 'CGE_pca' else None)

    tab = pd.DataFrame(rows)
    tab.to_csv(CH / 'tables/mouse_decay_params.csv', index=False, float_format='%.4g')
    cov = ortholog_coverage(d['genes'], ~np.isnan(Z).any(0))
    cov.to_csv(CH / 'tables/ortholog_coverage_ish.csv', index=False)
    summ = pd.DataFrame([dict(view=k, edges=int((W[k] > 0).sum()), density=(W[k] > 0)[off].mean(),
                              reciprocal_frac=((W[k] > 0) & (W[k].T > 0)).sum() / (W[k] > 0).sum(),
                              w_min=W[k][W[k] > 0].min(), w_median=np.median(W[k][W[k] > 0]), w_max=W[k].max())
                         for k in W])
    summ.to_csv(CH / 'tables/mouse_sc_summary.csv', index=False, float_format='%.4g')
    (CH / 'cache/manifest.json').write_text(json.dumps(dict(
        date=str(date.today()), script='scripts/prep_eda.py', bin_mm=bin_mm, pct=pct, w_min=W_MIN,
        n_regions=n, n_genes_measured_all=int(measured.sum()), n_genes_fulcher=int(good.sum()), n_genes_in_refgenome=int(in_ref.sum()),
        cge_pca_components=int(pca.n_components_), source='built files' if (md.MOUSE / 'atlas').exists() else
        'in-memory rebuild from raw/'), indent=1))
    print(summ.to_string(index=False))
    print(tab.to_string(index=False))
    print(cov.to_string(index=False))
    print(f'genes measured in all regions {measured.sum()} ({in_ref.sum()} in GRCm39 refgenome); '
          f'CGE_pca uses {pca.n_components_} PCs')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bin-mm', type=float, default=0.25)
    ap.add_argument('--pct', type=float, default=99)
    a = ap.parse_args()
    main(a.bin_mm, a.pct)
