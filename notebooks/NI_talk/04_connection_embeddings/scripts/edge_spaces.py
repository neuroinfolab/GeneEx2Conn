"""Ch4 stages `knn` and `embed` (CPU): edge spaces, kNN readout and per-space UMAP / PHATE, for one TAG (<FC|SC>_<split>).

Edge spaces (one vector per region pair (i, j); region i first; edges, target and region embeddings from
cache/edges/<TAG>.npz, written by edge_features.py):
  raw       [x_i || x_j]          AHBA expression, 7,380 genes per region (the model input)
  pca       [z_i || z_j]          the 95%-variance PCs (27 per region)
  bilinear  [W x_i || W x_j]      true bilinear low-rank model (rank 10)
  smt_emb   [h_i || h_j]          true SMT region embeddings (123 tokens x 5 = 615 per region; the MLP head input)
  smt_ig    per-edge IG share     246 per edge: |IG| per 60-gene token of both regions, as a share of the edge total
  smt_head  decoder last layer    128 per edge: the SMT head's last hidden layer (input of the linear readout), mean of
                                  both pair orders; close to the prediction, so its kNN readout is high by construction
Region sets: 'all' regions, and 'cortex' (edges with both regions outside Subcortical / Cerebellum); every stage
is run per region set, and embeddings are refit (not filtered) so subcortex does not shape the cortical view.
knn   : each held-out edge's FC = mean FC of its k nearest training edges of the same region set (native coordinates,
        both orientations of every training edge, no fitting); Pearson r for all test edges and for test edges within /
        touching each network -> tables/ch4_knn_readout_<tag>.csv; per-edge predictions -> cache/knn_<tag>.npz
        (for error maps). Concatenated spaces use exact distances
        d^2 = D(i,k)^2 + D(j,l)^2.
embed : 2-D embeddings per method (umap; phate when importable), one cache per region set x space x method,
        cache/embed/<tag>_<regions>_<space>_<method>.npz, holding its parameters; reused unless they change (or
        --force). Fit on all test edges + a fixed sample of training edges; region-level spaces above 50 dims are
        reduced per region with PCA (50) first.

  python .../edge_spaces.py --tag FC_s42f3 --stage all                       (CPU job: sbatch STEP=spaces)
  python .../edge_spaces.py --stage embed --methods phate --regions cortex      (one method / region set)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _shared import paths  # noqa: E402

paths.enter_repo()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402
from scipy.stats import pearsonr  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

from data.data_load import load_transcriptome  # noqa: E402

CH3, CH4 = paths.chapter_dir(3), paths.chapter_dir(4)
SPACES = ('raw', 'pca', 'bilinear', 'smt_emb', 'smt_ig', 'smt_head')
EDGE_SPACES = ('smt_ig', 'smt_head')  # explicit per-edge vectors (no region concatenation)
SAMPLE = dict(n_train=20000, region_pca=50, seed=0)
METHOD_PARAMS = {'umap': dict(n_neighbors=30, min_dist=0.3, random_state=0),
                 'phate': dict(knn=15, decay=40, t='auto', random_state=0)}
EXCLUDE = {'cortex': ('Subcortical', 'Cerebellum')}
REGION_SETS = ('all', 'cortex')


def edge_mask(pairs, nets, regions):
    """Edges whose two regions are both in the region set."""
    keep = ~np.isin(nets, EXCLUDE.get(regions, ()))
    return keep[pairs[:, 0]] & keep[pairs[:, 1]]


def load_inputs(tag):
    z = np.load(CH4 / 'cache' / 'edges' / f'{tag}.npz', allow_pickle=True)
    X, _ = load_transcriptome(parcellation='S456', gene_list='0.2', sort_genes='refgenome',
                              impute_strategy='mirror_interpolate', return_valid_genes=True)
    valid = ~np.isnan(X).all(1)
    region = {'raw': X[valid], 'pca': load_transcriptome(parcellation='S456', gene_list='0.2', run_PCA='95var')[valid],
              'bilinear': z['emb_blr_true'], 'smt_emb': z['emb_smt_true']}
    assert all(len(v) == len(z['networks']) for v in region.values()), 'region count mismatch'
    ig = z['ig_abs'].astype(np.float32)
    edge = {'smt_ig': ig / ig.sum(1, keepdims=True), 'smt_head': z['head_smt_true'].astype(np.float32)}
    return z, region, edge


def knn_concat(R, pairs, train, test, fc, k, chunk=128):
    """Exact kNN over concatenated edge vectors built from region vectors R; both orientations of training edges."""
    D2 = cdist(R, R, 'sqeuclidean')
    K_, L_ = pairs[train, 0], pairs[train, 1]
    fc_tr, ti = fc[train], np.flatnonzero(test)
    pred = np.empty(len(ti))
    for s in range(0, len(ti), chunk):
        i, j = pairs[ti[s:s + chunk], 0], pairs[ti[s:s + chunk], 1]
        d = np.minimum(D2[i][:, K_] + D2[j][:, L_], D2[i][:, L_] + D2[j][:, K_])
        pred[s:s + chunk] = fc_tr[np.argpartition(d, k, axis=1)[:, :k]].mean(1)
    return pred


def knn_edges(E, train, test, fc, k, symmetric=False):
    """kNN over explicit edge vectors E (P, 2T); training edges in both orientations (halves swapped) unless the
    vectors are already order-free (symmetric)."""
    if symmetric:
        _, idx = NearestNeighbors(n_neighbors=k, algorithm='brute', n_jobs=-1).fit(E[train]).kneighbors(E[test])
        return fc[train][idx].mean(1)
    T = E.shape[1] // 2
    Etr = np.vstack([E[train], np.hstack([E[train][:, T:], E[train][:, :T]])])
    _, idx = NearestNeighbors(n_neighbors=k, algorithm='brute', n_jobs=-1).fit(Etr).kneighbors(E[test])
    return np.tile(fc[train], 2)[idx].mean(1)


def stage_knn(tag, z, region, edge, k):
    pairs, split, fc, nets = z['pairs'], z['split'], z['y'].astype(np.float64), z['networks']
    rows, preds = [], {}
    for regions in REGION_SETS:
        m_rs = edge_mask(pairs, nets, regions)
        train, test = (split == 'train') & m_rs, (split == 'test') & m_rs
        pt, ft = pairs[test], fc[test]
        sets = {'all': np.ones(test.sum(), bool)}
        for n in dict.fromkeys(nets):
            sets[f'within {n}'] = (nets[pt[:, 0]] == n) & (nets[pt[:, 1]] == n)
            sets[f'touching {n}'] = (nets[pt[:, 0]] == n) | (nets[pt[:, 1]] == n)
        for space in SPACES:
            pred = (knn_edges(edge[space], train, test, fc, k, symmetric=(space == 'smt_head')) if space in EDGE_SPACES
                    else knn_concat(region[space], pairs, train, test, fc, k))
            print(f'{regions} {space}: kNN r = {pearsonr(pred, ft)[0]:.3f} ({test.sum()} test edges)', flush=True)
            preds[f'{regions}__{space}'] = pred.astype(np.float32)
            preds[f'{regions}__edges'] = np.flatnonzero(test)
            for name, m in sets.items():
                if m.sum() >= 20:
                    rows.append({'tag': tag, 'regions': regions, 'space': space, 'k': k, 'edges': name, 'n': int(m.sum()),
                                 'knn_r': pearsonr(pred[m], ft[m])[0]})
    (CH4 / 'tables').mkdir(exist_ok=True)
    out = CH4 / 'tables' / f'ch4_knn_readout_{tag}.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    np.savez_compressed(CH4 / 'cache' / f'knn_{tag}.npz', k=k, **preds)
    print(f'wrote {out}, cache/knn_{tag}.npz')


def embed(E, method):
    if method == 'umap':
        import umap
        return umap.UMAP(**METHOD_PARAMS['umap']).fit_transform(E)
    import phate
    return phate.PHATE(n_components=2, verbose=0, n_jobs=-1, **METHOD_PARAMS['phate']).fit_transform(E)


def stage_embed(tag, z, region, edge, spaces, methods, region_sets, force):
    pairs, split, nets = z['pairs'], z['split'], z['networks']
    (CH4 / 'cache' / 'embed').mkdir(parents=True, exist_ok=True)
    for method in methods:
        if method == 'phate':
            try:
                import phate  # noqa: F401
            except ImportError:
                print('phate is not importable (install into /scratch/asr655/envs/main_env/pylibs; see _torch_env.sh); skipping')
                continue
        for regions in region_sets:
            m_rs = edge_mask(pairs, nets, regions)
            rng = np.random.default_rng(SAMPLE['seed'])
            tr, te = np.flatnonzero((split == 'train') & m_rs), np.flatnonzero((split == 'test') & m_rs)
            sel = np.sort(np.concatenate([rng.choice(tr, min(SAMPLE['n_train'], len(tr)), replace=False), te]))
            params = json.dumps({**SAMPLE, **METHOD_PARAMS[method], 'regions': regions,
                                 'inputs': {k: v for k, v in json.loads(str(z['meta']))['ckpts'].items() if not k.endswith('_rep')}, 'n_edges': int(len(pairs)),
                                 'edges_sum': int(pairs.astype(np.int64).sum())}, sort_keys=True)  # invalidate if the edge set changes
            for space in spaces:
                out = CH4 / 'cache' / 'embed' / f'{tag}_{regions}_{space}_{method}.npz'
                if out.exists() and not force and str(np.load(out)['params']) == params:
                    print(f'{method} {regions} {space}: cached')
                    continue
                if space in EDGE_SPACES:
                    E = edge[space][sel]
                else:
                    Rg = region[space]
                    if Rg.shape[1] > SAMPLE['region_pca']:
                        Rg = PCA(SAMPLE['region_pca'], random_state=0).fit_transform(Rg)
                    E = np.hstack([Rg[pairs[sel, 0]], Rg[pairs[sel, 1]]])
                xy = np.asarray(embed(E, method), dtype=np.float32)
                np.savez_compressed(out, xy=xy, sel=sel, params=params)
                print(f'{method} {regions} {space}: {E.shape} -> {out.name}', flush=True)


def main(a):
    z, region, edge = load_inputs(a.tag)
    if a.stage in ('knn', 'all'):
        stage_knn(a.tag, z, region, edge, a.k)
    if a.stage in ('embed', 'all'):
        stage_embed(a.tag, z, region, edge, a.spaces, a.methods, a.regions, a.force)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tag', required=True, help='<FC|SC>_<split>')
    p.add_argument('--stage', default='all', choices=['knn', 'embed', 'all'])
    p.add_argument('--methods', nargs='+', default=['umap', 'phate'], choices=['umap', 'phate'])
    p.add_argument('--regions', nargs='+', default=list(REGION_SETS), choices=REGION_SETS)
    p.add_argument('--spaces', nargs='+', default=list(SPACES), choices=SPACES)
    p.add_argument('--k', type=int, default=20)
    p.add_argument('--force', action='store_true', help='recompute embeddings even if a cache with the same parameters exists')
    main(p.parse_args())
