"""Ch3: region x region similarity of gene expression and of full-SMT region profiles (CPU, ~2 min).

Test regions of the shared split (seed 42 fold 0; n = 114), HCP FC models, seeds A and B. One profile per region:
  expr_raw   AHBA expression, 7,380 genes (the model input), z-scored per gene
  expr_raw_nc  the same, not centred per gene: plain correlation of regions' expression vectors (classic CGE)
  expr_pca   the 95%-variance PCs of the same (27 PCs)
  bilinear   bilinear low-rank projection W x (10 per region; Ch4 baseline, same split; skipped until trained)
  ig_A/B     integrated-gradients share per 60-gene token (123 per region; f(i, j) attributed to region i's genes)
  emb_A/B    region embedding fed to the MLP head (123 tokens x 5 = 615 per region)
  attn_A/B   attention received per token, layer 1, mean of heads (123 per region)
  fc         HCP FC fingerprint: each test region's FC to the training regions (the held-out connectivity)
Similarity: z-score each feature across the test regions (PCs: centre only, keeping each PC's variance;
expr_raw_nc: no per-feature centring), then Pearson correlation between regions.

Writes full/cache/region_similarity.npz (matrices in network order + labels) and
full/tables/ch3_region_similarity.csv: per pair of matrices, Spearman rho of the upper triangles, and
rho_beyond_expr = correlation after regressing both (ranks) on expression similarity (all genes, 95% PCs, token
means), i.e. agreement not explained by transcriptomic similarity.

  python notebooks/NI_talk/03_smt_attention/scripts/summarize_regions.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _shared import paths  # noqa: E402

paths.enter_repo()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

from data.data_load import load_connectome, load_transcriptome  # noqa: E402

CH = paths.chapter_dir(3)
BILINEAR = paths.chapter_dir(4) / 'cache' / 'models' / 'FC' / 'blr_true_r42f0.pt'  # Ch4 bilinear, HCP FC, random seed 42 fold 0 (rank 10)
NET_ORDER = ['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'Default', 'Subcortical', 'Cerebellum']
MODELS = {'A': 'full_HCP_FC', 'B': 'full_HCP_FC_rep'}


def similarity(F, mode='z'):
    """Region x region Pearson similarity. mode: 'z' (z-score each feature), 'center' (centre only), 'none'."""
    if mode in ('z', 'center'):
        F = F - F.mean(0)
    if mode == 'z':
        F = F / (F.std(0) + 1e-9)
    return np.corrcoef(F)


def main():
    caches = {s: np.load(CH / 'full' / 'cache' / f'attn_{t}.npz', allow_pickle=True) for s, t in MODELS.items()}
    split, nets = caches['A']['split'], caches['A']['networks']
    if not all((c['split'] == split).all() for c in caches.values()):
        raise ValueError('models do not share the test split')
    test = split == 'test'

    X, _ = load_transcriptome(parcellation='S456', gene_list='0.2', sort_genes='refgenome',
                              impute_strategy='mirror_interpolate', return_valid_genes=True)
    valid = ~np.isnan(X).all(1)
    Xpca = load_transcriptome(parcellation='S456', gene_list='0.2', run_PCA='95var')[valid]
    X = X[valid]
    assert len(X) == len(split)

    profiles = {'expr_raw': X[test], 'expr_raw_nc': X[test], 'expr_pca': Xpca[test]}
    if BILINEAR.exists():
        W = torch.load(BILINEAR, map_location='cpu', weights_only=True)['linear.weight'].numpy()
        profiles['bilinear'] = X[test] @ W.T
    else:
        print(f'note: {BILINEAR} not trained yet; bilinear panel skipped')
    for s, z in caches.items():
        ig = np.abs(z['ig_abs'][test])
        ig /= ig.sum(-1, keepdims=True)
        profiles[f'ig_{s}'] = ig.reshape(len(ig), -1, int(z['token_size'])).sum(-1)
        profiles[f'emb_{s}'] = z['embeddings'][test]
        profiles[f'attn_{s}'] = z['attn'][test][:, 1].astype(np.float32).mean(1).mean(1)

    Y = load_connectome(parcellation='S456', dataset='HCP', measure='FC', omit_subcortical=False, hemisphere='both')
    Y = Y[caches['A']['region_true_idx']][:, caches['A']['region_true_idx']]
    profiles['fc'] = Y[test][:, split == 'train']

    net_t = nets[test]
    order = np.lexsort((np.arange(len(net_t)), [NET_ORDER.index(n) for n in net_t]))
    mode = {'expr_pca': 'center', 'expr_raw_nc': 'none'}
    sims = {k: similarity(v, mode.get(k, 'z'))[np.ix_(order, order)] for k, v in profiles.items()}
    iu = np.triu_indices(len(order), 1)
    tokmean = similarity(X[test].reshape(test.sum(), -1, 60).mean(-1))[np.ix_(order, order)]
    E = np.column_stack([np.ones(len(iu[0]))] + [rankdata(m[iu]) for m in (sims['expr_raw'], sims['expr_pca'], tokmean)])

    def resid(m):
        y = rankdata(m[iu])
        return y - E @ np.linalg.lstsq(E, y, rcond=None)[0]

    res = {k: resid(m) for k, m in sims.items() if not k.startswith('expr')}
    rows = [{'a': a, 'b': b, 'spearman_rho': spearmanr(sims[a][iu], sims[b][iu])[0],
             'rho_beyond_expr': np.corrcoef(res[a], res[b])[0, 1] if a in res and b in res else np.nan}
            for a in sims for b in sims]
    dims = {k: v.shape[1] for k, v in profiles.items()}

    (CH / 'full' / 'tables').mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(CH / 'full' / 'tables' / 'ch3_region_similarity.csv', index=False)
    np.savez_compressed(CH / 'full' / 'cache' / 'region_similarity.npz', networks=net_t[order],
                        dims=np.array([dims[k] for k in sims]), names=np.array(list(sims), dtype=object), **sims)
    R = pd.DataFrame(rows).pivot(index='a', columns='b', values='spearman_rho')
    print('rho vs raw expression:', R['expr_raw'].round(2).to_dict())
    print('seed replication: ' + ', '.join(f"{k} {R.loc[f'{k}_A', f'{k}_B']:.2f}" for k in ('ig', 'emb', 'attn')))
    P = pd.DataFrame(rows).pivot(index='a', columns='b', values='rho_beyond_expr')
    print('rho with FC:', R['fc'].round(2).to_dict())
    print('rho with FC beyond expression:', P['fc'].dropna().round(2).to_dict())
    print('wrote full/cache/region_similarity.npz, full/tables/ch3_region_similarity.csv')


if __name__ == '__main__':
    main()
