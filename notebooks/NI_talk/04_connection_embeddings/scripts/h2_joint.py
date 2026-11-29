"""Ch4 H2b (§4c): does the training target reshape the representations? Joint FC-SC edge spaces per model (CPU, minutes).

Per split, for raw expression (control: identical for both targets), bilinear (rank 10) and SMT (615 per region), true
and spin-null models, on held-out test edges (cache/edges/FC_<split>.npz and SC_<split>.npz):
  alignment   SC-model region embeddings are mapped onto the FC model's by orthogonal Procrustes fitted on training
              regions only (each side centred, scaled and, above 50 dims, reduced to 50 PCs on training regions)
  divergence  per test edge, aligned distance between its FC-model and SC-model edge vectors
              sqrt(|h_i^FC - Q h_i^SC|^2 + |h_j^FC - Q h_j^SC|^2), in units of the median FC-model edge norm
  overlap     rotation-free: Jaccard overlap of the edge's 20 nearest test edges in the FC-model space and in the
              SC-model space (concatenated distances, both orientations); 1 = same neighbourhood
  regions     Spearman correlation of the test-region x test-region similarity (cosine) matrices of the two models (RSA)
  decoder     smt_head: the SMT decoder's last hidden layer per edge (128, both pair orders averaged); aligned on
              training edges, compared on test edges (no region RSA)
  across      SMT vs bilinear (same target): neighbourhood overlap only (different dims)
  init        control: each true model vs its init-seed replicate (same target, split, tuned hyperparameters); the
              same-target divergence is training noise, the floor for reading FC vs SC as target-driven
Joint embedding: one UMAP of both models' test-edge vectors (FC-model and aligned SC-model; region vectors reduced to
50 PCs fitted on both), FC <-> SC pairs of a random subset linked.

Outputs: figures/h2_joint/ch4_h2_joint_<split>.png, ch4_h2_divergence_<split>.png; cache/h2_joint_<split>.npz
(per-edge divergence and overlap); tables/h2_summary_<split>.csv, h2_edgetypes_<split>.csv.

  python notebooks/NI_talk/04_connection_embeddings/scripts/h2_joint.py [--splits r42f0 s42f3]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import paths  # noqa: E402
import runs  # noqa: E402

paths.enter_repo()
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.linalg import orthogonal_procrustes  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from _shared.style import use_style  # noqa: E402
from data.data_load import load_transcriptome  # noqa: E402

CH4 = paths.chapter_dir(4)
OUT = CH4 / 'figures' / 'h2_joint'
SPACES = {'raw': 'Gene expression', 'blr': 'Bilinear (rank 10)', 'smt': 'SMT embedding (615)', 'smt_head': 'SMT decoder, last layer (128)'}
EDGE_LEVEL = ('smt_head',)  # per-edge vectors (head_smt_<variant> in the edge cache), not region embeddings
SPLIT_LABEL = {'r42f0': 'random split', 's42f3': 'spatial split'}
NET_ORDER = ['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'Default', 'Subcortical', 'Cerebellum']
K = 20
N_LINKS = 300


def load_split(split):
    zf = np.load(CH4 / 'cache' / 'edges' / f'FC_{split}.npz', allow_pickle=True)
    zs = np.load(CH4 / 'cache' / 'edges' / f'SC_{split}.npz', allow_pickle=True)
    assert np.array_equal(zf['region_true_idx'], zs['region_true_idx']) and np.array_equal(zf['split_region'], zs['split_region']), 'FC and SC regions differ'
    assert np.array_equal(zf['pairs'], zs['pairs']), 'FC and SC edges differ'
    X, _ = load_transcriptome(parcellation='S456', gene_list='0.2', sort_genes='refgenome', impute_strategy='mirror_interpolate', return_valid_genes=True)
    X = X[~np.isnan(X).all(1)]
    return zf, zs, X


def procrustes(A, B, train, k=50):
    """Map B onto A with an orthogonal Q fitted on training rows; both centred and scaled on training rows. Spaces wider
    than k are first reduced to k PCs fitted on training rows (Q is underdetermined when dims > training regions)."""
    def norm(M):
        M = M - M[train].mean(0)
        if M.shape[1] > k:
            M = M @ np.linalg.svd(M[train], full_matrices=False)[2][:k].T
        return M / np.linalg.norm(M[train])
    A, B = norm(A), norm(B)
    Q, _ = orthogonal_procrustes(B[train], A[train])
    return A, B @ Q


def edge_dist(R, P):
    """Concatenated-edge squared distances between edges P (n, 2) from region vectors R, both orientations."""
    D = cdist(R, R, 'sqeuclidean')
    i, j = P[:, 0], P[:, 1]
    return np.minimum(D[i][:, i] + D[j][:, j], D[i][:, j] + D[j][:, i])


def knn_sets(R, P):
    d = edge_dist(R, P)
    np.fill_diagonal(d, np.inf)
    return np.argpartition(d, K, axis=1)[:, :K]


def jaccard(a, b):
    return np.array([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(a, b)])


def rsa(A, B, test):
    def sim(M):
        M = M[test] - M[test].mean(0)
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
        return M @ M.T
    iu = np.triu_indices(test.sum(), 1)
    return spearmanr(sim(A)[iu], sim(B)[iu])[0]


def edge_compare(A, B, train_e, te):
    """Edge-level spaces: Procrustes on training edges (full dims), divergence and native-space kNN overlap on test edges."""
    from sklearn.neighbors import NearestNeighbors
    Af, Bs = procrustes(A, B, train_e, k=A.shape[1])
    div = np.linalg.norm(Af[te] - Bs[te], axis=1) / np.median(np.linalg.norm(Af[te], axis=1))
    nn = lambda M: NearestNeighbors(n_neighbors=K + 1).fit(M[te]).kneighbors(M[te])[1][:, 1:]
    return Af[te], Bs[te], div, jaccard(nn(A), nn(B))


def analyse(split):
    zf, zs, X = load_split(split)
    train_r = zf['split_region'] == 'train'
    test_r = ~train_r
    te = zf['split'] == 'test'
    P = zf['pairs'][te]
    res, rows, emb = {}, [], {}
    for variant in ('true', 'null'):
        for sp in SPACES:
            if sp in EDGE_LEVEL:
                tr_e = zf['split'] == 'train'
                Ef, Es, div, ov = edge_compare(zf[f'head_smt_{variant}'].astype(np.float64), zs[f'head_smt_{variant}'].astype(np.float64), tr_e, te)
                key = f'{sp}_{variant}'
                res[f'div_{key}'], res[f'overlap_{key}'] = div.astype(np.float32), ov.astype(np.float32)
                rows.append({'split': split, 'space': sp, 'variant': variant, 'median_divergence': float(np.median(div)),
                             'mean_overlap': float(ov.mean()), 'rsa_regions': np.nan, 'n_test_edges': len(P)})
                if variant == 'true':
                    emb[sp] = (Ef, Es)
                print(f'{split} {key}: divergence {np.median(div):.3f}, kNN overlap {ov.mean():.3f}', flush=True)
                continue
            if sp == 'raw':
                if variant == 'null':
                    continue
                A, B = X, X
            else:
                A, B = zf[f'emb_{sp}_{variant}'], zs[f'emb_{sp}_{variant}']
            fin = np.isfinite(A).all(1) & np.isfinite(B).all(1)  # null embeddings: NaN for the region without spun expression
            Af, Bs = procrustes(A, B, train_r & fin)
            dr = np.linalg.norm(Af - Bs, axis=1)
            div = np.sqrt(dr[P[:, 0]] ** 2 + dr[P[:, 1]] ** 2)
            scale = np.median(np.sqrt(np.sum(Af[P[:, 0]] ** 2, 1) + np.sum(Af[P[:, 1]] ** 2, 1)))
            ov = jaccard(knn_sets(A, P), knn_sets(B, P))
            key = f'{sp}_{variant}'
            res[f'div_{key}'], res[f'overlap_{key}'] = (div / scale).astype(np.float32), ov.astype(np.float32)
            rows.append({'split': split, 'space': sp, 'variant': variant, 'median_divergence': float(np.median(div / scale)),
                         'mean_overlap': float(ov.mean()), 'rsa_regions': float(rsa(A, B, test_r & fin)), 'n_test_edges': len(P)})
            if variant == 'true':
                emb[sp] = (Af, Bs)
            print(f'{split} {key}: divergence {np.median(div / scale):.3f}, kNN overlap {ov.mean():.3f}, RSA {rows[-1]["rsa_regions"]:.3f}', flush=True)
    for tgt, z in (('FC', zf), ('SC', zs)):  # across models, same target
        ov = jaccard(knn_sets(z['emb_smt_true'], P), knn_sets(z['emb_blr_true'], P))
        res[f'overlap_smt_vs_blr_{tgt}'] = ov.astype(np.float32)
        rows.append({'split': split, 'space': f'smt vs blr ({tgt})', 'variant': 'true', 'mean_overlap': float(ov.mean()), 'n_test_edges': len(P)})
    for tgt, z in (('FC', zf), ('SC', zs)):  # init control: same target, same split, init_seed 1 (training noise floor)
        if 'head_smt_rep' in z:
            _, _, div, ov = edge_compare(z['head_smt_true'].astype(np.float64), z['head_smt_rep'].astype(np.float64), z['split'] == 'train', te)
            res[f'div_smt_head_init{tgt}'], res[f'overlap_smt_head_init{tgt}'] = div.astype(np.float32), ov.astype(np.float32)
            rows.append({'split': split, 'space': 'smt_head', 'variant': f'init {tgt}', 'median_divergence': float(np.median(div)),
                         'mean_overlap': float(ov.mean()), 'rsa_regions': np.nan, 'n_test_edges': len(P)})
            print(f'{split} smt_head init control {tgt}: divergence {np.median(div):.3f}, kNN overlap {ov.mean():.3f}', flush=True)
        for sp in ('blr', 'smt'):
            if f'emb_{sp}_rep' not in z:
                continue
            A, B = z[f'emb_{sp}_true'], z[f'emb_{sp}_rep']
            Af, Bs = procrustes(A, B, train_r)
            dr = np.linalg.norm(Af - Bs, axis=1)
            scale = np.median(np.sqrt(np.sum(Af[P[:, 0]] ** 2, 1) + np.sum(Af[P[:, 1]] ** 2, 1)))
            div = np.sqrt(dr[P[:, 0]] ** 2 + dr[P[:, 1]] ** 2) / scale
            ov = jaccard(knn_sets(A, P), knn_sets(B, P))
            res[f'div_{sp}_init{tgt}'], res[f'overlap_{sp}_init{tgt}'] = div.astype(np.float32), ov.astype(np.float32)
            rows.append({'split': split, 'space': sp, 'variant': f'init {tgt}', 'median_divergence': float(np.median(div)),
                         'mean_overlap': float(ov.mean()), 'rsa_regions': float(rsa(A, B, test_r)), 'n_test_edges': len(P)})
            print(f'{split} {sp} init control {tgt}: divergence {np.median(div):.3f}, kNN overlap {ov.mean():.3f}, RSA {rows[-1]["rsa_regions"]:.3f}', flush=True)
    return zf, zs, P, res, pd.DataFrame(rows), emb


def edge_types(split, zf, zs, P, res):
    A = np.load(CH4 / 'cache' / f'edge_attrs_SC_{split}.npz', allow_pickle=True)
    te = A['split'] == 'test'
    assert np.array_equal(A['pairs'][te], P)
    nets = zf['networks']
    groups = {'distance': pd.cut(A['distance'][te], [0, 30, 60, 90, 300], labels=['<30 mm', '30-60', '60-90', '>90']).astype(str),
              'hemisphere': np.where(A['interhemispheric'][te], 'inter', 'intra'),
              'SC exists (consensus >= 0.5)': np.where(A['consensus'][te] >= 0.5, 'yes', 'no'),
              'network pair': np.array(['-'.join(sorted((nets[a], nets[b]), key=NET_ORDER.index)) for a, b in P])}
    rows = []
    for gname, g in groups.items():
        for lev in np.unique(g):
            m = g == lev
            if m.sum() < 20:
                continue
            row = {'split': split, 'grouping': gname, 'level': lev, 'n': int(m.sum())}
            for sp in ('blr', 'smt', 'smt_head'):
                for v in ('true', 'null'):
                    row[f'div_{sp}_{v}'] = float(np.median(res[f'div_{sp}_{v}'][m]))
                    row[f'overlap_{sp}_{v}'] = float(res[f'overlap_{sp}_{v}'][m].mean())
            rows.append(row)
    return pd.DataFrame(rows), groups


def fig_joint(split, emb, res, P, groups, seed=0):
    import umap
    fig, axes = plt.subplots(len(SPACES), 3, figsize=(24, 7.4 * len(SPACES)), constrained_layout=True)
    rng = np.random.default_rng(seed)
    link = rng.choice(len(P), min(N_LINKS, len(P)), replace=False)
    for r, (sp, name) in enumerate(SPACES.items()):
        Af, Bs = emb[sp]
        R = np.vstack([Af, Bs])
        if R.shape[1] > 50:
            R = PCA(50, random_state=0).fit_transform(R)
        n = len(Af)
        if sp in EDGE_LEVEL:  # already one vector per test edge
            Ef, Es = R[:n], R[n:]
        else:
            Ef = np.hstack([R[:n][P[:, 0]], R[:n][P[:, 1]]])
            Es = np.hstack([R[n:][P[:, 0]], R[n:][P[:, 1]]])
        xy = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(np.vstack([Ef, Es]))
        f, s = xy[:len(P)], xy[len(P):]
        ax = axes[r, 0]
        for k in link:
            ax.plot([f[k, 0], s[k, 0]], [f[k, 1], s[k, 1]], color='k', lw=0.3, alpha=0.3)
        ax.scatter(*f.T, s=4, color='#D55E00', alpha=0.5, label='FC-trained', rasterized=True)
        ax.scatter(*s.T, s=4, color='#0072B2', alpha=0.5, label='SC-trained (aligned)', rasterized=True)
        ax.set_title(f'{name}: joint UMAP of held-out edges', fontsize=17)
        ax.legend(fontsize=13, markerscale=4, loc='upper right')
        div = res[f'div_{sp}_true']
        ax = axes[r, 1]
        sc = ax.scatter(*f.T, c=div, cmap='magma_r', s=5, vmin=0, vmax=np.quantile(div, 0.98) if div.max() > 0 else 1, rasterized=True)
        fig.colorbar(sc, ax=ax, shrink=0.7, label='FC-SC divergence')
        ax.set_title(f'FC-model positions coloured by FC-SC divergence\nmedian {np.median(div):.2f}', fontsize=17)
        ax = axes[r, 2]
        ov = res[f'overlap_{sp}_true']
        sc = ax.scatter(*f.T, c=ov, cmap='viridis', s=5, vmin=0, vmax=1, rasterized=True)
        fig.colorbar(sc, ax=ax, shrink=0.7, label='kNN overlap (FC vs SC model)')
        ax.set_title(f'Neighbourhood overlap (rotation-free)\nmean {ov.mean():.2f}', fontsize=17)
        for ax in axes[r]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f'Does the target reshape the representation? FC- vs SC-trained models, {SPLIT_LABEL[split]}', fontsize=21)
    return fig


def fig_divergence(split, res, S, T):
    fig, axes = plt.subplots(1, 4, figsize=(40, 7.5), constrained_layout=True, gridspec_kw={'width_ratios': [2, 1, 1, 1]})
    ax = axes[0]
    labels, data, colors = [], [], []
    for sp, c in (('raw', '#9E9E9E'), ('blr', '#3775BA'), ('smt', '#B64342'), ('smt_head', '#7A1F1F')):
        for v in (('true',) if sp == 'raw' else ('true', 'null', 'initFC', 'initSC')):
            if f'overlap_{sp}_{v}' not in res:
                continue
            name = {'true': 'FC vs SC', 'null': 'FC vs SC\nnull', 'initFC': 'FC vs FC\ninit', 'initSC': 'SC vs SC\ninit'}[v]
            labels.append(f'{sp}\n{name}' if sp != 'raw' else 'raw'); data.append(res[f'overlap_{sp}_{v}'])
            colors.append(c if v == 'true' else '#DDDDDD' if v == 'null' else '#F2D59A')
    parts = ax.violinplot(data, showmedians=True, widths=0.8)
    for pc, c in zip(parts['bodies'], colors):
        pc.set_facecolor(c); pc.set_alpha(0.85)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=11)
    ax.set_ylabel('kNN overlap between two models')
    ax.set_title('Same neighbours? FC vs SC target, against the init-seed floor (sand)', fontsize=16)
    for k, (gname, ax) in enumerate(zip(['distance', 'SC exists (consensus >= 0.5)', 'hemisphere'], axes[1:3].tolist() + [None])):
        if ax is None:
            break
        t = T[T.grouping == gname]
        x = np.arange(len(t))
        for off, (col, c, lab) in zip((-0.3, -0.1, 0.1, 0.3), (('overlap_smt_true', '#B64342', 'SMT'), ('overlap_smt_null', '#E8A0A0', 'SMT null'),
                                                              ('overlap_blr_true', '#3775BA', 'Bilinear'), ('overlap_blr_null', '#A0C0E8', 'Bilinear null'))):
            ax.bar(x + off, t[col], 0.2, color=c, label=lab)
        ax.set_xticks(x, t.level, fontsize=13)
        ax.set_ylabel('mean kNN overlap')
        ax.set_title(f'By {gname}', fontsize=16)
        ax.legend(fontsize=12)
    t = T[T.grouping == 'network pair']
    nets = [n for n in NET_ORDER if any(n in lv.split('-') for lv in t.level)]
    M = np.full((len(nets), len(nets)), np.nan)
    for _, row in t.iterrows():
        a, b = row.level.split('-')
        M[nets.index(a), nets.index(b)] = M[nets.index(b), nets.index(a)] = 1 - row.overlap_smt_true
    ax = axes[3]
    im = ax.imshow(M, cmap='magma_r')
    ax.set_xticks(range(len(nets)), nets, rotation=45, ha='right', fontsize=13)
    ax.set_yticks(range(len(nets)), nets, fontsize=13)
    fig.colorbar(im, ax=ax, shrink=0.7, label='1 - kNN overlap (SMT)')
    ax.set_title('Where the SMT diverges most (network pairs)', fontsize=16)
    s = S[S.variant == 'true'].set_index('space')
    fig.suptitle(f'{SPLIT_LABEL[split]}: FC vs SC representations. Region RSA: raw {s.loc["raw", "rsa_regions"]:.2f}, '
                 f'bilinear {s.loc["blr", "rsa_regions"]:.2f}, SMT {s.loc["smt", "rsa_regions"]:.2f}', fontsize=20)
    return fig


def main(a):
    use_style('slides')
    OUT.mkdir(parents=True, exist_ok=True)
    for split in a.splits:
        if not all((CH4 / 'cache' / 'edges' / f'{t}_{split}.npz').exists() for t in runs.TARGETS):
            print(f'{split}: FC and SC edge caches needed; skipping')
            continue
        zf, zs, P, res, S, emb = analyse(split)
        T, groups = edge_types(split, zf, zs, P, res)
        S.to_csv(CH4 / 'tables' / f'h2_summary_{split}.csv', index=False)
        T.to_csv(CH4 / 'tables' / f'h2_edgetypes_{split}.csv', index=False)
        np.savez_compressed(CH4 / 'cache' / f'h2_joint_{split}.npz', pairs=P, **res)
        for name, fig in ((f'ch4_h2_divergence_{split}', fig_divergence(split, res, S, T)), (f'ch4_h2_joint_{split}', fig_joint(split, emb, res, P, groups))):
            fig.savefig(OUT / f'{name}.png', dpi=200); plt.close(fig)
        print(S.round(3).to_string(index=False))
    print(f'wrote {OUT}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--splits', nargs='+', default=list(runs.SPLITS))
    main(p.parse_args())
