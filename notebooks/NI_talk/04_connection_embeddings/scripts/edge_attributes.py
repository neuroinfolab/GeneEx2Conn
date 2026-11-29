"""Ch4 stage `attrs` (CPU): per-edge attributes for H1 (§4c), colouring and filtering, for one TAG (<FC|SC>_<split>).

Inputs: cache/edges/<TAG>.npz (edges, target y, the models' predictions), cache/knn_<TAG>.npz (optional; absent for the
full-seed fold tags, which carry SMT true / null predictions only). Adds:
  distance (mm), interhemispheric flag, net_i / net_j
  pred_decay   global exponential distance decay fitted on training edges only (FC: NeurIPS form; SC: free amplitude)
  knn_<regions>_<space>   kNN prediction per space (test edges of that region set; NaN elsewhere)
  focal_decay, focal_res  FC only: FC split into its focal distance-decay component and the residual (descriptive; the
               focal fit uses each region's own FC)
  g1_*, pc1_*  hierarchy of the two endpoints (mean, |difference|): g1 = principal gradient of group HCP FC (diffusion
               map computed on cortex only; for SC targets too, so both share one axis); subcortex / cerebellum are
               embedded on that cortical axis (FC-weighted mean G1 of each region's top-10% cortical partners), so the
               axis itself is unchanged. pc1 = AHBA expression PC1 (cortex; NaN elsewhere). Association positive.
  cortex_i / cortex_j  endpoint is cortical (H1 cortex-only view)
  var_sd, var_mean_ind  population variability: across-subject SD and mean of the individual connectomes on the
               target's own scale family (FC: 1,090 HCP1200 individual FC; SC: 1,064 QSIRecon individual SC, log1p(w / c))
  consensus    SC only: fraction of subjects with the edge
Writes cache/edge_attrs_<TAG>.npz and tables/ch4_region_axes_<TAG>.csv.

  sbatch --export=ALL,STEP=attrs,TAG=FC_s42f3 <ch4.sbatch>     (CPU)
  python .../edge_attributes.py --tag FC_s42f3 --hierarchy-only  (login, seconds: recompute g1 / pc1 / cortex flags in
                                                                  an existing cache, leaving every other attribute as is)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import paths  # noqa: E402
import runs  # noqa: E402

paths.enter_repo()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.linalg import eigh  # noqa: E402

from _shared.decay import fit_global, predict, shared_bins  # noqa: E402
from data.data_load import load_connectome, load_coords, load_transcriptome, qsirecon_sc_dir  # noqa: E402

CH4 = paths.chapter_dir(4)
NON_CORTEX = ('Subcortical', 'Cerebellum')
IND_FC = '/scratch/asr655/neuroinformatics/GeneEx2Conn_data/HCP1200/HCP1200_fMRI/npy/'
IND_FC_UKBB = '/scratch/asr655/neuroinformatics/GeneEx2Conn_data/Penn_UKBB_data/npy/S456'  # UKBB target (individual FC)
MODELS = ('smt_true', 'smt_null', 'blr_true', 'blr_null')


def fc_gradient(F, sparsity=0.9, alpha=0.5):
    """Principal gradient of a region x region FC matrix (diffusion map of row-thresholded cosine affinity)."""
    F = F.copy()
    np.fill_diagonal(F, 0)
    F[F < np.quantile(F, sparsity, axis=1, keepdims=True)] = 0
    norm = np.linalg.norm(F, axis=1, keepdims=True)
    A = np.clip((F / norm) @ (F / norm).T, 0, None)
    d = A.sum(1)
    K = A / np.outer(d ** alpha, d ** alpha)
    d2 = K.sum(1)
    M = K / np.sqrt(np.outer(d2, d2))
    w, v = eigh(M)
    psi = v[:, ::-1] / np.sqrt(d2)[:, None]
    return psi[:, 1] * w[::-1][1]


def embed_noncortex(g, F, cortex, top=0.1):
    """Place non-cortical regions on a cortical axis: FC-weighted mean of g over each region's top-`top` positive
    cortical FC partners. Cortical values are returned unchanged."""
    out = np.array(g, float)
    Fc = F[:, cortex]
    gc = out[cortex]
    for r in np.flatnonzero(~cortex):
        w = Fc[r].copy()
        w[w < max(np.quantile(w, 1 - top), 0)] = 0
        out[r] = np.sum(w * gc) / np.sum(w) if w.sum() > 0 else np.nan
    return out


def orient(v, nets, low=('Vis', 'SomMot'), high=('Default',)):
    """Sign so that association (Default) sits above sensorimotor (Vis, SomMot)."""
    return v if np.nanmean(v[np.isin(nets, high)]) > np.nanmean(v[np.isin(nets, low)]) else -v


def individual_stats(base, ti, tj):
    """Across-subject SD and mean of individual connectomes (subjects x upper triangle) for edges (ti, tj)."""
    tri = np.load(base + '/upper_triangle_index_map.npy', allow_pickle=True).item()
    cols = np.array([tri[(min(p, q), max(p, q))] for p, q in zip(ti, tj)])
    ind = np.load(base + '/connectomes_upper.npy', mmap_mode='r')
    sd, mean = np.empty(len(cols), np.float32), np.empty(len(cols), np.float32)
    order = np.argsort(cols)
    for s in range(0, len(cols), 8192):
        sel = order[s:s + 8192]
        block = np.asarray(ind[:, cols[sel]], dtype=np.float32)
        sd[sel], mean[sel] = np.nanstd(block, axis=0), np.nanmean(block, axis=0)
    return sd, mean, ind.shape[0]


def hierarchy(tag, true_idx, nets, labels, i, j, split_region):
    """S-A axis (FC G1, computed on cortex; subcortex / cerebellum embedded on it) and AHBA PC1 (cortex), per edge."""
    X, _ = load_transcriptome(parcellation='S456', gene_list='0.2', sort_genes='refgenome',
                              impute_strategy='mirror_interpolate', return_valid_genes=True)
    X = X[~np.isnan(X).all(1)]
    cortex = ~np.isin(nets, NON_CORTEX)
    F = load_connectome(parcellation='S456', dataset='HCP', measure='FC', omit_subcortical=False, hemisphere='both')[true_idx][:, true_idx]
    g1 = np.full(len(nets), np.nan)
    g1[cortex] = fc_gradient(F[np.ix_(cortex, cortex)])
    Xc = X[cortex]
    Xz = (Xc - Xc.mean(0)) / (Xc.std(0) + 1e-9)
    pc1 = np.full(len(nets), np.nan)
    pc1[cortex] = np.linalg.svd(Xz - Xz.mean(0), full_matrices=False)[0][:, 0]
    g1, pc1 = orient(g1, nets), orient(pc1, nets)
    print(f'region axes: corr(FC G1, AHBA PC1) = {np.corrcoef(g1[cortex], pc1[cortex])[0, 1]:.2f}', flush=True)
    g1 = embed_noncortex(g1, F, cortex)
    for n in NON_CORTEX:
        print(f'  G1 embedded, {n}: mean {np.nanmean(g1[nets == n]):+.3f} (cortex range {g1[cortex].min():+.3f} .. {g1[cortex].max():+.3f})')
    out = {'cortex_i': cortex[i], 'cortex_j': cortex[j]}
    for name, v in (('g1', g1), ('pc1', pc1)):
        out[f'{name}_mean'] = ((v[i] + v[j]) / 2).astype(np.float32)
        out[f'{name}_diff'] = np.abs(v[i] - v[j]).astype(np.float32)
    (CH4 / 'tables').mkdir(exist_ok=True)
    pd.DataFrame({'label': labels, 'network': nets, 'split': split_region, 'fc_g1': g1, 'ahba_pc1': pc1}).to_csv(
        CH4 / 'tables' / f'ch4_region_axes_{tag}.csv', index=False)
    return out


def main(a):
    tag = a.tag
    target = tag.split('_', 1)[0]
    z = dict(np.load(CH4 / 'cache' / 'edges' / f'{tag}.npz', allow_pickle=True))
    meta = json.loads(str(z['meta']))
    true_idx = z['region_true_idx']
    pairs, split, y, nets, labels = z['pairs'], z['split'], z['y'].astype(np.float64), z['networks'], z['labels']
    i, j = pairs[:, 0], pairs[:, 1]
    if a.hierarchy_only:
        f = CH4 / 'cache' / f'edge_attrs_{tag}.npz'
        old = dict(np.load(f, allow_pickle=True))
        assert np.array_equal(old['pairs'], pairs), 'edge cache and attribute cache disagree'
        old.update(hierarchy(tag, true_idx, nets, labels, i, j, z['split_region']))
        np.savez_compressed(f, **old)
        print(f'updated hierarchy in cache/edge_attrs_{tag}.npz, tables/ch4_region_axes_{tag}.csv')
        return
    train = split == 'train'
    out = {'pairs': pairs, 'split': split, 'y': y.astype(np.float32),
           **{f'pred_{m}': z[f'pred_{m}'] for m in MODELS if f'pred_{m}' in z}, **{k: z[k] for k in z if k.startswith('pexist_')}}

    # geometry
    C = load_coords(parcellation='S456', omit_subcortical=False, hemisphere='both')[true_idx]
    out['distance'] = np.linalg.norm(C[i] - C[j], axis=1).astype(np.float32)
    hemi = np.array([lab[:2] if lab[:3] in ('LH_', 'RH_') else 'none' for lab in labels])
    out['interhemispheric'] = (hemi[i] != hemi[j]) & (hemi[i] != 'none') & (hemi[j] != 'none')
    out['net_i'], out['net_j'] = nets[i], nets[j]

    # spatial-only predictor: global exponential decay fitted on training edges
    d = out['distance'].astype(np.float64)
    is_fc = runs.measure(target) == 'FC'  # HCP FC or UKBB FC
    form = 'exp' if is_fc else 'exp_amp'
    g = fit_global(d[train], y[train], shared_bins(d[train]), form)
    out['pred_decay'] = predict(form, g['params'], d).astype(np.float32)
    lam = float(g['params'][list(g['names']).index('SA_lambda')])
    print(f"global decay ({form}) on training edges: lambda {lam:.1f} mm, R2 (bins) {g['r2_bins']:.2f}", flush=True)

    # kNN predictions per space (test edges of each region set)
    kf = CH4 / 'cache' / f'knn_{tag}.npz'  # absent for full-seed fold tags (no edge spaces)
    kz = np.load(kf) if kf.exists() else None
    for key in (kz.files if kz is not None else []):
        if key.endswith('__edges') or key == 'k':
            continue
        regions, space = key.split('__')
        full = np.full(len(pairs), np.nan, dtype=np.float32)
        full[kz[f'{regions}__edges']] = kz[key]
        out[f'knn_{regions}_{space}'] = full

    # focal decay split (HCP FC only; descriptive)
    if target == 'FC':
        Fd = load_connectome(parcellation='S456', dataset='HCP', measure='FC_FOCAL_DECAY', omit_subcortical=False, hemisphere='both')
        Fd = Fd[true_idx][:, true_idx]
        out['focal_decay'] = Fd[i, j].astype(np.float32)
        out['focal_res'] = (y - Fd[i, j]).astype(np.float32)

    out.update(hierarchy(tag, true_idx, nets, labels, i, j, z['split_region']))

    # population variability of the target
    base = {'FC': IND_FC, 'UKBB': IND_FC_UKBB}.get(target) or qsirecon_sc_dir('S456', meta['target'])
    out['var_sd'], out['var_mean_ind'], n_sub = individual_stats(base, true_idx[i], true_idx[j])
    print(f'individual {target}: {n_sub} subjects; corr(group y, mean individual) = {np.corrcoef(y, out["var_mean_ind"])[0, 1]:.3f}', flush=True)
    if target == 'SC':
        cons = np.load(base + '/consensus_frac.npy')
        out['consensus'] = cons[true_idx[i], true_idx[j]].astype(np.float32)

    np.savez_compressed(CH4 / 'cache' / f'edge_attrs_{tag}.npz', meta=json.dumps(
        {**meta, 'decay_form': form, 'decay_lambda': lam, 'decay_r2_bins': float(g['r2_bins']), 'n_subjects': n_sub}), **out)
    print(f'wrote cache/edge_attrs_{tag}.npz, tables/ch4_region_axes_{tag}.csv')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tag', required=True, help='<FC|SC>_<split>')
    p.add_argument('--hierarchy-only', action='store_true', help='recompute g1 / pc1 / cortex flags in an existing cache')
    main(p.parse_args())
