"""Ch4 stage `edges` (GPU): per-edge features of the four cached models of one (target, split) (runs.py, §4c).

Edges: unordered region pairs i < j within the training regions and within the held-out test regions of the split;
train-test pairs are left out. Null models (spin, trained on the same train / test regions with split_from_true) see the
spun expression of the seed-42 brain by region identity; the region the spin leaves unsampled is left out of every edge. Writes
cache/edges/<TAG>.npz (TAG = <FC|SC>_<split>):
  pairs (P, 2) valid-region indices, split ('train' | 'test'), y (P,) target, networks (N,), labels (N,), split_region (N,),
  region_true_idx (N,) parcellation index of each valid region
  pred_<smt|blr>_<true|null|rep> (P,) each model's prediction (SMT: strength output); rep = init-seed replicate of the
                                     true model (same split and tuned hyperparameters; present once trained)
  pexist_smt_<true|null> (P,)        SC only: the two-head SMT's existence probability
  head_smt_<variant> (P, 128)        SMT decoder's last hidden layer (input of the linear readout), mean of both pair
                                     orders: the SMT's own edge representation (same 128 dims for every SMT)
  emb_<smt|blr>_<true|null> (N, D)   region embeddings: SMT encoder output (123 tokens x 5 = 615; the head input),
                                     BLR projection W x (rank 10)
  ig_abs, ig_signed (P, 246)         true SMT: IG of f([x_i, x_j]) from (b, b), b = train-region mean, summed per
                                     60-gene token, region i's 123 tokens first; ig_completeness, ig_delta (P,)
Reuses an existing cache when its checkpoints are unchanged (--force recomputes).
--preds-only (full-seed fold tags, runs.py 24-47): SMT true / null predictions (+ SC pexist) only; no BLR, embeddings,
decoder heads or IG (those serve H2 / Ch3 on the two representative splits).

  sbatch --export=ALL,STEP=edges,TAG=FC_r42f0 --gres=gpu:1 --cpus-per-task=4 --mem=64G --time=0:50:00 <ch4.sbatch>
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import paths  # noqa: E402
import runs  # noqa: E402

CH3, CH4 = paths.chapter_dir(3), paths.chapter_dir(4)
sys.path.insert(0, str(CH3 / 'scripts'))
from extract_attention import build  # noqa: E402  (also enters the repo root)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import pearsonr  # noqa: E402

from models.metrics.attribution import edge_integrated_gradients  # noqa: E402
from sim.sim import MODEL_CLASSES  # noqa: E402
from sim.sim_utils import load_best_parameters  # noqa: E402
from data.data_load import load_transcriptome  # noqa: E402

SCRIPTS = CH4 / 'scripts'


def within_pairs(idx):
    idx = np.sort(idx)
    a, b = np.triu_indices(len(idx), 1)
    return np.stack([idx[a], idx[b]], axis=1)


def parse_tag(tag):
    target, split = tag.split('_', 1)
    return target, split


def load_model(model, target, split, null, input_dim):
    m = runs.MODELS[model]
    cfg = load_best_parameters(str(SCRIPTS / m['sweep'][target]), input_dim=input_dim)  # architecture is fixed in the sweep
    net = MODEL_CLASSES[m['model_type']](**cfg).to('cuda')
    ckpt = runs.model_path(model, target, split, null)
    net.load_state_dict(torch.load(ckpt, map_location='cuda'))
    return net.eval(), ckpt


@torch.no_grad()
def predict(net, model, X, pairs, batch=8192):
    X = torch.as_tensor(X, dtype=torch.float32, device='cuda')
    pred, pex = [], []
    for s in range(0, len(pairs), batch):
        p = torch.as_tensor(pairs[s:s + batch], device='cuda')
        x = torch.cat([X[p[:, 0]], X[p[:, 1]]], dim=1)
        if model == 'smt':
            pred.append(net(x, torch.zeros(len(x), 6, device='cuda'), torch.zeros(len(x), dtype=torch.long, device='cuda')).float().cpu())
            if net.exist_layer is not None:
                pex.append(torch.sigmoid(net.exist_logit.float()).cpu())
        else:
            pred.append(net(x).float().cpu())
    return torch.cat(pred).numpy(), (torch.cat(pex).numpy() if pex else None)


@torch.no_grad()
def head_features(net, X, pairs, batch=8192):
    """SMT decoder: last hidden layer (deep_layers output, the input of the linear readout), mean of both pair orders."""
    X = torch.as_tensor(X, dtype=torch.float32, device='cuda')
    grab = {}
    hook = net.deep_layers.register_forward_hook(lambda mod, inp, out: grab.__setitem__('h', out))
    z6, out = None, []
    for s in range(0, len(pairs), batch):
        p = torch.as_tensor(pairs[s:s + batch], device='cuda')
        z6 = torch.zeros(len(p), 6, device='cuda'); zi = torch.zeros(len(p), dtype=torch.long, device='cuda')
        h = 0
        for a_, b_ in ((0, 1), (1, 0)):
            net(torch.cat([X[p[:, a_]], X[p[:, b_]]], dim=1), z6, zi)
            h = h + grab['h'].float() / 2
        out.append(h.cpu())
    hook.remove()
    return torch.cat(out).numpy()


@torch.no_grad()
def region_embedding(net, model, X):
    X = torch.as_tensor(X, dtype=torch.float32, device='cuda')
    if model == 'blr':
        return (X @ net.linear.weight.T).cpu().numpy()
    enc = getattr(net.encoder, '_orig_mod', net.encoder)
    return torch.cat([enc(X[s:s + 64]).float().cpu() for s in range(0, len(X), 64)]).numpy()


def main(a):
    target, split = parse_tag(a.tag)
    cv_type, seed, fold = runs.ALL_SPLITS[split]
    out = CH4 / 'cache' / 'edges' / f'{a.tag}.npz'
    variants = list(runs.NULLS) + (['rep'] if all(Path(runs.preds_path(m, target, split, 'rep')).exists() for m in runs.MODELS) else [])
    models = ['smt'] if a.preds_only else list(runs.MODELS)
    if a.preds_only:
        variants = list(runs.NULLS)
    ckpts = {f'{m}_{n}': runs.model_path(m, target, split, n) for m in models for n in variants}
    if out.exists() and not a.force and json.loads(str(np.load(out, allow_pickle=True)['meta'])).get('ckpts') == ckpts:
        print(f'{out} is up to date; skipping (--force to recompute)')
        return
    base = yaml.safe_load(open(SCRIPTS / 'models.yml'))
    sim = build(base, runs.measure(target), cv_type, seed, runs.dataset(target))  # UKBB: UKBB FC, same regions / splits
    train_idx, test_idx = list(sim.cv_obj.split(sim.X, sim.Y))[fold]
    true_idx = np.array([sim.valid2true_index_mapping[k] for k in range(len(sim.X))])
    # Null models: spun expression taken by region identity (the null runs were trained with split_from_true, i.e. on the
    # same train / test regions). Spinning moves the unsampled region, so one region has no spun expression: edges are
    # restricted to regions present in both, and that region's null embedding is NaN.
    Xn_full = load_transcriptome(parcellation=base['parcellation'], omit_subcortical=base['omit_subcortical'], gene_list=base['gene_list'],
                                 hemisphere=base['hemisphere'], impute_strategy=base['impute_strategy'], sort_genes=base['sort_genes'],
                                 null_model='spin', random_seed=seed)
    Xs = {'true': sim.X, 'null': Xn_full[true_idx], 'rep': sim.X}  # rep: init-seed replicate of the true model
    both = ~np.isnan(Xs['null']).all(1)
    assert not np.allclose(sim.X[both], Xs['null'][both]), 'null expression equals true expression'
    dropped = true_idx[~both].tolist()
    train_idx, test_idx = train_idx[both[train_idx]], test_idx[both[test_idx]]
    print(f'regions without spun expression (dropped from edges): {dropped}', flush=True)

    tr, te = within_pairs(train_idx), within_pairs(test_idx)
    pairs = np.vstack([tr, te])
    split_e = np.array(['train'] * len(tr) + ['test'] * len(te))
    y = sim.Y[pairs[:, 0], pairs[:, 1]].astype(np.float32)
    split_r = np.full(len(sim.X), 'train', dtype=object)
    split_r[test_idx] = 'test'
    print(f'{a.tag}: {len(pairs)} edges ({len(tr)} train-train, {len(te)} test-test)', flush=True)

    res, nets, rs = {}, {}, {}
    for m in models:
        for n in variants:
            X = np.nan_to_num(Xs[n])  # NaN rows (no spun expression) never enter an edge; embeddings reset to NaN below
            net, _ = load_model(m, target, split, n, 2 * X.shape[1])
            nets[f'{m}_{n}'] = net
            pred, pex = predict(net, m, X, pairs)
            res[f'pred_{m}_{n}'] = pred.astype(np.float32)
            if pex is not None:
                res[f'pexist_{m}_{n}'] = pex.astype(np.float32)
            if not a.preds_only:
                emb = region_embedding(net, m, X).astype(np.float32)
                emb[np.isnan(Xs[n]).all(1)] = np.nan
                res[f'emb_{m}_{n}'] = emb
                if m == 'smt':
                    res[f'head_smt_{n}'] = head_features(net, X, pairs).astype(np.float16)
            t = split_e == 'test'
            rs[f'{m}_{n}'] = float(pearsonr(pred[t], y[t])[0])
            print(f'{m} {n}: test r {rs[f"{m}_{n}"]:.3f}', flush=True)

    ig = {} if a.preds_only else edge_integrated_gradients(nets['smt_true'], sim.X, pairs, baseline=sim.X[train_idx].mean(axis=0), steps=a.steps, token_size=60)
    rel = float(ig['completeness'].mean() / ig['delta'].mean()) if ig else None
    if ig:
        print(f'edge IG {ig["abs"].shape}: completeness error {rel:.1%} of mean |f(x) - f(b, b)|', flush=True)
        res.update(ig_abs=ig['abs'].astype(np.float16), ig_signed=ig['signed'].astype(np.float16),
                   ig_completeness=ig['completeness'], ig_delta=ig['delta'])

    meta = dict(tag=a.tag, target=runs.measure(target), dataset=runs.dataset(target), cv_type=cv_type, seed=seed, fold=fold, ckpts=ckpts, dropped_regions=dropped,
                test_r=rs, preds_only=a.preds_only, ig_steps=a.steps, ig_baseline='train-region mean', ig_completeness_rel=rel)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, pairs=pairs, split=split_e, y=y, networks=np.array(sim.network_labels, dtype=object),
                        labels=np.array(sim.labels, dtype=object), split_region=split_r,
                        region_true_idx=true_idx, meta=json.dumps(meta), **res)
    print(f'wrote {out} ({out.stat().st_size / 1e6:.0f} MB)')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tag', required=True, help='<FC|SC>_<split>, e.g. FC_r42f0')
    p.add_argument('--steps', type=int, default=32)
    p.add_argument('--force', action='store_true')
    p.add_argument('--preds-only', action='store_true', help='SMT true / null predictions only (full-seed fold tags)')
    main(p.parse_args())
