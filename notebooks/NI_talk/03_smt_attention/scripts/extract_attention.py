"""Ch3: per-region attention cache for one trained SMT checkpoint, full SMT or SMT-mini (GPU; flash_attn).

Rebuilds data, split and model exactly as sim.sim_run does from the same experiment yml, loads the checkpoint,
runs every region once through the encoder (region_attention on FlashAttentionEncoder / SelfAttentionGeneVecEncoder)
and writes <group>/cache/attn_<tag>.npz:
  attn (N, nL, H, L, L) float16, value_norms (N, nL, H, L), layers, alibi_slopes (nL, H), embeddings (N, D) = the
  encoder output fed to the head (Ch4), genes (model input order), token_size (genes per token; 1 for SMT-mini),
  n_register_tokens, region metadata, split, train/test pair r of the loaded model, and integrated gradients per gene
  (models/metrics/attribution.py; baseline = mean training-region expression; f(i, j) attributed to region i's genes,
  averaged over partners j): ig_signed, ig_abs (N, G), ig_completeness, ig_delta.

  python notebooks/NI_talk/03_smt_attention/scripts/extract_attention.py --group mini --target FC \
      --ckpt notebooks/NI_talk/03_smt_attention/mini/cache/models/smt_mini_FC.pt
  # NeurIPS full-SMT checkpoint (trained on all regions; its own slopes; encoder_output_dim 10 -> --no-overrides):
  python .../extract_attention.py --group full --config notebooks/NI_talk/03_smt_attention/scripts/smt_full.yml \
      --dataset HCP --target FC --ckpt models/saved_models/HCP_smt_full1.pt --no-overrides --tag neurips_HCP_s1 --ig-partners 64
"""
import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _shared import paths  # noqa: E402

paths.enter_repo()
sys.path.insert(0, str(paths.REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import pearsonr  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from data.data_utils import expand_X_symmetric  # noqa: E402
from models.metrics.attribution import region_integrated_gradients  # noqa: E402
from sim.sim import MODEL_CLASSES, Simulation  # noqa: E402
from sim.sim_utils import load_best_parameters  # noqa: E402

CH = paths.chapter_dir(3)
DEFAULT_CFG = CH / 'scripts' / 'smt_mini.yml'
GROUPS = ('mini', 'full')


def build(cfg, target, cv_type, seed, dataset):
    sim = Simulation(feature_type=cfg['feature_type'], cv_type=cv_type, model_type=cfg['model_type'],
                     gpu_acceleration=True, resolution=cfg.get('resolution', 1.0), random_seed=seed,
                     omit_subcortical=cfg['omit_subcortical'], dataset=dataset,
                     parcellation=cfg['parcellation'], impute_strategy=cfg['impute_strategy'],
                     sort_genes=cfg['sort_genes'], gene_list=cfg['gene_list'], hemisphere=cfg['hemisphere'],
                     connectome_target=target, skip_cv=True, null_model=cfg['null_model'])
    sim.load_data()
    sim.select_cv()
    sim.expand_data_torch()
    return sim


def expanded(sim, idx):
    pairs = expand_X_symmetric(idx.reshape(-1, 1)).astype(int)
    return np.array([sim.region_pair_dataset.valid_pair_to_expanded_idx[tuple(p)] for p in pairs])


def pair_r(model, sim, idx):
    loader = DataLoader(Subset(sim.region_pair_dataset, expanded(sim, idx)), batch_size=2048, shuffle=False)
    pred, y = model.predict(loader)
    return float(pearsonr(pred, y)[0])


def main(args):
    cfg = yaml.safe_load(open(args.config))
    cv_type = args.cv_type or cfg['cv_type']
    seed = cfg['random_seed'] if args.seed is None else args.seed
    overrides = {} if args.no_overrides else dict(cfg.get('model_overrides') or {})
    tag = args.tag or args.target
    dataset = args.dataset or cfg['dataset']

    sim = build(cfg, args.target, cv_type, seed, dataset)
    train_idx, test_idx = list(sim.cv_obj.split(sim.X, sim.Y))[args.fold]

    config_path = paths.REPO_ROOT / 'models' / 'configs' / f"{cfg['model_type']}_sweep_config.yml"
    input_dim = sim.region_pair_dataset.X_expanded[0].shape[0]
    model_cfg = {**load_best_parameters(str(config_path), input_dim=input_dim), **overrides}
    extra = {'region_pair_dataset': sim.region_pair_dataset} if 'genevec' in cfg['model_type'] else {}  # as in sim.py
    model = MODEL_CLASSES[cfg['model_type']](**model_cfg, **extra).to('cuda')
    model.load_state_dict(torch.load(args.ckpt, map_location='cuda'))
    model.eval()

    encoder = getattr(model.encoder, '_orig_mod', model.encoder)
    X = torch.tensor(sim.X, dtype=torch.float32, device='cuda')  # (N, G): one ROI's model input
    out = encoder.region_attention(X, layers=args.layers)
    attn, vnorm = out['attn'].numpy(), out['value_norms'].numpy()
    n_reg, token_size = out['n_register_tokens'], out.get('token_size', 1)
    genes = list(getattr(encoder, 'shared_genes', sim.valid_genes))
    print(f'attn {attn.shape} (layers {out["layers"]}), max |row sum - 1| = {np.abs(attn.sum(-1) - 1).max():.2e}, '
          f'registers {n_reg}, genes/token {token_size}, embedding dim {out["embeddings"].shape[1]}')

    r_train, r_test = pair_r(model, sim, train_idx), pair_r(model, sim, test_idx)
    print(f'pair Pearson r: train {r_train:.3f}, test {r_test:.3f}')

    split = np.full(len(sim.X), 'train', dtype=object)
    split[test_idx] = 'test'

    ig = {}
    if not args.no_ig:
        ig = region_integrated_gradients(model, sim.X, baseline=sim.X[train_idx].mean(axis=0), steps=args.ig_steps,
                                         n_partners=args.ig_partners)
        rel = np.nanmean(ig['completeness']) / max(np.nanmean(ig['delta']), 1e-12)
        print(f"IG: mean |sum IG - delta f| = {np.nanmean(ig['completeness']):.2e} ({rel:.1%} of mean |delta f|)")
        ig = {'ig_signed': ig['ig_signed'], 'ig_abs': ig['ig_abs'], 'ig_completeness': ig['completeness'], 'ig_delta': ig['delta']}
    true_idx = np.array([sim.valid2true_index_mapping[i] for i in range(len(sim.X))])
    git = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    meta = dict(target=args.target, tag=tag, dataset=dataset, model_type=cfg['model_type'], ckpt=str(args.ckpt),
                cv_type=cv_type, seed=seed, fold=args.fold, ig_steps=None if args.no_ig else args.ig_steps,
                ig_partners=args.ig_partners, ig_baseline='train-region mean', model_config={k: v for k, v in model_cfg.items() if k != 'input_dim'},
                r_train=r_train, r_test=r_test, git=git, date=str(date.today()))

    out_path = CH / args.group / 'cache' / f'attn_{tag}.npz'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path, attn=attn.astype(np.float16), value_norms=vnorm.astype(np.float32), layers=np.array(out['layers']),
        alibi_slopes=out['alibi_slopes'].numpy(), embeddings=out['embeddings'].numpy().astype(np.float32),
        genes=np.array(genes, dtype=object), token_size=token_size, n_register_tokens=n_reg,
        region_true_idx=true_idx, labels=np.array(sim.labels, dtype=object),
        networks=np.array(sim.network_labels, dtype=object), split=split, meta=json.dumps(meta), **ig)
    print(f'wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--group', default='mini', choices=GROUPS, help='output subfolder: mini (gene-token) or full SMT')
    p.add_argument('--target', required=True, help='FC | FC_FOCAL_DECAY | FC_FOCAL_RES')
    p.add_argument('--dataset', default=None, help='override the yml dataset (HCP, UKBB)')
    p.add_argument('--ckpt', required=True, help='checkpoint path (relative to repo root or absolute)')
    p.add_argument('--config', default=str(DEFAULT_CFG), help='experiment yml used for training')
    p.add_argument('--tag', default=None, help='cache name suffix (default: target)')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--layers', type=int, nargs='+', default=None, help='attention layers to keep (default: all)')
    p.add_argument('--cv-type', default=None, help='override the yml cv_type')
    p.add_argument('--seed', type=int, default=None, help='override the yml random_seed')
    p.add_argument('--no-overrides', action='store_true', help='ignore model_overrides (NeurIPS checkpoints use best_parameters)')
    p.add_argument('--no-ig', action='store_true', help='skip integrated gradients')
    p.add_argument('--ig-steps', type=int, default=32)
    p.add_argument('--ig-partners', type=int, default=None, help='random partners per region for IG (default: all)')
    main(p.parse_args())
