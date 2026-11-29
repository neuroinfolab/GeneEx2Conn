"""Ch3 step 0: GPU checks for the attention code paths (flash_attn needs a GPU; ~2 min incl. torch.compile).

1. FlashAttentionBlock: the store_attn path (explicit weights, now with ALiBi) reproduces the flash path, for
   nhead 1/2/4 with and without ALiBi. Also prints the error without the ALiBi fix, for the ledger.
2. SelfAttentionGeneVecEncoder with a register token: weights path == flash path; region_attention rows sum to 1;
   register + ALiBi raises.
3. SelfAttentionGeneVecModel: predict(collect_attn=True) equals the mean of region_attention over both ROIs of
   every pair; forward is unchanged when collecting (eager encoder) vs not (compiled).
4. Old OHBM checkpoint (2x2, ALiBi) still loads strictly; weights path == flash path on trained weights.
Tolerances are bf16-level (both paths run under bf16 autocast). Exits non-zero on failure.

  python notebooks/NI_talk/03_smt_attention/scripts/check_attn_paths.py [--ckpt models/saved_models/HCP_self_full.pt]
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _shared import paths  # noqa: E402

paths.enter_repo()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

import models.smt_utils as su  # noqa: E402
from models.smt_cross import SelfAttentionGeneVecEncoder, SelfAttentionGeneVecModel  # noqa: E402
from sim.sim_utils import load_best_parameters  # noqa: E402

TOL = 3e-2  # bf16 matmuls on O(1) activations
DEV = 'cuda'
FAILS = []


def check(name, ok, detail=''):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILS.append(name)


def block_out(block, x, store):
    block.store_attn = store
    with torch.no_grad():
        y = block(x).float()
    block.store_attn = False
    return y


def test_block():
    torch.manual_seed(0)
    x = torch.randn(16, 101, 32, device=DEV)
    for nhead in (1, 2, 4):
        for alibi in (False, True):
            b = su.FlashAttentionBlock(32, nhead, dropout=0.1, use_alibi=alibi).to(DEV).eval()
            ref = block_out(b, x, store=False)
            err = (block_out(b, x, store=True) - ref).abs().max().item()
            rows = (b.last_attn_weights.sum(-1) - 1).abs().max().item() if b.last_attn_weights is not None else 0.0
            extra = ''
            if alibi:
                orig = su.alibi_bias
                su.alibi_bias = lambda *a: None  # the pre-fix behaviour: no bias in the weights path
                extra = f'(without fix: {(block_out(b, x, store=True) - ref).abs().max().item():.3e})'
                su.alibi_bias = orig
            check(f'block nhead={nhead} alibi={alibi}', err < TOL and rows < 1e-4,
                  f'max|diff|={err:.3e} max|rowsum-1|={rows:.1e} {extra}')


def test_encoder():
    genes = [f'g{i}' for i in range(100)]
    try:
        SelfAttentionGeneVecEncoder(genes, expression_bins=100, d_model=32, nhead=1, num_layers=1,
                                    use_alibi=True, genevec_type='one_hot', n_register_tokens=1)
        check('register + alibi raises', False)
    except ValueError:
        check('register + alibi raises', True)
    torch.manual_seed(1)
    enc = SelfAttentionGeneVecEncoder(genes, expression_bins=100, d_model=32, nhead=1, num_layers=1, use_alibi=False,
                                      pooling_mode='linear', genevec_type='one_hot', n_register_tokens=1).to(DEV).eval()
    x = torch.randn(64, 100, device=DEV)
    with torch.no_grad():
        ref = enc._encode_roi(x).float()
        enc.attn_layers[-1].store_attn = True
        got = enc._encode_roi(x).float()
        enc.attn_layers[-1].store_attn = False
    check('encoder register: weights path == flash', (got - ref).abs().max().item() < TOL,
          f'max|diff|={(got - ref).abs().max().item():.3e}, pooled shape {tuple(ref.shape)}')
    out = enc.region_attention(x, batch_size=20)
    A = out['attn']
    check('region_attention shapes', tuple(A.shape) == (64, 1, 1, 101, 101) and tuple(out['value_norms'].shape) == (64, 1, 1, 101)
          and tuple(out['embeddings'].shape) == (64, 100), f"attn {tuple(A.shape)}, value_norms {tuple(out['value_norms'].shape)}, "
          f"embeddings {tuple(out['embeddings'].shape)}")
    check('region_attention rows sum to 1', (A.sum(-1) - 1).abs().max().item() < 1e-4)
    check('store flag restored', enc.attn_layers[-1].store_attn is False)


def test_model():
    genes = [f'g{i}' for i in range(100)]
    cfg = load_best_parameters('models/configs/self_attention_genevec_sweep_config.yml', input_dim=200)
    cfg.update(nhead=1, num_layers=1, n_register_tokens=1, use_alibi=False)
    torch.manual_seed(2)
    model = SelfAttentionGeneVecModel(**cfg, region_pair_dataset=SimpleNamespace(valid_genes=genes)).to(DEV).eval()
    n = 96
    X = torch.randn(n, 200)
    coords, idx, y = torch.randn(n, 6), torch.arange(n), torch.randn(n)
    with torch.no_grad():
        ref = model(X.to(DEV), coords.to(DEV), idx.to(DEV)).float()
        model.store_attn = True
        got = model(X.to(DEV), coords.to(DEV), idx.to(DEV)).float()
        model.store_attn = False
    check('model forward: eager collecting == compiled', (got - ref).abs().max().item() < TOL,
          f'max|diff|={(got - ref).abs().max().item():.3e}')
    loader = DataLoader(TensorDataset(X, y, coords, idx), batch_size=40, shuffle=False)  # uneven last batch
    _, _, avg = model.predict(loader, collect_attn=True)
    enc = model.encoder._orig_mod
    per_roi = torch.cat([enc.region_attention(X[:, :100].to(DEV))['attn'][:, -1],
                         enc.region_attention(X[:, 100:].to(DEV))['attn'][:, -1]])
    err = (avg - per_roi.mean(0)).abs().max().item()
    check('predict(collect_attn) == mean over both ROIs, sample-weighted', err < 1e-3, f'max|diff|={err:.3e}')


def test_old_ckpt(ckpt):
    state = torch.load(ckpt, map_location=DEV)
    G = state['encoder._orig_mod.genevec_projection.weight'].shape[1]
    cfg = load_best_parameters('models/configs/self_attention_genevec_sweep_config.yml', input_dim=2 * G)
    model = SelfAttentionGeneVecModel(**cfg, region_pair_dataset=SimpleNamespace(valid_genes=[f'g{i}' for i in range(G)]))
    model = model.to(DEV).eval()
    missing, unexpected = model.load_state_dict(state, strict=True)
    check(f'old checkpoint loads strictly ({Path(ckpt).name}, G={G})', not missing and not unexpected)
    enc = model.encoder._orig_mod
    x = torch.rand(64, G, device=DEV)
    with torch.no_grad():
        ref = enc._encode_roi(x).float()
        enc.attn_layers[-1].store_attn = True
        got = enc._encode_roi(x).float()
        enc.attn_layers[-1].store_attn = False
    check('old checkpoint (ALiBi, 2 heads): weights path == flash', (got - ref).abs().max().item() < TOL,
          f'max|diff|={(got - ref).abs().max().item():.3e}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', default='models/saved_models/HCP_self_full.pt')
    args = p.parse_args()
    assert torch.cuda.is_available(), 'needs a GPU (flash_attn)'
    test_block()
    test_encoder()
    test_model()
    test_old_ckpt(args.ckpt)
    print(f"\n{'ALL PASSED' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
