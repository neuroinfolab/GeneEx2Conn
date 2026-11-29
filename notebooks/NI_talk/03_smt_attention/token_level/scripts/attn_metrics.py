"""Ch3 attention reductions (numpy only, no model imports).

Inputs come from <group>/cache/attn_<tag>.npz (written by extract_attention.py), one layer at a time:
  attn         (N, H, L, L)  per-region attention; rows = queries, sum to 1. Token order [registers, units], where a
                             unit is one gene (SMT-mini) or one 60-gene token (full SMT).
  value_norms  (N, H, L)     ||v_hk|| for each token's value vector.

Tracks, each row-normalised to 1 (pass attn[:, [h]] for a single head):
  'attn': A[q, k], averaged over heads (default: attention received).
  'norm': Kobayashi et al. 2020 contribution norm ||sum_h A_hqk v_hk|| = sqrt(sum_h A_hqk^2 ||v_hk||^2)
          (heads write to disjoint slices, and there is no output projection), divided by its row sum.
  'ig'  : integrated gradients, each region's |IG| as a share over genes, summed per unit.
"""
import numpy as np

TRACKS = ('attn', 'norm')


def token_maps(attn, value_norms, track):
    """(N, L, L) float32 row-normalised map for one track."""
    A = attn.astype(np.float32)
    if track == 'attn':
        M = A.mean(axis=1)
    elif track == 'norm':
        vn = value_norms.astype(np.float32)[:, :, None, :]  # broadcast over queries
        M = np.sqrt(((A * vn) ** 2).sum(axis=1))
    else:
        raise ValueError(f'unknown track {track}')
    return M / M.sum(axis=-1, keepdims=True)


def received(M, n_reg):
    """Mean weight each unit receives from the unit queries: (N, U). Uniform attention gives 1 / L."""
    return M[:, n_reg:, n_reg:].mean(axis=1)


def ig_share(ig_abs, token_size=1):
    """Per region, each unit's share of total |integrated gradients|: (N, U), rows sum to 1. Equal share = 1/U."""
    a = np.abs(ig_abs.astype(np.float32))
    a = a / np.clip(a.sum(axis=-1, keepdims=True), 1e-12, None)
    return a.reshape(len(a), -1, token_size).sum(-1)


def region_sets(split, networks):
    """Named boolean masks over regions: test / train / all, plus one per network (test regions only)."""
    split = np.asarray(split)
    networks = np.asarray(networks)
    sets = {'test': split == 'test', 'train': split == 'train', 'all': np.ones(len(split), bool)}
    for net in sorted(set(networks.tolist())):
        mask = (networks == net) & (split == 'test')
        if mask.any():
            sets[f'network:{net}'] = mask
    return sets
