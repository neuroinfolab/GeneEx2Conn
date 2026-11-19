"""Dense representations of a structural connectome W (pure numpy; no file I/O).

All functions take a non-negative n x n weight matrix (e.g. log1p streamline counts, or a directed tracer matrix with
rows = source), ignore its diagonal, and return an n x n matrix with a zero diagonal. They work for directed W:
out-strengths normalise rows and in-strengths normalise columns, so for symmetric W everything stays symmetric.
Strength normalisation and cosine are invariant to a global rescale of W, so log1p(count) and log1p(count)/max
(load_connectome(measure='SC')) give identical results.

- strength_normalize: D_out^{-1/2} W D_in^{-1/2} (Crofts & Higham 2009)
- communicability:    weighted communicability, expm(beta * normalized W)
- n_hop:              (normalized W)^n, walks of exactly n steps
- profile_cosine:     cosine similarity of connection profiles, excluding the pair itself
- log_rescale:        log10 values mapped to [0, 1] (display / SC-comparable target scale)
"""
import numpy as np


def _clean(W):
    W = np.array(W, dtype=float)
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError(f'expected a square matrix, got shape {W.shape}')
    if np.any(W < 0) or not np.all(np.isfinite(W)):
        raise ValueError('W must be finite and non-negative')
    np.fill_diagonal(W, 0)
    return W


def _offdiag(M):
    np.fill_diagonal(M, 0)
    return M


def strength_normalize(W):
    """D_out^{-1/2} W D_in^{-1/2}, diagonal of W ignored. Isolated nodes (zero strength) stay all-zero."""
    W = _clean(W)
    s_out, s_in = W.sum(axis=1), W.sum(axis=0)
    with np.errstate(divide='ignore'):
        r_out = np.where(s_out > 0, 1 / np.sqrt(s_out), 0.0)
        r_in = np.where(s_in > 0, 1 / np.sqrt(s_in), 0.0)
    return r_out[:, None] * W * r_in[None, :]


def _expm_nonneg(A, tol=1e-16):
    """expm for a non-negative matrix: scaling and squaring with a Taylor series.

    Every Taylor term is non-negative, so there is no cancellation and the result is accurate to float precision.
    scipy.linalg.expm (1.11.3, main_env) returned errors of ~1e-2, including negative entries, on the HCP S400
    normalised SC at beta = 1, while agreeing to 1e-15 at other beta; this avoids depending on it.
    """
    s = max(0, int(np.ceil(np.log2(max(np.abs(A).sum(axis=0).max(), 1e-300) / 0.5))))
    A = A / 2 ** s
    E, term, k = np.eye(len(A)), np.eye(len(A)), 0
    while True:
        k += 1
        term = term @ A / k
        E += term
        if term.max() <= tol * E.max():
            break
    for _ in range(s):
        E = E @ E
    return E


def log_rescale(M, floor=None, q=0.01):
    """Map positive off-diagonal values to [0, 1] on a log scale: (log10 M - log10 floor) / (log10 max - log10 floor).

    For heavy-tailed dense representations (communicability spans ~5 orders of magnitude), so they sit on the same
    0-1 scale as load_connectome(measure='SC'). floor defaults to the q-th quantile of the positive off-diagonal
    values; values below it clip to 0, as do non-positive entries. Pass a fixed floor to share one scale across matrices.
    """
    M = np.array(M, dtype=float)
    off = ~np.eye(len(M), dtype=bool)
    pos = M[off & (M > 0)]
    lo = np.log10(np.quantile(pos, q) if floor is None else floor)
    hi = np.log10(pos.max())
    S = np.zeros_like(M)
    with np.errstate(divide='ignore', invalid='ignore'):
        S[M > 0] = np.clip((np.log10(M[M > 0]) - lo) / (hi - lo), 0, 1)
    return _offdiag(S)


def communicability(W, beta=0.5):
    """Weighted communicability (Crofts & Higham 2009): off-diagonal of expm(beta * D_out^{-1/2} W D_in^{-1/2}).

    Entry (i, j) sums walks of every length from i to j, a walk of length k weighted by beta^k / k!.
    """
    if beta < 0:
        raise ValueError('beta must be non-negative')
    return _offdiag(_expm_nonneg(beta * strength_normalize(W)))


def n_hop(W, n=2):
    """Off-diagonal of (D_out^{-1/2} W D_in^{-1/2})^n: weighted walks of exactly n steps."""
    return _offdiag(np.linalg.matrix_power(strength_normalize(W), n))


def profile_cosine(W, profile='out'):
    """Cosine similarity of connection profiles, excluding the pair's own entries.

    cos(i, j) = sum_{k != i, j} W_ik W_jk / (||W_i,-{i,j}|| ||W_j,-{i,j}||). With a zero diagonal the dot product
    already skips k = i, j; only the norms need W_ij (and W_ji) removed. profile: 'out' (rows, efferent profile)
    or 'in' (columns, afferent profile); the same for symmetric W. Pairs with an empty profile get 0.
    """
    if profile not in ('out', 'in'):
        raise ValueError("profile must be 'out' or 'in'")
    W = _clean(W)
    if profile == 'in':
        W = W.T
    sq = (W ** 2).sum(axis=1)
    W2 = W ** 2
    norm2 = (sq[:, None] - W2) * (sq[None, :] - W2.T)  # ||W_i||^2 - W_ij^2, ||W_j||^2 - W_ji^2
    with np.errstate(invalid='ignore', divide='ignore'):
        C = np.where(norm2 > 0, (W @ W.T) / np.sqrt(np.clip(norm2, 0, None)), 0.0)
    return _offdiag(C)
