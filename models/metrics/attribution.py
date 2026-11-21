"""Feature attribution for pairwise (region i, region j) -> connectivity models.

region_integrated_gradients: integrated gradients (Sundararajan et al. 2017) of the pair prediction f([x_i, x_j])
with respect to region i's input features, averaged over partner regions j. Works with any model whose forward is
model(x, coords, idx) on concatenated pair features (the SMT family and the smt_cross gene-token models).
"""
import numpy as np
import torch


def region_integrated_gradients(model, X, baseline, coords=None, steps=32, batch_size=8192, regions=None,
                                n_partners=None, seed=0, device='cuda'):
    """Per-region, per-feature integrated gradients, averaged over partner regions.

    For region i and partner j != i, IG_k(i, j) = (x_ik - b_k) * mean_a d f([b + a (x_i - b), x_j]) / d x_ik over
    `steps` midpoint values of a in (0, 1). Region i's features vary along the path; the partner stays fixed.

    Args:
        model: pairwise model, forward(x (B, 2F), coords (B, 6), idx (B,)) -> (B,). Put in eval mode by this function.
        X: (N, F) region features (one ROI's input, same columns as the model's input half).
        baseline: (F,) reference input, e.g. the mean over training regions (attribution relative to an average region).
        coords: optional (N, 3) region coordinates for models that use them; zeros otherwise.
        steps: Riemann steps along the path (midpoint rule).
        regions: optional iterable of region indices to attribute (default: all).
        n_partners: optional number of partners per region, drawn at random (fixed seed); default all other regions.
    Returns:
        dict of numpy arrays: 'ig_signed' (N, F) mean over partners; 'ig_abs' (N, F) mean |IG| over partners;
        'completeness' (N,) mean over partners of |sum_k IG - (f(x_i, x_j) - f(b, x_j))| (should be small);
        'delta' (N,) mean over partners of |f(x_i, x_j) - f(b, x_j)| (scale for completeness).
    """
    model.eval()
    X = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=device)
    b = torch.as_tensor(np.asarray(baseline), dtype=torch.float32, device=device)
    N, F = X.shape
    C = torch.zeros(N, 3, device=device) if coords is None else torch.as_tensor(np.asarray(coords), dtype=torch.float32, device=device)
    alphas = (torch.arange(steps, device=device, dtype=torch.float32) + 0.5) / steps
    regions = range(N) if regions is None else regions
    ig_signed = np.full((N, F), np.nan, dtype=np.float32)
    ig_abs = np.full((N, F), np.nan, dtype=np.float32)
    completeness = np.full(N, np.nan, dtype=np.float32)
    delta = np.full(N, np.nan, dtype=np.float32)

    def f(xi, xj, ci, cj):
        x = torch.cat([xi, xj], dim=1)
        c = torch.cat([ci, cj], dim=1)
        return model(x, c, torch.zeros(len(x), dtype=torch.long, device=device)).float().reshape(-1)

    per_batch = max(1, batch_size // steps)  # partners per forward/backward pass
    rng = np.random.default_rng(seed)
    for i in regions:
        others = np.array([j for j in range(N) if j != i])
        if n_partners is not None and n_partners < len(others):
            others = np.sort(rng.choice(others, n_partners, replace=False))
        partners = torch.as_tensor(others, device=device)
        diff = X[i] - b
        grads_sum = torch.zeros(len(partners), F, device=device)
        with torch.no_grad():
            f_x = torch.cat([f(X[i].expand(len(p), F), X[p], C[i].expand(len(p), 3), C[p])
                             for p in partners.split(per_batch)])
            f_b = torch.cat([f(b.expand(len(p), F), X[p], C[i].expand(len(p), 3), C[p])
                             for p in partners.split(per_batch)])
        for s, p in zip(range(0, len(partners), per_batch), partners.split(per_batch)):
            P = len(p)
            xi = (b + alphas[:, None] * diff).repeat_interleave(P, dim=0).requires_grad_(True)  # (steps*P, F)
            out = f(xi, X[p].repeat(steps, 1), C[i].expand(steps * P, 3), C[p].repeat(steps, 1))
            (g,) = torch.autograd.grad(out.sum(), xi)
            grads_sum[s:s + P] = g.float().view(steps, P, F).mean(dim=0)
        ig = grads_sum * diff  # (P, F)
        ig_signed[i] = ig.mean(dim=0).cpu().numpy()
        ig_abs[i] = ig.abs().mean(dim=0).cpu().numpy()
        completeness[i] = (ig.sum(dim=1) - (f_x - f_b)).abs().mean().item()
        delta[i] = (f_x - f_b).abs().mean().item()
    return {'ig_signed': ig_signed, 'ig_abs': ig_abs, 'completeness': completeness, 'delta': delta}


def edge_integrated_gradients(model, X, pairs, baseline, coords=None, steps=32, batch_size=8192, token_size=None,
                              device='cuda'):
    """Per-edge integrated gradients of f([x_i, x_j]) with respect to both regions' inputs.

    The path runs from (baseline, baseline) to (x_i, x_j), so attributions to both halves sum (approximately) to
    f(x_i, x_j) - f(b, b). With token_size, attributions are summed within consecutive feature tokens on the fly
    (e.g. 60 genes for the SMT), which keeps the output small for many edges.

    Args:
        model: pairwise model, forward(x (B, 2F), coords (B, 6), idx (B,)) -> (B,). Put in eval mode by this function.
        X: (N, F) region features; pairs: (P, 2) region indices (i, j); baseline: (F,) reference input.
        coords: optional (N, 3) region coordinates; zeros otherwise.
    Returns:
        dict of numpy arrays: 'abs' and 'signed' (P, 2F) or, with token_size, (P, 2F / token_size): |IG| and IG summed
        per token, region i's features first; 'completeness' (P,) |sum IG - (f(x) - f(b, b))|; 'delta' (P,).
    """
    model.eval()
    X = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=device)
    b = torch.as_tensor(np.asarray(baseline), dtype=torch.float32, device=device)
    pairs = torch.as_tensor(np.asarray(pairs), dtype=torch.long, device=device)
    N, F = X.shape
    C = torch.zeros(N, 3, device=device) if coords is None else torch.as_tensor(np.asarray(coords), dtype=torch.float32, device=device)
    alphas = (torch.arange(steps, device=device, dtype=torch.float32) + 0.5) / steps
    width = 2 * F // token_size if token_size else 2 * F
    out_abs = np.zeros((len(pairs), width), dtype=np.float32)
    out_signed = np.zeros((len(pairs), width), dtype=np.float32)
    completeness = np.zeros(len(pairs), dtype=np.float32)
    delta = np.zeros(len(pairs), dtype=np.float32)
    bb = torch.cat([b, b])

    def f(x, c):
        return model(x, c, torch.zeros(len(x), dtype=torch.long, device=device)).float().reshape(-1)

    per_batch = max(1, batch_size // steps)
    for s in range(0, len(pairs), per_batch):
        p = pairs[s:s + per_batch]
        P = len(p)
        x = torch.cat([X[p[:, 0]], X[p[:, 1]]], dim=1)                       # (P, 2F)
        c = torch.cat([C[p[:, 0]], C[p[:, 1]]], dim=1)
        diff = x - bb
        path = (bb + alphas[:, None, None] * diff[None]).reshape(steps * P, 2 * F).requires_grad_(True)
        (g,) = torch.autograd.grad(f(path, c.repeat(steps, 1)).sum(), path)
        ig = g.float().view(steps, P, 2 * F).mean(dim=0) * diff               # (P, 2F)
        with torch.no_grad():
            d = f(x, c) - f(bb.expand(P, -1), c)
        completeness[s:s + P] = (ig.sum(dim=1) - d).abs().cpu().numpy()
        delta[s:s + P] = d.abs().cpu().numpy()
        if token_size:
            out_abs[s:s + P] = ig.abs().view(P, -1, token_size).sum(-1).cpu().numpy()
            out_signed[s:s + P] = ig.view(P, -1, token_size).sum(-1).cpu().numpy()
        else:
            out_abs[s:s + P] = ig.abs().cpu().numpy()
            out_signed[s:s + P] = ig.cpu().numpy()
    return {'abs': out_abs, 'signed': out_signed, 'completeness': completeness, 'delta': delta}
