"""SC prediction metrics shared by Ch5 (pilot) and Ch9 (benchmark). numpy/scipy only (no sklearn, no repo imports).

  auroc(y, s), auprc(y, s)      edge existence: boolean labels y, scores s (AUPRC base rate = density)
  metrics(y, p, exist)          r / R² / MSE over all pairs; r and Spearman on existing edges; AUROC / AUPRC
  existence(z, split, E)        existence labels for a saved-prediction npz split, from an n x n mask E
                                (SC > 0 for the DSI target; >= 50% of subjects for QSIRecon targets)
Pairs are both directions, as in the repo evaluator.
"""
import numpy as np
from scipy import stats


def auroc(y, s):
    """Mann-Whitney AUROC with mid-ranks for ties."""
    r = stats.rankdata(s)
    n1 = y.sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def auprc(y, s):
    """Average precision (step-wise, as sklearn average_precision_score without tie handling)."""
    o = np.argsort(-s, kind='stable')
    hits = y[o]
    prec = np.cumsum(hits) / np.arange(1, len(y) + 1)
    return prec[hits].mean()


def metrics(y, p, exist):
    out = dict(pearson=stats.pearsonr(y, p)[0], r2=1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2),
               mse=np.mean((y - p) ** 2), density=exist.mean(),
               pearson_pos=stats.pearsonr(y[exist], p[exist])[0], spearman_pos=stats.spearmanr(y[exist], p[exist])[0])
    if 0 < exist.mean() < 1:
        out.update(auroc=auroc(exist, p), auprc=auprc(exist, p))
    return out


def existence(z, split, E):
    true = z['valid_indices'][z[f'{split}_pairs']]
    return E[true[:, 0], true[:, 1]]
