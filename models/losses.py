"""Training criteria beyond MSE. Opt-in: models default to nn.MSELoss (NeurIPS behaviour).

HurdleLoss: for sparse non-negative targets such as SC (log1p streamline counts, ~18% of HCP S456 edges > 0).
The model keeps a single output y_hat, which stays the final prediction; the loss treats it both as an edge-existence
score and as the strength of existing edges:
    L = lambda_exist * BCE(sigmoid((y_hat - tau) / T), z) + lambda_strength * MSE(y_hat, y | z = 1),   z = 1[y > 0]
tau (threshold) and T (temperature) are learnable scalars that live in the loss. Assign the loss to the model before
its optimizer is built, so they are trained with the model (and saved in its state_dict).
For dense targets (communicability, cosine) z is ~1 everywhere, so the loss reduces to MSE plus a weak BCE term.
learn_tau=False keeps tau fixed at tau_init. Ch5 pilot (2026-11-18): a learned tau drifted to 0.17-0.28, inside the
range of HCP SC edge weights (min 0.065), so BCE and MSE+ pulled weak edges in opposite directions; a fixed tau below
the smallest positive weight keeps the two terms consistent.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class HurdleLoss(nn.Module):
    def __init__(self, lambda_exist=1.0, lambda_strength=1.0, tau_init=0.03, temp_init=0.02, learn_tau=True):
        super().__init__()
        self.lambda_exist = float(lambda_exist)
        self.lambda_strength = float(lambda_strength)
        if learn_tau:
            self.tau = nn.Parameter(torch.tensor(float(tau_init)))
        else:
            self.register_buffer('tau', torch.tensor(float(tau_init)))
        self.log_temp = nn.Parameter(torch.tensor(math.log(temp_init)))

    @property
    def temperature(self):
        return self.log_temp.exp()

    def parts(self, pred, target):
        """(bce, mse_pos) in float32; mse_pos is 0 when the batch has no positive edge."""
        pred, target = pred.float().reshape(-1), target.float().reshape(-1)
        z = target > 0
        bce = F.binary_cross_entropy_with_logits((pred - self.tau) / self.temperature, z.float())
        mse = F.mse_loss(pred[z], target[z]) if z.any() else pred.sum() * 0.0
        return bce, mse

    def forward(self, pred, target, *args):  # *args: train_val passes model/batch extras to criteria that want them
        bce, mse = self.parts(pred, target)
        return self.lambda_exist * bce + self.lambda_strength * mse


class TwoHeadLoss(nn.Module):
    """Strength + existence for a model with two outputs (shared_transformer with sc_loss='two_head').

    L = MSE(y_hat, y) + lambda_exist * BCE(sigmoid(existence logit), c)
    y is the (possibly target-augmented) strength target. c is the population edge-existence label, read by pair index
    from dataset.exist_expanded (for SC_QSI targets: consensus_frac, the fraction of subjects with the edge, a soft
    label), so target augmentation never touches it. The model keeps its last existence logit in model.exist_logit.
    Without model / batch indices (validation in train_val.evaluate) the loss is MSE only, so early stopping is
    comparable with plain-MSE runs.
    """
    def __init__(self, lambda_exist=0.1):
        super().__init__()
        self.lambda_exist = float(lambda_exist)

    def forward(self, pred, target, model=None, batch_X=None, batch_coords=None, batch_idx=None, dataset=None):
        mse = F.mse_loss(pred.float().reshape(-1), target.float().reshape(-1))
        exist = getattr(dataset, 'exist_expanded', None)
        if model is None or batch_idx is None or exist is None or getattr(model, 'exist_logit', None) is None:
            return mse
        c = exist[batch_idx.cpu().long()].to(pred.device)
        bce = F.binary_cross_entropy_with_logits(model.exist_logit.float().reshape(-1), c)
        return mse + self.lambda_exist * bce


def make_criterion(sc_loss='mse', lambda_exist=1.0, lambda_strength=1.0, hurdle_tau=None):
    """'mse' -> nn.MSELoss() (default); 'hurdle' -> HurdleLoss(lambda_exist, lambda_strength), with tau learned, or
    fixed at hurdle_tau when given; 'two_head' -> TwoHeadLoss(lambda_exist) (the model adds an existence head)."""
    if sc_loss == 'mse':
        return nn.MSELoss()
    if sc_loss == 'two_head':
        return TwoHeadLoss(lambda_exist=lambda_exist)
    if sc_loss == 'hurdle':
        if hurdle_tau is None:
            return HurdleLoss(lambda_exist=lambda_exist, lambda_strength=lambda_strength)
        return HurdleLoss(lambda_exist=lambda_exist, lambda_strength=lambda_strength, tau_init=hurdle_tau, learn_tau=False)
    raise ValueError(f"unknown sc_loss {sc_loss!r}; expected 'mse', 'hurdle' or 'two_head'")
