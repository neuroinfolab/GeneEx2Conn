"""Ch6: sparsity-aware SMT for the directed mouse SC target.

Names used in reports (D6.9): SMT-EH = two_part_form='all' (existence head; strength MSE on all pairs; the human
two-head form; benchmark run name smt_eh). SMT-EH-E = two_part_form='pos' (existence head; strength MSE on true edges
only). The class and model_type keep their original names (TwoPartSMT / shared_transformer_two_part) because Ch7
imports them.

Original description (chapter-local; no shared-code edits while Ch9 runs).

The plain SMT (MSE on all pairs) shrinks every prediction towards the ~0.04 mean of a 93%-zero target, so no pair
looks like an edge (r on existing edges 0.05). Two forms, both on the repo SMT with its existence head
(SharedSelfAttentionModel(sc_loss='two_head') builds exist_layer next to the strength output):

  two_part_form='pos'  two-part (zero-inflated) model:
                         L = MSE(s, y | y > 0) + lambda_exist * BCE(logit, 1[y > 0]; pos_weight)
                         prediction = sigmoid(logit) * clip(s, 0, 1)   (the expected value E[y | x_i, x_j])
  two_part_form='all'  repo two-head form (Ch5 D5.6), with the existence labels taken from the target:
                         L = MSE(s, y) + lambda_exist * BCE(...); prediction = s

Existence labels come from the target itself (y > 0: the directed p < 0.05 edge). The repo TwoHeadLoss reads
RegionPairDataset.exist_expanded instead, which is None for dataset='MOUSE', so it silently trains plain MSE there.
No target augmentation exists for mouse, so y is never altered and 1[y > 0] is exact. The loss keeps a reference to its
model and always reads the model's last strength and existence logit, so validation (train_val.evaluate passes only
predictions and targets) uses the same two-part loss as training.

Registered by run_mouse_bench.py as model_type 'shared_transformer_two_part'.
"""
import numpy as np
import torch
import torch.nn.functional as F

from models.smt import SharedSelfAttentionModel


class TwoPartLoss:
    """Plain callable (not an nn.Module) so holding the model does not register it as a submodule."""

    def __init__(self, model, form='pos', lambda_exist=1.0, pos_weight=1.0):
        assert form in ('pos', 'all'), form
        self.model, self.form = model, form
        self.lambda_exist, self.pos_weight = float(lambda_exist), float(pos_weight)

    def __call__(self, pred, target, *args, **kwargs):
        m = self.model
        s = m.strength_out.float().reshape(-1)
        logit = m.exist_logit.float().reshape(-1)
        y = target.float().reshape(-1).to(s.device)
        e = (y > 0).float()
        if self.form == 'pos':
            pos = e.bool()
            strength = F.mse_loss(s[pos], y[pos]) if pos.any() else s.sum() * 0.0
        else:
            strength = F.mse_loss(s, y)
        bce = F.binary_cross_entropy_with_logits(logit, e, pos_weight=torch.tensor(self.pos_weight, device=s.device))
        return strength + self.lambda_exist * bce


class TwoPartSMT(SharedSelfAttentionModel):
    def __init__(self, *args, two_part_form='pos', lambda_exist=1.0, pos_weight=1.0, sc_loss=None, **kwargs):
        super().__init__(*args, sc_loss='two_head', lambda_exist=lambda_exist, **kwargs)
        self.two_part_form = two_part_form
        del self.criterion  # the parent's TwoHeadLoss is a registered submodule; replace it with a plain callable
        self.criterion = TwoPartLoss(self, two_part_form, lambda_exist, pos_weight)
        self.strength_out = None

    def forward(self, x, coords, idx):
        s = super().forward(x, coords, idx)  # sets self.exist_logit; s is the clamped strength
        self.strength_out = s
        if self.training or self.two_part_form == 'all':
            return s
        return torch.sigmoid(self.exist_logit.float()) * s.float().clamp(0, 1)

    def predict_strength(self, loader):
        """Strength output s per pair (conditional on an edge for the 'pos' form), in loader order."""
        self.eval()
        out = []
        with torch.no_grad():
            for batch_X, _, batch_coords, batch_idx in loader:
                self(batch_X.to(self.device), batch_coords.to(self.device), batch_idx.to(self.device))
                out.append(self.strength_out.float().reshape(-1).cpu().numpy())
        return np.concatenate(out)


def register(model_classes):
    model_classes['shared_transformer_two_part'] = TwoPartSMT
