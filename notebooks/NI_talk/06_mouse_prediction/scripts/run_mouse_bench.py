"""Ch6 production runs: sim.sim_run on the mouse benchmark data (6-run plan; cache/bench/ from build_mouse_bench.py).

MouseSimulation(Simulation) replaces load_data (mouse X / Y / coords instead of the human loaders) and select_cv (random
or spatial CV with N folds: FC 7, SC 10; spatial = the repo SpatialCVSplit blocks with N folds instead of 4). Everything else is the repo pipeline: inner validation sweep on the first inner fold,
training, evaluation, W&B, save_preds. This script swaps MouseSimulation into sim.sim and then runs sim.sim_run's own
command line, so every sim_run flag works unchanged:

  python notebooks/NI_talk/06_mouse_prediction/scripts/run_mouse_bench.py <config.yml> --connectome_target SC_MOUSE \\
      --model_type shared_transformer --skip_cv false --n_cvs 4 --sweep_config <smt_mouse_sweep.yml> \\
      --use_folds 0 --save_preds <path with {cv}, {seed}, {fold}>

Targets (connectome_target): FC_MOUSE (fc77), SC_MOUSE (sc211 directed W p < 0.05, main), SC_MOUSE_COMM (sc211
communicability). Names avoid the exact 'SC' (which would switch on the hurdle loss in Simulation); the 'SC' prefix gives
the decay model its free amplitude, as for human SC. dataset='MOUSE' skips the human individual connectomes
(RegionPairDataset guard); target augmentation is unavailable and off.
Env MOUSE_N_FOLDS overrides the fold count (the 5-fold qualitative runs: larger held-out blocks to look at).
Also registers model_type 'shared_transformer_two_part' (two_part_smt.py: sparsity-aware SMT, existence labels from
the target) and saves its strength head as {split}_strength next to the repo's predictions / existence probabilities.
"""
import os
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from _shared import paths  # noqa: E402

paths.enter_repo()
import sim.sim  # noqa: E402
from data.cv_split import RandomCVSplit, SpatialCVSplit  # noqa: E402
from two_part_smt import register  # noqa: E402  (Ch6-local sparsity-aware SMT)

BENCH = paths.chapter_dir(6) / 'cache/bench'
TARGETS = {'FC_MOUSE': ('fc77', 'Y', 7), 'SC_MOUSE': ('sc211', 'Y', 10), 'SC_MOUSE_COMM': ('sc211', 'Y_comm', 10)}


class MouseSimulation(sim.sim.Simulation):
    def load_data(self):
        name, ykey, self.n_folds = TARGETS[self.connectome_target]
        if os.environ.get('MOUSE_N_FOLDS'):  # opt-in fold-count override (qualitative 5-fold runs, mouse_bench.py --qual)
            self.n_folds = int(os.environ['MOUSE_N_FOLDS'])
        B = np.load(BENCH / f'{name}.npz')
        n = len(B['X'])
        self.X = B['X'].astype(np.float64)
        self.valid_genes = list(B['genes'])
        self.X_pca, self.X_pca_full = B['X_pca'], B['X_pca_full']
        Y = B[ykey].astype(np.float64)
        zeros = np.zeros((n, n))
        is_fc = self.connectome_target.startswith('FC')
        self.Y_fc, self.Y_sc = (Y, zeros) if is_fc else (zeros, Y)
        self.Y_fc_binary = self.Y_sc_binary = self.Y_sc_spectralL = self.Y_sc_spectralA = zeros
        self.coords = B['coords'].astype(np.float64)
        self.labels = list(B['labels'])
        self.network_labels = np.asarray(B['network_labels'])
        self.valid_indices = np.ones(n, dtype=bool)
        self.valid2true_index_mapping = dict(enumerate(range(n)))
        self.Y = Y
        print(f'mouse {self.connectome_target}: X {self.X.shape}, Y {Y.shape}, {self.n_folds}-fold {self.cv_type} CV')

    def select_cv(self):
        if self.cv_type == 'random':
            self.cv_obj = RandomCVSplit(self.X, self.Y, num_splits=self.n_folds, shuffled=True, use_random_state=True,
                                        random_seed=self.random_seed)
        elif self.cv_type == 'spatial':  # spatially coherent region blocks, same fold count as random (repo uses 4)
            self.cv_obj = SpatialCVSplit(self.X, self.Y, self.coords, num_splits=self.n_folds,
                                         random_seed=self.random_seed)
        else:
            super().select_cv()

    def _save_fold_preds(self, evaluator, model, fold_idx, train_pairs, test_pairs, loaders=None):
        super()._save_fold_preds(evaluator, model, fold_idx, train_pairs, test_pairs, loaders)
        if loaders and hasattr(model, 'predict_strength'):  # two-part SMT: also keep the strength head
            path = str(self.save_preds).format(fold=fold_idx, seed=self.random_seed, cv=self.cv_type)
            z = dict(np.load(path, allow_pickle=True))
            for split in ('train', 'test'):
                z[f'{split}_strength'] = model.predict_strength(loaders[split])
            np.savez_compressed(path, **z)


if __name__ == '__main__':
    register(sim.sim.MODEL_CLASSES)  # 'shared_transformer_two_part' (two_part_smt.py)
    sim.sim.Simulation = MouseSimulation  # sim.sim_run does `from sim.sim import Simulation` when it runs below
    runpy.run_module('sim.sim_run', run_name='__main__', alter_sys=True)
