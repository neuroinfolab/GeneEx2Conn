"""Ch6 production benchmark inputs (6-run plan): cache/bench/{fc77,sc211}.npz, read by mouse_sim.MouseSimulation.

fc77   77 right-hemisphere Gozzi ROIs with ISH (prep_fc.py; division order)
       X: native SRS of the ISH combZ (genes measured in all 77), trimmed to a multiple of 60 (SMT tokens) by dropping
       the lowest-variance genes; Y: mean awake FC (Fisher-z mean, 10 mice); coords: CCFv3 centroids (mm)
sc211  Oh 213 regions minus SUBd / SUBv (no CCFv3 centroid), right hemisphere
       X: native SRS (prep_eda.py X_srs, genes measured in all 213), trimmed the same way
       Y: directed W at p < 0.05 on the scaled log W (mouse_data.sc_scaled; 0 = no edge, rows = source) [main]
       Y_comm: weighted communicability of that W (beta 0.5, D6.8), / max                               [secondary]
       exist: W > 0 at p < 0.05 (directed): the edge-existence labels for AUROC / AUPRC (both SC targets)
       coords: CCFv3 right-hemisphere centroids (mm), from atlas/oh213_alignment.csv
Both: X_pca (95%-variance PC scores of X; PCA fit on all regions, as the human run_PCA) and X_pca_full (all PCs);
labels (acronyms), network_labels (Allen major division).

  python notebooks/NI_talk/06_mouse_prediction/scripts/build_mouse_bench.py
"""
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

import mouse_data as md  # noqa: E402
from _shared import paths  # noqa: E402

paths.enter_repo()
from data import sc_transforms as st  # noqa: E402

CH = paths.chapter_dir(6)
OUT = CH / 'cache/bench'
TOKEN = 60
BETA = 0.5


def trim_to_tokens(X, genes):
    """Drop the lowest-variance genes so the gene count is a multiple of TOKEN; keep the original gene order."""
    n_drop = X.shape[1] % TOKEN
    keep = np.sort(np.argsort(X.var(0), kind='stable')[n_drop:])
    return X[:, keep], np.asarray(genes)[keep], n_drop


def pcs(X):
    return (PCA(n_components=0.95, svd_solver='full').fit_transform(X), PCA(svd_solver='full').fit_transform(X))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    info = {}

    # ---- FC set
    C = dict(np.load(CH / 'cache/mouse_fc.npz'))
    rois = __import__('pandas').read_csv(CH / 'tables/fc_rois_right.csv')
    X, genes, nd = trim_to_tokens(C['X77_srs'].astype(float), C['X77_genes'])
    xyz = rois[['ccf_x_mm', 'ccf_y_mm', 'ccf_z_mm']].to_numpy()[C['idx77']]
    p95, pfull = pcs(X)
    np.savez_compressed(OUT / 'fc77.npz', X=X.astype(np.float32), genes=genes, X_pca=p95, X_pca_full=pfull,
                        Y=C['F77'].astype(float), coords=xyz, labels=C['acronym77'], network_labels=C['division77'])
    info['fc77'] = dict(n_regions=len(X), n_genes=X.shape[1], genes_dropped=int(nd), n_pcs_95=p95.shape[1])

    # ---- SC set
    d = md.load(verbose=False)
    M = dict(np.load(CH / 'cache/mouse_matrices.npz'))
    R = d['regions']
    keep = np.flatnonzero(R.has_ccf_centroid.to_numpy() if 'has_ccf_centroid' in R else R.n_voxels_ccf.to_numpy() > 0)
    W = md.sc(d, 'p05')
    S = md.sc_scaled(W, float(M['w_min']))
    comm = st.communicability(S, beta=BETA)
    X, genes, nd = trim_to_tokens(M['X_srs'].astype(float)[keep], M['X_genes'])
    ix = np.ix_(keep, keep)
    Yc = comm[ix]
    Yc = Yc / Yc[~np.eye(len(Yc), dtype=bool)].max()
    xyz = R[['ccf_x_R', 'ccf_y_R', 'ccf_z_R']].to_numpy()[keep] / 1000
    p95, pfull = pcs(X)
    exist = W[ix] > 0
    np.fill_diagonal(exist, False)
    np.savez_compressed(OUT / 'sc211.npz', X=X.astype(np.float32), genes=genes, X_pca=p95, X_pca_full=pfull,
                        Y=S[ix], Y_comm=Yc, exist=exist, coords=xyz, labels=R.acronym.to_numpy()[keep].astype('U'),
                        network_labels=R.major_region.to_numpy()[keep].astype('U'))
    off = ~np.eye(len(keep), dtype=bool)
    info['sc211'] = dict(n_regions=len(keep), dropped=R.acronym.to_numpy()[np.setdiff1d(np.arange(len(R)), keep)].tolist(),
                         n_genes=X.shape[1], genes_dropped=int(nd), n_pcs_95=p95.shape[1],
                         edge_density=float(exist[off].mean()), asymmetric_pairs=float((exist != exist.T)[off].mean()),
                         comm_beta=BETA)
    (OUT / 'manifest.json').write_text(json.dumps(dict(date=str(date.today()), script='scripts/build_mouse_bench.py',
                                                       **info), indent=1))
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
