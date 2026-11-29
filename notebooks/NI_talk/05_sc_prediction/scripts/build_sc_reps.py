"""Ch5 prep: SC representations (data/sc_transforms.py) + basic stats for the three HCP-YA S456 SC targets.

This is the only Ch5 figure input step that imports the repo (slow: ~2-3 min, mostly imports). Figure scripts read
its cache and the pilot predictions only, so they rerun in seconds.

Targets (load_connectome measures; each scaled to [0, 1]):
  SC              DSI Studio group-template streamline count, log1p (the original placeholder; sparse, 18%)
  SC_QSI          QSIRecon population mean of log1p(sift_radius2_count) over 1,064 subjects (dense)
  SC_QSI_INVVOL   same with sift_invnodevol_radius2_count (/ node volume; Conn2Conn's metric; main SC target, D5.4)
Edge existence (AUROC labels, confusion matrices): SC > 0 for SC; present in >= 50% of subjects for SC_QSI*
(consensus_frac.npy from data/build_hcp_sc_qsirecon.py).
Representations per target (on its own graph):
  SC         the target itself
  SC_med     SC_QSI_INVVOL only, a candidate target scale (not yet adopted): per subject log1p(w / c) with c = the median
             positive weight over all subjects and edges, then the mean over subjects, / max. The current target's
             log1p barely compresses (weights << 1), so this is the same recipe in a genuinely compressed log space
  cos        connection-profile cosine similarity, excluding the pair itself
  hop2/hop3  strength-normalised walks of exactly 2 / 3 steps
  comm_b<B>  weighted communicability, beta in BETAS (comm_b0.5 is the figure default: direct edges dominate)
Writes:
  cache/sc_reps_S456.npz      <target>_<rep>, <target>_exist, FC, dist, network, hemisphere, label
  tables/sc_basic_stats.csv   per target: density (full / intra / inter / consensus), weight quantiles, strengths
  tables/sc_reps_stats.csv    per target x rep: distribution + Pearson/Spearman with the target, FC and distance
                              (all off-diagonal edges, and FC over non-edges)

  python notebooks/NI_talk/05_sc_prediction/scripts/build_sc_reps.py
"""
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from _shared import paths  # noqa: E402
from _shared import data as sd  # noqa: E402
from data import sc_transforms as st  # noqa: E402
from data.data_load import qsirecon_sc_dir  # noqa: E402

CH = paths.chapter_dir(5)
TARGETS = ('SC', 'SC_QSI', 'SC_QSI_INVVOL')
BETAS = (0.5, 1, 2, 5)
CONSENSUS = 0.5


def existence(target, W):
    if target == 'SC':
        return W > 0
    E = np.load(f'{qsirecon_sc_dir("S456", target)}/consensus_frac.npy') >= CONSENSUS
    np.fill_diagonal(E, False)
    return E


def median_scaled(target):
    """Population mean of per-subject log1p(w / c), c = median positive weight (all subjects, edges); / max."""
    d = qsirecon_sc_dir('S456', target)
    U = np.load(f'{d}/connectomes_upper.npy')  # per-subject log1p(w), float32
    np.expm1(U, out=U)
    c = float(np.median(U[U > 0]))
    np.log1p(U / np.float32(c), out=U)
    n = 456
    M = np.zeros((n, n))
    M[np.triu_indices(n, 1)] = U.mean(0, dtype=np.float64)
    M = M + M.T
    return M / M.max(), c


def representations(W):
    reps = {'SC': W, 'cos': st.profile_cosine(W)}
    for nh in (2, 3):
        reps[f'hop{nh}'] = st.n_hop(W, nh)
    for b in BETAS:
        reps[f'comm_b{b:g}'] = st.communicability(W, beta=b)
    return reps


def sc_basic_stats(target, W, E):
    off = ~np.eye(len(W), dtype=bool)
    w = W[off]
    pos = w[w > 0]
    s = W.sum(axis=1)
    row = dict(target=target, n=len(W), symmetric=bool(np.allclose(W, W.T)), density=(w > 0).mean(),
               density_exist=E[off].mean(),
               **{f'density_{m}': (W[sd.edge_mask(m, 'all')] > 0).mean() for m in ('intra', 'inter')})
    row.update({f'w_pos_q{int(q * 100):02d}': np.quantile(pos, q) for q in (0.01, 0.25, 0.5, 0.75, 0.99)})
    row.update(w_pos_min=pos.min(), degree_min=int((W > 0).sum(1).min()), strength_min=s.min(),
               strength_median=np.median(s), strength_max=s.max(), isolated=int((s == 0).sum()), skew=stats.skew(w))
    return row


def rep_stats(target, name, M, W, E, FC, D):
    iu = np.triu_indices(len(M), k=1)
    x, sc, e, fc, d = M[iu], W[iu], E[iu], FC[iu], D[iu]
    row = dict(target=target, rep=name, frac_pos=(x > 1e-12).mean(), mean=x.mean(), sd=x.std(), skew=stats.skew(x),
               **{f'q{int(q * 100):02d}': np.quantile(x, q) for q in (0.01, 0.5, 0.99)}, max=x.max())
    for lab, y in [('SC', sc), ('FC', fc), ('dist', d)]:
        row[f'pearson_{lab}'] = stats.pearsonr(x, y)[0]
        row[f'spearman_{lab}'] = stats.spearmanr(x, y)[0]
    ne = ~e  # how much the representation says about FC where there is no (consensus) edge
    row['spearman_FC_nonedge'] = stats.spearmanr(x[ne], fc[ne])[0] if ne.sum() > 2 and x[ne].std() > 0 else np.nan
    return row


def main():
    for sub in ('cache', 'tables'):
        (CH / sub).mkdir(exist_ok=True)
    FC, D = sd.load_hcp('FC', 'all'), sd.load_dist('all')
    out, basic, rows = dict(FC=FC.astype(np.float32), dist=D.astype(np.float32)), [], []
    for target in TARGETS:
        W = sd.load_hcp(target, 'all')
        E = existence(target, W)
        out[f'{target}_exist'] = E
        basic.append(sc_basic_stats(target, W, E))
        reps = representations(W)
        if target == 'SC_QSI_INVVOL':
            reps['SC_med'], out['SC_QSI_INVVOL_median_weight'] = median_scaled(target)
        for name, M in reps.items():
            out[f'{target}_{name}'] = M.astype(np.float32)
            rows.append(rep_stats(target, name, M, W, E, FC, D))
    at = sd.atlas('all')
    np.savez_compressed(CH / 'cache/sc_reps_S456.npz', **out, network=at['network_label'].to_numpy().astype(str),
                        hemisphere=at['hemisphere'].to_numpy().astype('U1'), label=at['label'].to_numpy().astype(str))
    pd.DataFrame(basic).to_csv(CH / 'tables/sc_basic_stats.csv', index=False, float_format='%.4g')
    pd.DataFrame(rows).to_csv(CH / 'tables/sc_reps_stats.csv', index=False, float_format='%.4g')

    sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=paths.REPO_ROOT,
                         capture_output=True, text=True).stdout.strip()
    manifest = dict(script='scripts/build_sc_reps.py', date=str(date.today()), git=sha, betas=list(BETAS),
                    targets=list(TARGETS), consensus=CONSENSUS, transforms='data/sc_transforms.py', keys=sorted(out))
    (CH / 'cache/manifest.json').write_text(json.dumps(manifest, indent=2))
    print(pd.DataFrame(basic).set_index('target').T.round(3).to_string())
    print(pd.DataFrame(rows).set_index(['target', 'rep'])[['frac_pos', 'skew', 'pearson_SC', 'pearson_FC',
                                                           'spearman_FC', 'pearson_dist']].round(3).to_string())


if __name__ == '__main__':
    main()
