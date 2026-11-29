"""Ch7 checkpoint 2b/2c: SC transfer between human and mouse on the homology-matched domain (D7.11; NI_seminar §7c).

Inputs: homology/cache/transfer_inputs.npz (prep_transfer.py, checkpoint 2a): X_{sp} (n x 3,300 orthologs, same gene
order, Beauchamp-centred, one global RMS scale per species), Y_{sp} (symmetric, NaN = excluded), E_{sp} (existence
labels: human consensus >= 0.5, mouse Y > 0), D_{sp}, matched_{sp}, group_{sp}, names_{sp}.
  human: 221 matched S456 RH + cerebellum parcels, Y = SC_QSI_INVVOL_MEDLOG (dense: every pair > 0, 85% consensus edges)
  mouse: 213 Oh regions (SUBd / SUBv NaN), Y = D7.7 symmetrised NCD median-log (11.5% > 0); 133 matched with a target

Runs (one model fit each; repo SMT built directly, no sim_run, no repo edits while Ch9 runs):
  transfer   --src human --tgt mouse (2b) / --src mouse --tgt human (2c): train on every source pair (10% of source
             regions held out for the scheduler / early stopping), predict every target pair zero-shot.
  null       the same with the source genes permuted (one fixed permutation of the 3,300 columns, source side only),
             so each regional profile keeps its spatial structure but gene identity no longer matches the target.
  ceiling    --src = --tgt: in-species SMT, 5-fold random region CV (test pairs = test x test regions, as the repo's
             random CV); the 5 folds are separate jobs and are pooled in the report.
Coordinates are zeroed (MNI vs CCFv3 are not comparable; the plain SMT does not use them).
Model: the Ch6 SMT config (06_mouse_prediction/scripts/smt_mouse_sweep.yml best_parameters: 60-token, d_model 128,
4 layers x 4 heads, lr 3e-4, 70 epochs, no augmentation), loss --loss mse (plain SMT) or two_part (Ch6 two_part_smt.py:
existence head + MSE on existing edges, prediction = p(edge) x strength). For the two-part form the existence labels
are E_{src} (for human: consensus >= 0.5, since every human pair is > 0), looked up per pair by index.

Outputs: cache/transfer_preds/<src>2<tgt>_<loss>[_null|_f<k>].npz with P (n_tgt x n_tgt, NaN = not predicted),
P_exist / P_strength (two-part), meta. Report: tables/ch7_transfer_results.csv (all target pairs and matched x matched;
AUROC / AUPRC / r / r on existing edges / R² / Spearman on edges), with target-fit baselines (distance exponential,
CGE, CGE + distance; in-sample, optimistic; distance = free-amplitude exponential).

  python notebooks/NI_talk/07_cross_species/scripts/train_transfer.py fit --src human --tgt mouse --loss mse   (GPU job)
  python .../train_transfer.py submit [--loss mse|two_part ...] [--skip-null] [--dry-run]   (--nice N to yield to other chapters)
  python .../train_transfer.py report
Run from the repo root.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
try:
    import numpy as np  # noqa: E402
except ImportError:  # `submit` runs with the login-node python (no numpy; it needs sbatch)
    np = None

from _shared import paths  # noqa: E402

CH = paths.chapter_dir(7)
INPUTS = CH / 'homology/cache/transfer_inputs.npz'
OUT = CH / 'cache/transfer_preds'
CFG = paths.chapter_dir(6) / 'scripts/smt_mouse_sweep.yml'
N_FOLDS = 5
SEED = 42


def load_inputs():
    z = np.load(INPUTS, allow_pickle=True)
    return {k: z[k] for k in z.files}


LOWRANK_CFG = paths.chapter_dir(5) / 'scripts/bilinear_lowrank_sc_sweep.yml'
LOWRANK_OVERRIDES = dict(lambda_reg=1e-4, reduced_dim=10)  # Ch5 SC sweep: folds chose 1e-4 to 1e-5, rank 10-15
SRC_MATCHED_TAG = 'src133'  # mouse source restricted to the matched regions with a target


def loss_tag(loss, lam, pw, model='smt', form='pos'):
    if model == 'lowrank':
        return 'lowrank'
    if loss == 'mse':
        return 'mse'
    return f"{'twohead' if form == 'all' else 'twopart'}_l{lam:g}_pw{pw:g}"


def run_name(src, tgt, tag, null=False, fold=None, seed=SEED, src_rows='all'):
    return (f'{src}2{tgt}_{tag}' + (f'_{SRC_MATCHED_TAG}' if src_rows == 'matched' and src == 'mouse' else '')
            + ('_null' if null else '') + (f'_s{seed}' if seed != SEED else '')
            + (f'_f{fold}' if fold is not None else ''))


def exist_key(src):
    """Existence labels for the two-part head: mouse Y > 0; human the density-matched label (top q of matched pairs by
    Y, q = mouse matched edge density), since human consensus >= 0.5 marks 85% of pairs (D7.12)."""
    return 'E_dm_human' if src == 'human' else 'E_mouse'


def pair_index(Y, rows):
    """Ordered pairs (i, j), i != j, both in rows, with a finite target."""
    rows = np.asarray(rows)
    I, J = np.meshgrid(rows, rows, indexing='ij')
    keep = (I != J) & np.isfinite(Y[I, J])
    return np.column_stack([I[keep], J[keep]])


def region_folds(rows):
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(rows)
    return np.array_split(perm, N_FOLDS)


# ---------------------------------------------------------------------------------------------------------- fitting
def build_model(input_dim, loss, lam, pw, exist_labels, model='smt', form='pos'):
    import torch
    paths.enter_repo()
    sys.path.insert(0, str(paths.chapter_dir(6) / 'scripts'))
    from models.smt import SharedSelfAttentionModel
    from sim.sim_utils import load_best_parameters
    from two_part_smt import TwoPartLoss, TwoPartSMT
    if model == 'lowrank':  # expression-only linear reference: repo bilinear low-rank, Ch5 SC-tuned parameters, MSE
        from models.bilinear import BilinearLowRank
        cfg = {**load_best_parameters(str(LOWRANK_CFG), input_dim), **LOWRANK_OVERRIDES}
        return BilinearLowRank(**cfg)

    cfg = load_best_parameters(str(CFG), input_dim)
    cfg.pop('sc_loss', None)
    cfg['aug_prob'], cfg['aug_style'] = 0.0, 'none'
    if loss == 'mse':
        return SharedSelfAttentionModel(**cfg)

    class LabelledTwoPartLoss(TwoPartLoss):
        """TwoPartLoss with existence labels looked up per pair (the model keeps the last batch's pair indices)."""

        def __call__(self, pred, target, *args, **kwargs):
            m = self.model
            s = m.strength_out.float().reshape(-1)
            logit = m.exist_logit.float().reshape(-1)
            y = target.float().reshape(-1).to(s.device)
            e = m.exist_labels[m.last_idx.cpu().long()].to(s.device)
            if self.form == 'all':  # repo two-head form (D5.6): strength MSE on every pair
                strength = torch.nn.functional.mse_loss(s, y)
            else:
                pos = e.bool()
                strength = torch.nn.functional.mse_loss(s[pos], y[pos]) if pos.any() else s.sum() * 0.0
            bce = torch.nn.functional.binary_cross_entropy_with_logits(
                logit, e, pos_weight=torch.tensor(self.pos_weight, device=s.device))
            return strength + self.lambda_exist * bce

    class LabelledTwoPartSMT(TwoPartSMT):
        def forward(self, x, coords, idx):
            self.last_idx = idx
            return super().forward(x, coords, idx)

    m = LabelledTwoPartSMT(**cfg, two_part_form=form, lambda_exist=lam, pos_weight=pw)
    m.criterion = LabelledTwoPartLoss(m, form, lam, pw)
    m.exist_labels = torch.tensor(exist_labels, dtype=torch.float32)
    return m


class PairDataset:
    """Ordered region pairs -> ([x_i || x_j], y_ij, zero coords, index); the loader interface of RegionPairDataset."""

    def __init__(self, X, Y, pairs):
        import torch
        self.X = torch.tensor(X, dtype=torch.float32)
        self.pairs = torch.tensor(pairs, dtype=torch.long)
        y = Y[pairs[:, 0], pairs[:, 1]]
        self.y = torch.tensor(np.nan_to_num(y), dtype=torch.float32)
        self.coords = torch.zeros(6)
        self.cat = torch.cat

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, k):
        i, j = self.pairs[k]
        return self.cat([self.X[i], self.X[j]]), self.y[k], self.coords, k


def predict(model, ds):
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=2048, shuffle=False, num_workers=2)
    p, _ = model.predict(loader)
    out = {'P': np.asarray(p, dtype=np.float32).reshape(-1)}
    if hasattr(model, 'predict_strength'):
        out['P_strength'] = model.predict_strength(loader)
        out['P_exist'] = model.predict_existence(loader)
    return out


def fit(a):
    import torch
    T = load_inputs()
    torch.manual_seed(a.seed)  # initialisation / batch order; region folds and the validation split stay at SEED
    np.random.seed(a.seed)
    name = run_name(a.src, a.tgt, loss_tag(a.loss, a.lam, a.pw, a.model, a.form), a.null, a.fold, a.seed, a.src_rows)
    Xs, Ys, Es = T[f'X_{a.src}'].astype(np.float32), T[f'Y_{a.src}'].astype(np.float32), T[exist_key(a.src)]
    if a.null:
        Xs = Xs[:, np.random.default_rng(a.seed).permutation(Xs.shape[1])]  # one permutation per seed
    Xt, Yt = T[f'X_{a.tgt}'].astype(np.float32), T[f'Y_{a.tgt}'].astype(np.float32)
    rows_s = np.flatnonzero(np.isfinite(Ys).sum(1) > 0)
    if a.src_rows == 'matched':  # train on the source's matched regions only (mouse: 133 with a target)
        rows_s = np.intersect1d(rows_s, T[f'matched_{a.src}'])
    if a.src == a.tgt:  # in-species ceiling: region CV fold a.fold
        test_rows = region_folds(rows_s)[a.fold]
        train_rows = np.setdiff1d(rows_s, test_rows)
        rng = np.random.default_rng(SEED + 1)
        val_rows = rng.choice(train_rows, max(2, len(train_rows) // 10), replace=False)
        pred_pairs = pair_index(Yt, test_rows)
    else:
        rng = np.random.default_rng(SEED + 1)
        val_rows = rng.choice(rows_s, max(2, len(rows_s) // 10), replace=False)
        train_rows = np.setdiff1d(rows_s, val_rows)
        rows_t = np.flatnonzero(np.isfinite(Yt).sum(1) > 0)
        pred_pairs = pair_index(Yt, rows_t)
    tr, va = pair_index(Ys, train_rows), pair_index(Ys, val_rows)
    src_pairs = np.concatenate([tr, va])
    ds = PairDataset(Xs, Ys, src_pairs)
    model = build_model(2 * Xs.shape[1], a.loss, a.lam, a.pw, Es[src_pairs[:, 0], src_pairs[:, 1]].astype(np.float32),
                        a.model, a.form)
    model.to(model.device)
    print(f'{name}: train {len(tr)} pairs ({len(train_rows)} regions), '
          f'val {len(va)} ({len(val_rows)}), predict {len(pred_pairs)} {a.tgt} pairs', flush=True)
    model.fit(ds, np.arange(len(tr)), np.arange(len(tr), len(src_pairs)), verbose=True)

    pr = predict(model, PairDataset(Xt, Yt, pred_pairs))
    n = len(Yt)
    out = {}
    for k, v in pr.items():
        M = np.full((n, n), np.nan, dtype=np.float32)
        M[pred_pairs[:, 0], pred_pairs[:, 1]] = v
        out[k] = M
    OUT.mkdir(parents=True, exist_ok=True)
    meta = dict(src=a.src, tgt=a.tgt, model=a.model, loss=a.loss, form=a.form, lam=a.lam, pw=a.pw, null=a.null, fold=a.fold,
                seed=a.seed, src_rows=a.src_rows, n_src_regions=len(rows_s), exist_labels=exist_key(a.src),
                n_train_pairs=len(tr), n_val_pairs=len(va),
                config=str((LOWRANK_CFG if a.model == 'lowrank' else CFG).name))
    f = OUT / f'{name}.npz'
    np.savez_compressed(f, **out, pred_pairs=pred_pairs, meta=json.dumps(meta))
    print('saved', f)


# ------------------------------------------------------------------------------------------------------ submission
TRANSFER_SEEDS = (42, 43, 44)


DIRECTIONS = (('human', 'mouse', 'all'), ('mouse', 'human', 'matched'), ('mouse', 'human', 'all'))


def runs(stage, model='smt'):
    """stage 'ceiling': in-species 5-fold CV on both cross-species targets (seed 42);
    'transfer': human -> mouse, mouse -> human trained on the matched mouse regions (main, src133) and on all 211, each
    with true and gene-permuted source (the permuted control only for the SMT), TRANSFER_SEEDS each."""
    if stage == 'ceiling':
        return [dict(src=s, tgt=s, null=False, fold=k, seed=SEED, src_rows='all') for s in ('human', 'mouse')
                for k in range(N_FOLDS)]
    nulls = (False, True) if model == 'smt' else (False,)
    return [dict(src=s, tgt=t, null=nl, fold=None, seed=sd, src_rows=sr) for s, t, sr in DIRECTIONS
            for nl in nulls for sd in TRANSFER_SEEDS]


def submit(a):
    repo = paths.REPO_ROOT
    tag = loss_tag(a.loss, a.lam, a.pw, a.model, a.form)
    for r in runs(a.stage, a.model):
        if a.skip_null and r['null']:
            continue
        name = run_name(r['src'], r['tgt'], tag, r['null'], r['fold'], r['seed'], r['src_rows'])
        if (OUT / f'{name}.npz').exists():
            print(f'[{name}] done, skipped')
            continue
        args = (f"fit --src {r['src']} --tgt {r['tgt']} --loss {a.loss} --lam {a.lam} --pw {a.pw} --seed {r['seed']} "
                f"--model {a.model} --src_rows {r['src_rows']} --form {a.form}")
        args += ' --null' if r['null'] else ''
        args += f" --fold {r['fold']}" if r['fold'] is not None else ''
        cmd = ['sbatch', '--parsable', f'--nice={a.nice}', f'--job-name=ch7_tr_{name}', f'{HERE}/train_transfer.sbatch']
        print(f'[{name}] {args}')
        if a.dry_run:
            continue
        p = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, env={**os.environ, 'TT_ARGS': args})
        print('   ', p.stdout.strip() or p.stderr.strip())


# ---------------------------------------------------------------------------------------------------------- report
def baselines(T, tgt):
    """Target-fit references (in-sample): distance exponential, CGE, CGE + distance, over the target's valid pairs."""
    from _shared import decay
    Y, D = T[f'Y_{tgt}'].astype(float), T[f'D_{tgt}'].astype(float)
    iu = np.triu_indices(len(Y), 1)
    ok = np.isfinite(Y[iu]) & np.isfinite(D[iu])
    y, d = Y[iu][ok], D[iu][ok]
    # free-amplitude exponential (SC is not 1 at d = 0); the mouse brain needs lambda ~ 1 mm (decay.fit_global)
    mouse = tgt == 'mouse'
    fit_ = decay.fit_global(d, y, decay.shared_bins(d, bin_mm=0.25 if mouse else 2.5, pct=99), 'exp_amp',
                            p0=(0.0, 1.0, 0.5) if mouse else None,
                            bounds=([-1, 0.05, 0], [1, 200, 5]) if mouse else None)
    lam = fit_['params'][1]
    cge = np.corrcoef(T[f'X_{tgt}'].astype(float))[iu][ok]
    A = np.column_stack([np.ones_like(y), cge, np.exp(-d / lam)])
    preds = {'distance': decay.predict('exp_amp', fit_['params'], d), 'CGE': np.polyval(np.polyfit(cge, y, 1), cge),
             'CGE + distance': A @ np.linalg.lstsq(A, y, rcond=None)[0]}
    out = {}
    for k, p in preds.items():
        M = np.full(Y.shape, np.nan)
        M[iu[0][ok], iu[1][ok]] = p
        M[iu[1][ok], iu[0][ok]] = p
        out[k] = M
    return out


def score(Y, E, P, rows, Pe=None, Ps=None):
    """Metrics of P over the rows x rows pairs; existence scored by Pe and r on edges also of Ps when given."""
    from scipy import stats
    from _shared.sc_metrics import auprc, auroc, metrics
    rows = np.asarray(rows)
    I, J = np.meshgrid(rows, rows, indexing='ij')
    m = (I != J) & np.isfinite(Y[I, J]) & np.isfinite(P[I, J])
    y, p, e = Y[I, J][m], P[I, J][m], E[I, J][m].astype(bool)
    r = metrics(y, p, e)
    r['n_pairs'] = int(m.sum())
    r['edge_rate'] = float(e.mean())
    if Pe is not None and 0 < e.mean() < 1:
        r['auroc'], r['auprc'] = auroc(e, Pe[I, J][m]), auprc(e, Pe[I, J][m])
    if Ps is not None:
        r['pearson_pos_strength'] = stats.pearsonr(y[e], Ps[I, J][m][e])[0]
    if 0 < e.mean() < 1:  # recall at density: share of true edges among the top-k existence scores, k = edges
        sc = (Pe[I, J][m] if Pe is not None else p)
        r['recall_at_density'] = e[np.argsort(-sc, kind='stable')[:int(e.sum())]].mean()
    if 'auprc' in r:
        r['auprc_lift'] = r['auprc'] / r['edge_rate']
    return r


def source_rules(T, src, tgt):
    """Expression/distance rules fit on the SOURCE species and applied unchanged to the target (zero-shot, like the
    SMT): distance in relative units (d / d99 per species), CGE from the transfer X. Distance-only and CGE-only are
    monotone in d or CGE, so their ranking metrics equal the target-fit rules; the combination weights do transfer."""
    def feats(sp):
        Y, D = T[f'Y_{sp}'].astype(float), T[f'D_{sp}'].astype(float)
        iu = np.triu_indices(len(Y), 1)
        ok = np.isfinite(Y[iu]) & np.isfinite(D[iu])
        d = D[iu][ok]
        rel = d / np.percentile(d, 99)
        cge = np.corrcoef(T[f'X_{sp}'].astype(float))[iu][ok]
        return Y, iu, ok, Y[iu][ok], rel, cge
    _, _, _, ys, rs, cs = feats(src)
    Yt, iu, ok, _, rt, ct = feats(tgt)
    lams = np.linspace(0.02, 1.0, 50)  # relative length constant chosen on the source
    best = max(lams, key=lambda L: abs(np.corrcoef(np.exp(-rs / L), ys)[0, 1]))
    A_s = np.column_stack([np.ones_like(ys), cs, np.exp(-rs / best)])
    w = np.linalg.lstsq(A_s, ys, rcond=None)[0]
    pred = np.column_stack([np.ones_like(rt), ct, np.exp(-rt / best)]) @ w
    M = np.full(Yt.shape, np.nan)
    M[iu[0][ok], iu[1][ok]] = pred
    M[iu[1][ok], iu[0][ok]] = pred
    return {f'source rule ({src}-fit): CGE + distance': M}


def parse(stem):
    """'<src>2<tgt>_<tag>[_null][_s<seed>][_f<k>]' -> (model key, seed, fold)."""
    parts, seed, fold = stem.split('_'), SEED, None
    if parts[-1].startswith('f') and parts[-1][1:].isdigit():
        fold = int(parts.pop()[1:])
    if parts[-1].startswith('s') and parts[-1][1:].isdigit():
        seed = int(parts.pop()[1:])
    return '_'.join(parts) + ('_cv' if fold is not None else ''), seed, fold


def report(_):
    import pandas as pd
    T = load_inputs()
    rows = []
    for tgt in ('human', 'mouse'):
        Y, E = T[f'Y_{tgt}'].astype(float), T[f'E_{tgt}']
        domains = {'all': np.arange(len(Y)), 'matched': T[f'matched_{tgt}']}
        fits = {}  # model -> seed -> [P, Pe, Ps, n_folds], folds pooled (disjoint test blocks)
        for f in sorted(OUT.glob(f'*2{tgt}_*.npz')):
            z = np.load(f, allow_pickle=True)
            key, seed, _ = parse(f.stem)
            new = [z['P'].astype(float)] + [z[k].astype(float) if k in z else None for k in ('P_exist', 'P_strength')]
            cur = fits.setdefault(key, {}).get(seed)
            if cur is None:
                fits[key][seed] = new + [1]
            else:
                fits[key][seed] = [None if c is None else np.where(np.isfinite(n), n, c) for c, n in zip(cur[:3], new)]
                fits[key][seed].append(cur[3] + 1)
        for name, M in baselines(T, tgt).items():
            fits[f'baseline: {name}'] = {SEED: [M, None, None, 1]}
        for name, M in source_rules(T, 'mouse' if tgt == 'human' else 'human', tgt).items():
            fits[name] = {SEED: [M, None, None, 1]}
        labels = {'': E} if tgt == 'mouse' else {'': E, '_dm': T['E_dm_human']}
        for name, seeds in fits.items():
            for dom, rr in domains.items():
                per = pd.concat([pd.DataFrame([score(Y, EE, P, rr, Pe, Ps) for P, Pe, Ps, _ in seeds.values()])
                                 .add_suffix(sfx) for sfx, EE in labels.items()], axis=1)
                per = per.loc[:, ~per.columns.duplicated()]
                row = dict(target=tgt, model=name, domain=dom, n_seeds=len(seeds),
                           n_folds=max(v[3] for v in seeds.values()), **per.mean().to_dict())
                if len(seeds) > 1:
                    row.update({f'{c}_sd': per[c].std() for c in ('auroc', 'auprc', 'pearson', 'pearson_pos',
                                                                     'auroc_dm', 'auprc_dm') if c in per})
                rows.append(row)
    tab = pd.DataFrame(rows)
    out = CH / 'tables/ch7_transfer_results.csv'
    tab.to_csv(out, index=False, float_format='%.4f')
    cols = ['target', 'model', 'domain', 'n_seeds', 'n_folds', 'auroc', 'auprc_lift', 'auroc_dm', 'auprc_lift_dm',
            'recall_at_density', 'pearson', 'pearson_sd', 'pearson_pos', 'pearson_pos_strength', 'r2']
    with pd.option_context('display.width', 250):
        print(tab[[c for c in cols if c in tab]].round(3).to_string(index=False))
    print(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['fit', 'submit', 'report'])
    ap.add_argument('--src', choices=['human', 'mouse'])
    ap.add_argument('--tgt', choices=['human', 'mouse'])
    ap.add_argument('--loss', choices=['mse', 'two_part'], default='mse')
    ap.add_argument('--lam', type=float, default=1.0, help='two-part: weight of the existence BCE')
    ap.add_argument('--pw', type=float, default=1.0, help='two-part: BCE pos_weight')
    ap.add_argument('--null', action='store_true', help='permute the source genes (gene-identity null)')
    ap.add_argument('--fold', type=int, default=None, help='in-species ceiling: region CV fold (src = tgt)')
    ap.add_argument('--seed', type=int, default=SEED, help='fit: initialisation seed (and the null permutation)')
    ap.add_argument('--stage', choices=['ceiling', 'transfer'], default='transfer', help='submit: which run set')
    ap.add_argument('--skip-null', action='store_true', help='submit: leave out the gene-permutation null runs')
    ap.add_argument('--form', choices=['pos', 'all'], default='pos', help="two_part: 'pos' (zero-inflated, prediction "
                    "= p x s) or 'all' (repo two-head D5.6: MSE on all pairs + lambda BCE; prediction = s, AUROC on p)")
    ap.add_argument('--model', choices=['smt', 'lowrank'], default='smt', help='smt (default) or the bilinear low-rank '
                    'expression-only reference')
    ap.add_argument('--src_rows', choices=['all', 'matched'], default='all', help='fit: source regions used for '
                    'training (matched: mouse 133; human is all-matched already)')
    ap.add_argument('--nice', type=int, default=0, help='submit: sbatch --nice (1000 while Ch9 held the GPUs)')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    {'fit': fit, 'submit': submit, 'report': report}[a.mode](a)
