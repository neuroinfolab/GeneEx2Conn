"""Ch7 step 6: zero-shot mouse FC from human-trained SMTs, against mouse-fit baselines and the noise ceiling.

Test set: cache/xspecies_test.npz (build_xspecies.py): mouse X (77 ROIs x 2,867 ortholog genes, human gene order),
Y = mean awake FC (77 x 77, right hemisphere), per-mouse FC, CCFv3 distances.

Models (cache/models/, train_xspecies_smt.sbatch): gene-only SMT (shared_transformer) on human FC, HCP / UKBB,
true and spin-null transcriptome. Built from models/configs/shared_transformer_sweep_config.yml best_parameters and
loaded from the saved state_dict. For each mouse X variant (srs, srs_qn, rank), every ordered ROI pair (i, j) is
predicted from [x_i || x_j]; P is symmetrised as (P + P^T) / 2. Sanity check: the same model on the human X and FC.

Baselines (D7.3; fit on mouse, in-sample, so they are optimistic): distance, CGE, CGE + distance
(xspecies_baselines.py, shared with plot_xspecies.py).
Noise ceiling: leave-one-mouse-out r (each mouse's FC vs the Fisher-z mean of the other nine), mean +- SD.
Metric: Pearson r over the 2,926 pairs for every model (no partial correlations).

Needs a GPU (flash-attn): eval_xspecies.sbatch.
  python notebooks/NI_talk/07_cross_species/scripts/eval_xspecies.py
"""
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from _shared import paths  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from xspecies_baselines import baseline_matrices  # noqa: E402

paths.enter_repo()
import torch  # noqa: E402
from models.smt import SharedSelfAttentionModel  # noqa: E402
from sim.sim_utils import load_best_parameters  # noqa: E402
from data.data_load import load_connectome, load_transcriptome  # noqa: E402

CH = paths.chapter_dir(7)
# name -> (checkpoint, human gene_norm used in training). '_srs' models were trained on human X renormalised per gene
# across parcels (D7.6); the others on the default AHBA X.
MODELS = {f'{ds}_smt{gn_tag}{"_spin" if null else ""}':
          (CH / f'cache/models/{ds}_smt_mouseorth{gn_tag}{"_spin" if null else ""}.pt', gn)
          for gn_tag, gn in (('', None), ('_srs', 'srs')) for ds in ('HCP', 'UKBB') for null in (False, True)}
VARIANTS = ('srs', 'srs_gqn', 'srs_qn', 'rank')
CFG = paths.REPO_ROOT / 'models/configs/shared_transformer_sweep_config.yml'


def upper(M):
    return M[np.triu_indices(len(M), 1)]


def predict_pairs(model, X, batch=4096):
    """Symmetrised prediction matrix for all ordered pairs of rows of X."""
    n = len(X)
    i, j = np.nonzero(~np.eye(n, dtype=bool))
    Xt = torch.tensor(X, dtype=torch.float32, device=model.device)
    P = np.zeros((n, n))
    with torch.no_grad():
        for s in range(0, len(i), batch):
            ii, jj = i[s:s + batch], j[s:s + batch]
            x = torch.cat([Xt[ii], Xt[jj]], dim=1)
            coords = torch.zeros(len(ii), 6, device=model.device)  # unused by the gene-only SMT
            P[ii, jj] = model(x, coords, torch.zeros(len(ii), dtype=torch.long, device=model.device)).cpu().numpy()
    return (P + P.T) / 2


def load_model(ckpt, n_genes):
    model = SharedSelfAttentionModel(**load_best_parameters(str(CFG), input_dim=2 * n_genes)).to('cuda')
    model.load_state_dict(torch.load(ckpt, map_location='cuda'))
    model.eval()
    return model


def main():
    T = dict(np.load(CH / 'cache/xspecies_test.npz'))
    Y, D, n_genes = T['Y'].astype(float), T['D'].astype(float), T['X_srs'].shape[1]
    y = upper(Y)
    rows = []

    # human sanity inputs (same gene list and order), per training normalisation
    Xh_by_norm = {gn: np.asarray(load_transcriptome(parcellation='S456', gene_list='mouse_orth', sort_genes='refgenome',
                                                    gene_norm=gn), float) for gn in (None, 'srs')}
    human_fc = {ds: load_connectome(parcellation='S456', dataset=ds, measure='FC') for ds in ('HCP', 'UKBB')}

    preds = {}
    for name, (ckpt, gn) in MODELS.items():
        Xh = Xh_by_norm[gn]
        ok_h = ~np.isnan(Xh).any(1)
        if not ckpt.exists():
            print(f'skip {name}: {ckpt} missing')
            continue
        model = load_model(ckpt, n_genes)
        ds = name.split('_')[0]
        Ph = predict_pairs(model, Xh[ok_h])
        Fh = human_fc[ds][np.ix_(ok_h, ok_h)]
        r_h = stats.pearsonr(upper(Ph), upper(Fh))[0]
        for v in VARIANTS:
            P = predict_pairs(model, T[f'X_{v}'])
            preds[f'{name}__{v}'] = P
            rows.append(dict(model=name, family='SMT (human-trained, zero-shot)', x_variant=v, human_gene_norm=gn or 'none',
                             pearson_r=stats.pearsonr(upper(P), y)[0], spearman_rho=stats.spearmanr(upper(P), y)[0],
                             r_human_insample=r_h))
        print(f'{name}: human in-sample r {r_h:.3f}; mouse r ' +
              ', '.join(f"{r['x_variant']} {r['pearson_r']:.3f}" for r in rows if r['model'] == name), flush=True)

    # mouse-fit baselines (in-sample)
    B, dist_params = baseline_matrices(T)
    lam = dist_params[1]
    for k, M in B.items():
        p = upper(M)
        rows.append(dict(model=k, family='mouse-fit baseline (in-sample)', x_variant='combZ' if 'CGE' in k else '',
                         pearson_r=stats.pearsonr(p, y)[0], spearman_rho=stats.spearmanr(p, y)[0]))

    # noise ceiling: leave-one-mouse-out
    fm = np.clip(T['fc_mice'].astype(float), -0.999999, 0.999999)
    z = np.arctanh(fm)
    lomo = [stats.pearsonr(upper(fm[k]), upper(np.tanh(np.delete(z, k, 0).mean(0))))[0] for k in range(len(fm))]
    rows.append(dict(model='noise ceiling (leave-one-mouse-out)', family='reference', x_variant='',
                     pearson_r=float(np.mean(lomo)), pearson_r_sd=float(np.std(lomo))))

    res = pd.DataFrame(rows)
    res.to_csv(CH / 'tables/xspecies_results.csv', index=False, float_format='%.4f')
    np.savez_compressed(CH / 'cache/xspecies_preds.npz', Y=Y, D=D, **{k.replace(' ', '_'): v for k, v in preds.items()},
                        acronym=T['acronym'], division=T['division'], distance_fit=np.array(dist_params))
    (CH / 'cache/manifest_eval.json').write_text(json.dumps(dict(date=str(date.today()), script='scripts/eval_xspecies.py',
                                                                 models={k: str(v[0]) for k, v in MODELS.items()},
                                                                 distance_lambda_mm=float(lam)), indent=1))
    print(res.to_string(index=False))


if __name__ == '__main__':
    main()
