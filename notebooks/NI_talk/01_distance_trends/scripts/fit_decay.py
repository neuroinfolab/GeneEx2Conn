"""Ch1 step 1: fit distance decay for FC, SC and CGE on shared bins; write cache/ and tables/decay_params.csv.

For every modality x edge mask (full, intra) x region set (cortex, all):
  - binned mean / SD / n on shared bins (2.5 mm, 0 to the 99th-percentile full-brain distance)
  - global fits: FC exp, SC exp_amp (SC > 0 edges only), CGE and CGE_pca exp + poly3
    (CGE = raw, the default in figures; CGE_pca = correlation of the 95%-variance PC scores, the
    `transcriptome_PCA_95var` input of the PCA-input models in the NeurIPS benchmark)
  - focal per-region fits: FC exp, SC exp_amp
  - intra mask: L-L and R-R binned means as a check; SC: fraction of edges with SC > 0 per bin
Fitted curves are sampled on a common grid and cached, so figure scripts never import model code.

Run from anywhere (CPU, ~3 min, mostly imports):
  python notebooks/NI_talk/01_distance_trends/scripts/fit_decay.py [--bin-mm 2.5] [--pct 99]
The default 2.5 mm bins write cache/ and tables/decay_params.csv; other bin widths write cache/bin_<w>mm/ and
tables/bin_<w>mm/ (see decay.out_dirs), so the default outputs read by the slide scripts are never overwritten.
"""
import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _shared import paths  # noqa: E402
from _shared import data as sd  # noqa: E402
from _shared import decay  # noqa: E402

CH = paths.chapter_dir(1)
GLOBAL_FORMS = {'FC': ['exp'], 'SC': ['exp_amp'], 'CGE': ['exp', 'poly3'], 'CGE_pca': ['exp', 'poly3']}
FOCAL_FORM = {'FC': 'exp', 'SC': 'exp_amp'}
N_GRID = 200


def main(bin_mm, pct):
    cache, tables = decay.out_dirs(CH, bin_mm)
    cache.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    D = sd.load_dist('all')
    mats = {'FC': sd.load_hcp('FC'), 'SC': sd.load_hcp('SC'), 'CGE': sd.load_cge(), 'CGE_pca': sd.load_cge(run_PCA='95var')}
    # PCA depends on the region set, so the cortex CGE_pca uses a PCA fit on the 400 cortical regions (padded to 456)
    cge_pca_cortex = np.full_like(mats['CGE_pca'], np.nan)
    cge_pca_cortex[:400, :400] = sd.load_cge('cortex', run_PCA='95var')
    at = sd.atlas('all')
    n = D.shape[0]
    iu = np.triu_indices(n, k=1)
    edges = decay.shared_bins(D[iu], bin_mm=bin_mm, pct=pct)
    x_grid = np.linspace(0, edges[-1], N_GRID)

    # Edge table for figure scripts (all 456 regions; subsets are taken by index and hemisphere).
    np.savez_compressed(
        cache / 'edges_S456.npz', i=iu[0], j=iu[1], d=D[iu].astype(np.float32),
        **{m: M[iu].astype(np.float32) for m, M in mats.items()}, CGE_pca_cortex=cge_pca_cortex[iu].astype(np.float32),
        hemisphere=at['hemisphere'].to_numpy().astype('U1'), label=at['label'].to_numpy().astype(str),
        coords=at[['mni_x', 'mni_y', 'mni_z']].to_numpy(), bin_edges=edges)

    rows = []
    for regions, nr in sd.N_REGIONS.items():
        Dr = D[:nr, :nr]
        for mask in ['full', 'intra']:
            emask = sd.edge_mask(mask, regions)
            for m, M in mats.items():
                Mr = (cge_pca_cortex if (m == 'CGE_pca' and regions == 'cortex') else M)[:nr, :nr]
                usable = emask & np.isfinite(Mr)
                if m == 'SC':
                    usable &= Mr > 0
                sel = np.triu(usable, k=1)
                d, y = Dr[sel], Mr[sel]
                out = dict(bin_edges=edges, x_grid=x_grid, **{f'bin_{k}': v for k, v in decay.binned_stats(d, y, edges).items()})

                for form in GLOBAL_FORMS[m]:
                    fit = decay.fit_global(d, y, edges, form)
                    out[f'global_{form}'] = fit['params']
                    out[f'curve_{form}'] = decay.predict(form, fit['params'], x_grid)
                    rows.append(dict(modality=m, mask=mask, regions=regions, fit=f'global_{form}',
                                     **dict(zip(fit['names'], fit['params'])),
                                     r2_edges=fit['r2_edges'], r2_bins=fit['r2_bins'],
                                     n_edges=fit['n_edges'], n_bins=fit['n_bins']))

                if m in FOCAL_FORM:
                    form = FOCAL_FORM[m]
                    fmask = emask & (Mr > 0) if m == 'SC' else emask
                    params, failed, at_bound = decay.fit_focal(Dr, Mr, fmask, form)
                    curves = np.full((nr, N_GRID), np.nan)
                    for r in np.flatnonzero(~failed):
                        curves[r] = decay.predict(form, params[r], x_grid)
                    out.update(focal_params=params, focal_failed=failed, focal_at_bound=at_bound,
                               focal_curves=curves.astype(np.float32),
                               focal_names=np.array(decay.FORMS[form]['names']))
                    ok = ~failed
                    summ = {f'{k}': np.nanmedian(params[ok, c]) for c, k in enumerate(decay.FORMS[form]['names'])}
                    rows.append(dict(modality=m, mask=mask, regions=regions, fit=f'focal_{form}_median', **summ,
                                     n_regions=nr, n_failed=int(failed.sum()), n_at_bound=int(at_bound.sum())))

                if mask == 'intra':
                    for h in ['L', 'R']:
                        hsel = sel & sd.edge_mask(h * 2, regions)
                        st = decay.binned_stats(Dr[hsel], Mr[hsel], edges)
                        out[f'bin_mean_{h}'] = st['mean']
                if m == 'SC':  # density: fraction of masked edges with SC > 0, per bin
                    allsel = np.triu(emask, k=1)
                    out['sc_density'] = decay.binned_stats(Dr[allsel], (Mr[allsel] > 0).astype(float), edges)['mean']

                np.savez_compressed(cache / f'fits_{m}_{mask}_{regions}.npz', **out)
                print(f'{m:4s} {mask:6s} {regions:7s} n_edges={sel.sum()}')

    cols = ['modality', 'mask', 'regions', 'fit', 'SA_lambda', 'SA_inf', 'SA_amp', 'c0', 'c1', 'c2', 'c3',
            'r2_edges', 'r2_bins', 'n_edges', 'n_bins', 'n_regions', 'n_failed', 'n_at_bound']
    df = pd.DataFrame(rows).reindex(columns=cols)
    df.to_csv(tables / 'decay_params.csv', index=False, float_format='%.5g')

    sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=paths.REPO_ROOT,
                         capture_output=True, text=True).stdout.strip()
    manifest = dict(script='scripts/fit_decay.py', date=str(date.today()), git=sha, bin_mm=bin_mm, pct=pct,
                    bin_range_mm=[float(edges[0]), float(edges[-1])], n_bins=len(edges) - 1,
                    inputs=dict(FC="load_connectome('S456', dataset='HCP', measure='FC')",
                                SC="load_connectome('S456', dataset='HCP', measure='SC')  # log1p(count)/max",
                                CGE="corrcoef(load_transcriptome('S456', gene_list='0.2'))",
                                CGE_pca="load_cge(regions, run_PCA='95var'): corrcoef of 95%-variance PC scores (PCA fit on the region set)",
                                dist='cdist of S456 MNI centroids'),
                    files=sorted(p.name for p in cache.glob('*.npz')))
    (cache / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(df.to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bin-mm', type=float, default=decay.BIN_MM)
    ap.add_argument('--pct', type=float, default=99)
    a = ap.parse_args()
    main(a.bin_mm, a.pct)
