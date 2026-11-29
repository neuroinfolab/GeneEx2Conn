"""Ch6 FC data + audit: awake mouse rs-fMRI (Gozzi lab, released with Hansen 2026) vs Oh 213 SC and Allen ISH.

Data (mouse_data.load_gozzi): 10 awake mice x 162 Allen ROIs (81 per hemisphere) x 1414 TRs (TR 1 s; scrubbed,
band-pass 0.01-0.1 Hz, no GSR). Outputs -> cache/ and tables/:
  - mean FC: Pearson r per mouse, Fisher-z averaged (162 x 162); right-hemisphere 81 x 81 for comparisons
  - Oh mapping: FC ROIs whose Allen acronym is an Oh 213 region (exact; no merging, D6.1) -> 45 regions
  - FC vs distance (81 right-hemisphere ROIs; CCFv3 centroids from the same annotation as the Oh atlas): exp fit
  - FC vs SC (p < 0.05 and all W > 0, symmetrised), CGE (z, PCA) and distance at the shared Oh regions
  - regional time-series features per ROI (z-scored BOLD, as Hansen's hctsa input), averaged over mice, with
    across-mouse reliability; features vs ISH PC1/PC2 and SC degree at the shared Oh regions.
The hctsa feature values are not in the release (only feature names and Hansen's synapse correlations), so the
features here are a small interpretable set computed from the BOLD directly.

  python notebooks/NI_talk/06_mouse_prediction/scripts/prep_fc.py   (after prep_eda.py)
"""
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '06_mouse_prediction/scripts'))  # Ch6 mouse data layer
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal, stats  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

import build_region_tables as brt  # noqa: E402
import mouse_data as md  # noqa: E402
from _shared import decay, paths  # noqa: E402

CH = paths.chapter_dir(6)
MACRO_TO_DIV = {'ISO': 'Isocortex', 'OLF': 'Olfactory Areas', 'HPF': 'Hippocampal Formation', 'CTXsp': 'Cortical Subplate',
                'STR': 'Striatum', 'PAL': 'Pallidum', 'TH': 'Thalamus', 'HY': 'Hypothalamus', 'MID': 'Midbrain',
                'MB': 'Midbrain', 'P': 'Pons', 'MY': 'Medulla', 'CB': 'Cerebellar Cortex'}
BIN_MM, MIN_N = 0.25, 20
FEATURES = {  # name: description (units)
    'bold_sd': 'BOLD SD, raw (a.u.)',
    'ac1': 'lag-1 autocorrelation',
    'ac_decay_s': 'autocorrelation 1/e time (s)',
    'spec_centroid_hz': 'spectral centroid, 0.01-0.1 Hz (Hz)',
    'low_freq_frac': 'power 0.01-0.04 / 0.01-0.1 Hz',
    'kurtosis': 'excess kurtosis',
    'skewness': 'skewness',
    'high_amp_frac': 'fraction of TRs with |z| > 2',
    'fc_strength': 'mean FC with all other ROIs',
}


def fisher_mean_fc(ts):
    fc = np.array([np.corrcoef(t) for t in ts])
    z = np.arctanh(np.clip(fc, -0.999999, 0.999999))
    F = np.tanh(z.mean(0))
    np.fill_diagonal(F, 1)
    return F, fc


def ts_features(x, tr, fc_row):
    """Features of one ROI time series x (raw); fc_row: that ROI's FC with every ROI (self excluded later)."""
    z = (x - x.mean()) / x.std()
    n = len(z)
    acf = np.correlate(z, z, 'full')[n - 1:] / n
    below = np.flatnonzero(acf < 1 / np.e)
    f, p = signal.welch(z, fs=1 / tr, nperseg=256)
    band, low = (f >= 0.01) & (f <= 0.1), (f >= 0.01) & (f <= 0.04)
    return dict(bold_sd=x.std(), ac1=acf[1], ac_decay_s=(below[0] if len(below) else n) * tr,
                spec_centroid_hz=np.sum(f[band] * p[band]) / np.sum(p[band]),
                low_freq_frac=p[low].sum() / p[band].sum(), kurtosis=stats.kurtosis(z), skewness=stats.skew(z),
                high_amp_frac=np.mean(np.abs(z) > 2), fc_strength=np.mean(np.delete(fc_row, np.argmax(fc_row))))


def upper(M, idx=None):
    if idx is not None:
        M = M[np.ix_(idx, idx)]
    return M[np.triu_indices(len(M), 1)]


def main():
    for sub in ('cache', 'tables'):
        (CH / sub).mkdir(exist_ok=True)
    g = md.load_gozzi()
    d = md.load()
    ts, rois, tr = g['ts'], g['rois'], g['tr_s']
    n_mice, n_roi, n_t = ts.shape
    F, fc_mice = fisher_mean_fc(ts)

    rh = np.flatnonzero(rois.hemisphere == 'R')
    R = rois.iloc[rh].reset_index(drop=True)
    R['division'] = R.MACRO.map(MACRO_TO_DIV)
    assert R.division.notna().all(), R.MACRO[R.division.isna()].unique()
    div_order = np.argsort([md.DIVISIONS.index(x) for x in R.division], kind='stable')  # Allen division order

    # CCFv3 centroids (right hemisphere) for the 81 ROIs, from the same annotation as the Oh atlas
    cen = brt.centroids(brt.read_nrrd(brt.ANNOT), R.ID_ALLEN.astype(int).tolist(), brt.descendants(brt.GRAPH))
    xyz = cen[['ccf_x_R', 'ccf_y_R', 'ccf_z_R']].to_numpy() / 1000
    D81 = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    F81 = F[np.ix_(rh, rh)]

    # Oh mapping (exact Allen acronym; no merging)
    oh = list(d['regions'].acronym)
    R['oh213_index'] = [oh.index(a) if a in oh else -1 for a in R.ACRO]
    shared = np.flatnonzero(R.oh213_index >= 0)
    shared = shared[np.argsort(R.oh213_index.to_numpy()[shared])]  # Oh (division) order
    oi = R.oh213_index.to_numpy()[shared]
    M = dict(np.load(CH / 'cache/mouse_matrices.npz'))
    views = {'FC': F81[np.ix_(shared, shared)], 'SC_p05_sym': M['SC_p05_sym'][np.ix_(oi, oi)],
             'SC_all_sym': md.sc_scaled((M['W_SC_all'] + M['W_SC_all'].T)[np.ix_(oi, oi)] / 2, float(M['w_min'])),
             'CGE_z': M['CGE_z'][np.ix_(oi, oi)], 'CGE_pca': M['CGE_pca'][np.ix_(oi, oi)], 'dist_mm': M['D'][np.ix_(oi, oi)]}
    comm = M['SC_p05_comm'][np.ix_(oi, oi)]
    views['SC_p05_comm_sym'] = (comm + comm.T) / 2
    views['CGE_srs'] = M['CGE_srs'][np.ix_(oi, oi)]

    # FC modelling set (D7.4 / Ch6): the right-hemisphere ROIs with ISH at their own Allen id (pull_mouse_ish.py),
    # X = combZ over the pulled genes measured in all of them, renormalised per gene with SRS (native mouse SRS)
    from abagen.correct import normalize_expression
    pulled = pd.read_csv(CH / 'cache/ish_unionize/genes.csv')
    CZ, EN, _ = md.load_gozzi_ish(R.ID_ALLEN.astype(int).tolist(), pulled.mouse_symbol)
    has_ish = ~np.isnan(CZ).all(1)
    assert set(R.ACRO[~has_ish]) == md.NO_ISH_ROIS, set(R.ACRO[~has_ish])
    k77 = np.flatnonzero(has_ish)
    full = ~np.isnan(CZ[k77]).any(0)
    X77_combZ, X77_energy = CZ[np.ix_(k77, np.flatnonzero(full))], EN[np.ix_(k77, np.flatnonzero(full))]
    X77_srs = normalize_expression(pd.DataFrame(X77_combZ), norm='srs').to_numpy()
    o77 = k77[np.argsort([md.DIVISIONS.index(x) for x in R.division.to_numpy()[k77]], kind='stable')]
    pos77 = {r: i for i, r in enumerate(k77)}
    i77 = np.array([pos77[r] for r in o77])  # division order within the 77

    rows = []
    for k, V in views.items():
        if k == 'FC':
            continue
        x, y = upper(V), upper(views['FC'])
        ok = np.isfinite(x) & np.isfinite(y)
        rows.append(dict(comparison=f'FC vs {k}', n_regions=len(oi), n_pairs=int(ok.sum()),
                         pearson_r=stats.pearsonr(x[ok], y[ok])[0], spearman_rho=stats.spearmanr(x[ok], y[ok])[0]))
    # FC vs CGE with distance regressed out of both (Fulcher-style exponential residuals would also do)
    dd = upper(views['dist_mm'])
    for k in ('SC_p05_sym', 'CGE_z'):
        x, y = upper(views[k]), upper(views['FC'])
        rx = x - np.polyval(np.polyfit(dd, x, 3), dd)
        ry = y - np.polyval(np.polyfit(dd, y, 3), dd)
        rows.append(dict(comparison=f'FC vs {k} | distance (cubic residuals)', n_regions=len(oi), n_pairs=len(x),
                         pearson_r=stats.pearsonr(rx, ry)[0], spearman_rho=stats.spearmanr(rx, ry)[0]))
    # hemisphere-order check
    iu = np.triu_indices(81, 1)
    lh = np.flatnonzero(rois.hemisphere == 'L')
    rows.append(dict(comparison='FC right vs left intra-hemisphere (hemisphere-order check)', n_regions=81,
                     n_pairs=len(iu[0]), pearson_r=np.corrcoef(F81[iu], F[np.ix_(lh, lh)][iu])[0, 1], spearman_rho=np.nan))
    comp = pd.DataFrame(rows)

    # FC distance decay (81 right-hemisphere ROIs)
    dv, fv = D81[iu], F81[iu]
    ok = np.isfinite(dv)
    edges = decay.shared_bins(dv[ok], bin_mm=BIN_MM, pct=99)
    b = decay.binned_stats(dv[ok], fv[ok], edges)
    k_bin = np.clip(np.digitize(dv[ok], edges) - 1, 0, len(edges) - 2)
    dense = b['n'][k_bin] >= MIN_N
    x_grid = np.linspace(0, edges[-1], 200)
    fit = decay.fit_global(dv[ok][dense], fv[ok][dense], edges, 'exp')
    fit_pairs = decay.fit_global(dv[ok][dense], fv[ok][dense], edges, 'exp_amp', p0=(0, 2, 1),
                                 bounds=([-0.5, 0.01, 0], [1, 100, 1]), on='edges')
    np.savez_compressed(CH / 'cache/fits_FC.npz', bin_edges=edges, x_grid=x_grid,
                        **{f'bin_{k}': v for k, v in b.items()}, curve_exp=decay.predict('exp', fit['params'], x_grid),
                        **{'curve_exp_amp@edges': decay.predict('exp_amp', fit_pairs['params'], x_grid)})
    fits = pd.DataFrame([dict(view='FC', fit='exp', SA_inf=fit['params'][0], SA_lambda=fit['params'][1],
                              r2_bins=fit['r2_bins'], r2_edges=fit['r2_edges'], n_edges=fit['n_edges']),
                         dict(view='FC', fit='exp_amp@edges', SA_inf=fit_pairs['params'][0],
                              SA_lambda=fit_pairs['params'][1], SA_amp=fit_pairs['params'][2],
                              r2_bins=fit_pairs['r2_bins'], r2_edges=fit_pairs['r2_edges'], n_edges=fit_pairs['n_edges'])])

    # time-series features (per mouse, then mean; reliability = mean pairwise Spearman of feature maps across mice)
    per = np.array([[list(ts_features(ts[m, r], tr, fc_mice[m, r]).values()) for r in rh] for m in range(n_mice)])
    feat = pd.DataFrame(per.mean(0), columns=list(FEATURES))
    rel = {}
    for j, f in enumerate(FEATURES):
        rho = stats.spearmanr(per[:, :, j].T).correlation
        rel[f] = np.nanmean(rho[np.triu_indices(n_mice, 1)])
    snr = g['snr'].set_index('ACRO')['SNR']
    feat['snr'] = snr.groupby(level=0).first().reindex(R.ACRO).to_numpy()  # SNR file lists both hemispheres

    # features vs ISH gradients and SC degree at the shared Oh regions
    Z = d['ish']['combZ_energy']
    meas = ~np.isnan(Z).any(0)
    pcs = PCA(n_components=2).fit(Z[:, meas])
    pc = pcs.transform(Z[:, meas])
    Wp = md.sc(d, 'p05')
    targets = {'ISH PC1': pc[oi, 0], 'ISH PC2': pc[oi, 1], 'SC out-degree (p<0.05)': (Wp > 0).sum(1)[oi],
               'SC in-degree (p<0.05)': (Wp > 0).sum(0)[oi]}
    assoc = pd.DataFrame({t: [stats.spearmanr(feat[f].to_numpy()[shared], v)[0] for f in feat.columns]
                          for t, v in targets.items()}, index=feat.columns)
    assoc['across_mouse_reliability'] = [rel.get(f, np.nan) for f in feat.columns]

    # save
    R.assign(**{f'ccf_{a}_mm': xyz[:, i] for i, a in enumerate('xyz')}).to_csv(CH / 'tables/fc_rois_right.csv', index=False)
    np.savez_compressed(CH / 'cache/mouse_fc.npz', F=F, F81=F81, D81=D81, div_order=div_order,
                        hemisphere=rois.hemisphere.to_numpy().astype('U1'), acronym=rois.ACRO.to_numpy().astype('U'),
                        division81=R.division.to_numpy().astype('U'), shared=shared, oh_index=oi,
                        oh_acronym=np.array(oh, dtype='U')[oi], oh_division=d['regions'].major_region.to_numpy().astype('U')[oi],
                        example_ts=ts[0].astype(np.float32), tr_s=tr, feat=feat.to_numpy(), feat_names=np.array(list(feat.columns)),
                        **{f'shared_{k}': v for k, v in views.items()},
                        idx77=o77, X77_combZ=X77_combZ[i77].astype(np.float32), X77_srs=X77_srs[i77].astype(np.float32),
                        X77_energy=X77_energy[i77].astype(np.float32), X77_genes=pulled.mouse_symbol.to_numpy()[full].astype('U'),
                        F77=F81[np.ix_(o77, o77)], D77=D81[np.ix_(o77, o77)], division77=R.division.to_numpy()[o77].astype('U'),
                        acronym77=R.ACRO.to_numpy()[o77].astype('U'))
    comp.to_csv(CH / 'tables/fc_comparisons.csv', index=False, float_format='%.4g')
    fits.to_csv(CH / 'tables/fc_decay_params.csv', index=False, float_format='%.4g')
    assoc.to_csv(CH / 'tables/ts_feature_associations.csv', float_format='%.3f')
    feat.assign(acronym=R.ACRO, division=R.division, oh213_index=R.oh213_index).to_csv(
        CH / 'tables/ts_features_right.csv', index=False, float_format='%.5g')
    audit = pd.DataFrame([dict(division=dv_, fc_rois_right=int((R.division == dv_).sum()),
                               exact_oh_matches=int(((R.division == dv_) & (R.oh213_index >= 0)).sum()),
                               oh_regions=int((d['regions'].major_region == dv_).sum())) for dv_ in md.DIVISIONS])
    audit.to_csv(CH / 'tables/fc_oh_coverage.csv', index=False)
    (CH / 'cache/manifest_fc.json').write_text(json.dumps(dict(
        date=str(date.today()), script='scripts/prep_fc.py', source='hansen_synaptome v1.0 (Gozzi awake)',
        n_mice=n_mice, n_rois=n_roi, n_tr=n_t, tr_s=tr, n_shared_oh=len(oi), bin_mm=BIN_MM), indent=1))
    print(audit.to_string(index=False))
    print(comp.to_string(index=False))
    print(fits.to_string(index=False))
    print(assoc.round(2).to_string())


if __name__ == '__main__':
    main()
