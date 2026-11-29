"""Ch7 checkpoint 2d (cache-only): does transcriptomic homology predict where SC transfers? -> ch7_11_transfer_brains

For each target region: edge-existence AUROC of the zero-shot transfer prediction over that region's row (its pairs with
every other target region with a target), seed-averaged predictions; existence = mouse Y > 0, human E_dm (the
density-matched label, D7.12). Existence scores = P_exist when the run has an existence head, else P.
  human regions <- mouse -> human (MODEL, trained on the matched mouse regions when available: src133)
  mouse regions <- human -> mouse (MODEL)
Homology = checkpoint 1 recovery rank of the region's own group (Beauchamp matched, ch7_homology_scores.csv; 1 = own
group most similar in the other species).

  A  per-region transfer AUROC on the brain (brain_maps panel; grey = no homolog / too few edges)
  B  recovery rank vs transfer AUROC per region, both species (Spearman rho)
  C  per homolog group: mean transfer AUROC vs mean recovery rank

  python notebooks/NI_talk/07_cross_species/homology/scripts/plot_transfer_brains.py [--model twohead_l0.1_pw1]
"""
import argparse
import sys
from pathlib import Path

HOM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOM.parents[1]))
sys.path.insert(0, str(HOM.parents[1] / '06_mouse_prediction/scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from plot_homology import BIG_TEXT, SPECIES, brain_panel, group_colors, save, short  # noqa: E402
from _shared.sc_metrics import auroc  # noqa: E402
from _shared.style import use_style  # noqa: E402

PREDS = HOM.parent / 'cache/transfer_preds'
MIN_EDGES = 3  # a region needs >= 3 edges and >= 3 non-edges in its row


def load_pred(src, tgt, model):
    """Seed-mean existence scores (n x n) of a transfer run; mouse source prefers the matched-trained run."""
    stems = [f'{src}2{tgt}_{model}_src133', f'{src}2{tgt}_{model}'] if src == 'mouse' else [f'{src}2{tgt}_{model}']
    for stem in stems:
        fs = sorted(PREDS.glob(f'{stem}.npz')) + sorted(PREDS.glob(f'{stem}_s[0-9]*.npz'))
        if fs:
            S = []
            for f in fs:
                z = np.load(f)
                S.append(z['P_exist'] if 'P_exist' in z.files else z['P'])
            return np.nanmean(S, 0), stem, len(fs)
    return None, None, 0


def region_auroc(P, Y, E):
    out = np.full(len(Y), np.nan)
    for i in range(len(Y)):
        m = np.isfinite(Y[i]) & np.isfinite(P[i]) & (np.arange(len(Y)) != i)
        e = E[i][m].astype(bool)
        if e.sum() >= MIN_EDGES and (~e).sum() >= MIN_EDGES:
            out[i] = auroc(e, (P[i][m] + P[:, i][m]) / 2)  # symmetrised prediction
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=None, help='run tag; default twohead_l0.1_pw1 if present, else mse')
    a = ap.parse_args()
    use_style('slides')
    T = dict(np.load(HOM / 'cache/transfer_inputs.npz'))
    model = a.model or ('twohead_l0.1_pw1' if any(PREDS.glob('*_twohead_l0.1_pw1*.npz')) else 'mse')
    sc = pd.read_csv(HOM / 'tables/ch7_homology_scores.csv')
    sc = sc[sc.norm == 'beau_matched']
    res = {}
    for src, tgt, E in (('mouse', 'human', T['E_dm_human']), ('human', 'mouse', T['E_mouse'])):
        P, stem, n = load_pred(src, tgt, model)
        assert P is not None, f'no {src}2{tgt}_{model} predictions'
        a_r = region_auroc(P, T[f'Y_{tgt}'].astype(float), E)
        names = T[f'names_{tgt}']
        rk = sc[sc.species == tgt].drop_duplicates('region').set_index('region')['rank']
        df = pd.DataFrame(dict(region=names, group=T[f'group_{tgt}'], auroc=a_r,
                               rank=[rk.get(nm, np.nan) for nm in names]))
        res[tgt] = (df, stem, n)
        ok = df.auroc.notna() & df['rank'].notna()
        rho, p = stats.spearmanr(df['rank'][ok], df.auroc[ok])
        print(f'{stem} ({n} seeds): {ok.sum()} regions, median AUROC {df.auroc[ok].median():.3f}; '
              f'rank vs AUROC rho {rho:.2f} (p {p:.2g})')
    order = list(dict.fromkeys(T['group_human']))
    gc = group_colors(order)
    cmap = plt.get_cmap('viridis')
    lo, hi = 0.4, 0.9
    col = lambda v: cmap((min(max(v, lo), hi) - lo) / (hi - lo))  # noqa: E731
    h_col = {int(T['s456_index_human'][i]): col(v) for i, v in enumerate(res['human'][0].auroc) if np.isfinite(v)}
    m_col = {int(i): col(v) for i, v in enumerate(res['mouse'][0].auroc) if np.isfinite(v)}

    with plt.rc_context(BIG_TEXT):
        fig = plt.figure(figsize=(34, 22))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.75, 1], hspace=0.3, wspace=0.18, left=0.07, right=0.97,
                              top=0.9, bottom=0.07)
        brain_panel(fig, gs[:, 0], h_col, m_col)
        bb = gs[:, 0].get_position(fig)
        fig.text(bb.x0, bb.y1 + 0.03, f'Zero-shot transfer AUROC per region (human ← mouse: {res["human"][1]}; '
                 f'mouse ← human: {res["mouse"][1]})', fontsize=30, ha='left')
        cax = fig.add_axes([bb.x0 + 0.1, 0.035, 0.3, 0.012])
        cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(lo, hi), cmap), cax=cax, orientation='horizontal')
        cb.set_label('region-wise edge AUROC (grey: outside the target set or < 3 edges)')
        # B: per region
        ax = fig.add_subplot(gs[0, 1])
        for tgt in ('human', 'mouse'):
            df = res[tgt][0]
            ok = df.auroc.notna() & df['rank'].notna()
            rho = stats.spearmanr(df['rank'][ok], df.auroc[ok])[0]
            jit = np.random.default_rng(0).uniform(-0.25, 0.25, ok.sum())
            ax.scatter(df['rank'][ok] + jit, df.auroc[ok], s=60, alpha=0.6, color=SPECIES[tgt[0]][1],
                       label=f'{tgt} regions (ρ = {rho:.2f})', edgecolor='none')
        ax.axhline(0.5, color='0.5', lw=1.5, ls='--')
        ax.set_xlabel('homolog recovery rank (1 = own group best)')
        ax.set_ylabel('transfer AUROC')
        lg = ax.legend(frameon=False, fontsize='small', loc='lower right', markerscale=2)
        for h in lg.legend_handles:
            h.set_alpha(1)
        ax.set_title('Per region', loc='left')
        # C: per group
        ax = fig.add_subplot(gs[1, 1])
        for tgt, mk in (('human', 'o'), ('mouse', 's')):
            g = res[tgt][0].dropna().groupby('group')[['auroc', 'rank']].mean()
            g = g[g.index.isin(order)]
            ax.scatter(g['rank'], g.auroc, s=260, marker=mk, c=[gc[k] for k in g.index], edgecolor='black', lw=1.2,
                       label=f'{tgt} (ρ = {stats.spearmanr(g["rank"], g.auroc)[0]:.2f})')
            for k, r in g.iterrows():
                if r.auroc > 0.78 or r.auroc < 0.42:
                    ax.annotate(short(k), (r['rank'], r.auroc), fontsize=18, xytext=(6, 4), textcoords='offset points')
        ax.axhline(0.5, color='0.5', lw=1.5, ls='--')
        ax.set_xlabel('mean recovery rank')
        ax.set_ylabel('mean transfer AUROC')
        ax.legend(frameon=False, fontsize='small', loc='upper right', markerscale=0.6)
        ax.set_title('Per homolog group', loc='left')
        save(fig, 'ch7_11_transfer_brains')
    pd.concat([d.assign(target=t, run=s) for t, (d, s, _) in res.items()]).to_csv(
        HOM / 'tables/ch7_transfer_regions.csv', index=False, float_format='%.4f')


if __name__ == '__main__':
    main()
