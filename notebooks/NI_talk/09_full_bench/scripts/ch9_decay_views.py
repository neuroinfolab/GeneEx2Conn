"""Ch9 closing slide: back to the distance rule. Which held-out edges does the SMT get right that distance cannot?

The intro showed connectivity falling with distance (Ch1 fc_view: cortex-wide exponential, lambda 13 mm). Here the same
curve (Ch1 settings: exp_decay, value 1 at d = 0, least squares on 2.5 mm bin means up to the 99th-percentile distance,
cortex-cortex edges only) is fitted on a split's training edges (HCP FC, the same group FC as Ch1), and the held-out
cortex-cortex edges are compared with it:
  1. close but weak: edges within CLOSE_MM that sit well below the curve (residual < -RES_SD x SD of the training
     residuals). Does the SMT predict them below the curve too, and by how much?
  2. strongly anticorrelated: held-out edges below the 5th percentile of training FC (group FC is centred near 0, about
     half of all edges are below 0 in Ch1 too, so 'negative' alone is not a distinct set). Can the SMT pick them out (AUROC),
     and order the negative edges (r within FC < 0)? Distance alone (the curve) and gene co-expression (CGE) are the
     baselines; the spin-null SMT (same regions, rotated expression) is the control.
Residual r = correlation of (true - curve) with (prediction - curve): what the model predicts beyond distance.

Figures (style of Ch1 figures/slide/true/fc_view.png curve; representative splits r42f0 / s42f3, SMT true model):
  (<R> = cortex | all: --regions; cortex-cortex edges as the intro curve, or all S456 edges incl. subcortex / cerebellum)
  figures/qual/decay_views/ch9_decay_<kind>_<R>_curve.png       held-out edges (grey) and the training-edge fit (black)
  figures/qual/decay_views/ch9_decay_<kind>_<R>_close.png       close-but-weak edges: true (black) -> SMT (red)
  figures/qual/decay_views/ch9_decay_<kind>_<R>_anticorr.png    strongly anticorrelated edges: true -> SMT
  figures/qual/decay_views/ch9_decay_<kind>_<R>_row.png         the three side by side
Tables (suffix _<R>): tables/ch9_decay_views_models.csv (every cached SMT true / null model: 10 seeds x 4 folds x 2 splits),
        tables/ch9_decay_views_summary.csv (mean, SD, models with true > null), tables/ch9_decay_views_rep.csv
        (representative splits: SMT, CM-LR, CM, CGE, distance decay model, the curve itself, spin-null SMT).

Run (main_env, repo root): python notebooks/NI_talk/09_full_bench/scripts/ch9_decay_views.py [--figs-only]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _shared import decay  # noqa: E402
from _shared.style import MODALITY_COLORS, use_style  # noqa: E402

CH = Path(__file__).resolve().parents[1]
NI = CH.parent
MODELS = NI / '04_connection_embeddings' / 'cache' / 'models' / 'FC'
CH9 = CH / 'cache' / 'FC' / 'none'
OUT = CH / 'figures' / 'qual' / 'decay_views'
TAB = CH / 'tables'
SEEDS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 42)
REP = {'random': ('r42f0', 'random_s42_f0'), 'spatial': ('s42f3', 'spatial_s42_f3')}
BASELINES = {'CM': 'cm', 'CGE': 'cge', 'Distance decay model': 'decay', 'MLP': 'mlp'}

BIN_MM = 2.5        # Ch1 bins
FORM = 'exp'        # Ch1 form (value 1 at d = 0)
CLOSE_MM = 40       # 'close by': at most this far apart (~ one decay length)
RES_SD = 1.0        # 'weaker than distance predicts': residual below -RES_SD x SD of the training residuals
ANTI_Q = 0.05       # 'strongly anticorrelated': below this quantile of training FC
NSHOW = 50          # edges drawn per highlight panel (the most extreme), for legibility
N_CORTEX = 400      # Schaefer-400 cortical parcels come first in S456
REGIONS = 'cortex'  # cortex (cortex-cortex edges, as the intro curve) | all (+ subcortex, cerebellum); --regions
# style of Ch1 fc_view (true_views.fc_curve / spin_reel): black fit, grey dots, zero line, these text sizes
FC_C, TRUE_C, DOT_C = MODALITY_COLORS['FC'], '#111111', '0.55'
FS = dict(axis=29, tick=26, legend=24, text=22)
PANEL = (7.2, 6.0)
YLAB, XMAX, YLIM = 'FC (r)', 175, (-0.5, 1.32)


def tab(name):
    return TAB / f'ch9_decay_views_{name}_{REGIONS}.csv'


def edges(f):
    """Held-out pairs (upper triangle) with distance; training pairs for the curve. Pairs by atlas region."""
    z = np.load(f)
    X = z['coords']
    v = z['valid_indices']
    def side(pairs, true, pred):
        up = pairs[:, 0] < pairs[:, 1]
        if REGIONS == 'cortex':
            up &= (v[pairs[:, 0]] < N_CORTEX) & (v[pairs[:, 1]] < N_CORTEX)
        P = pairs[up]
        return dict(d=np.linalg.norm(X[P[:, 0]] - X[P[:, 1]], axis=1), t=true[up].astype(float), p=pred[up].astype(float),
                    reg=v[P])
    return side(z['test_pairs'], z['test_true'], z['test_pred']), side(z['train_pairs'], z['train_true'], z['train_pred'])


def curve(tr):
    e = decay.shared_bins(tr['d'], BIN_MM)
    fit = decay.fit_global(tr['d'], tr['t'], e, FORM)
    res_sd = np.std(tr['t'] - decay.predict(FORM, fit['params'], tr['d']))
    return dict(fit=fit, f=lambda d: decay.predict(FORM, fit['params'], d), res_sd=res_sd,
                thr=float(np.quantile(tr['t'], ANTI_Q)))


def selections(te, C):
    rt = te['t'] - C['f'](te['d'])
    close = (te['d'] <= CLOSE_MM) & (rt < -RES_SD * C['res_sd'])
    return close, te['t'] < C['thr'], rt


def metrics(te, pred, C):
    close, anti, rt = selections(te, C)
    rp = pred - C['f'](te['d'])
    neg = te['t'] < 0
    return dict(r=np.corrcoef(te['t'], pred)[0, 1], r_beyond_distance=np.corrcoef(rt, rp)[0, 1],
                n_close_weak=int(close.sum()), close_weak_pred_below=float((rp[close] < 0).mean()),
                close_weak_drop_true=float(rt[close].mean()), close_weak_drop_pred=float(rp[close].mean()),
                close_weak_drop_recovered=float(rp[close].mean() / rt[close].mean()),
                n_anticorr=int(anti.sum()), anticorr_thr=C['thr'], anticorr_auroc=roc_auc_score(anti, -pred),
                anticorr_pred_negative=float((pred[anti] < 0).mean()), anticorr_median_mm=float(np.median(te['d'][anti])),
                r_within_negative=np.corrcoef(te['t'][neg], pred[neg])[0, 1],
                lam_mm=C['fit']['params'][1], curve_r2=C['fit']['r2_edges'], n_test=len(pred))


def stats():
    rows = []
    for kind in ('random', 'spatial'):
        for sd in SEEDS:
            for k in range(4):
                for null in ('true', 'null'):
                    f = MODELS / f'smt_{null}_{kind[0]}{sd}f{k}_preds.npz'
                    if f.exists():
                        te, tr = edges(f)
                        rows.append(dict(kind=kind, seed=sd, fold=k, model=f'SMT {null}', **metrics(te, te['p'], curve(tr))))
    D = pd.DataFrame(rows)
    D.to_csv(tab('models'), index=False)
    cols = [c for c in D.columns if c not in ('kind', 'seed', 'fold', 'model')]
    S = D.groupby(['kind', 'model'])[cols].agg(['mean', 'std']).round(3)
    S.columns = [f'{a}_{b}' for a, b in S.columns]
    S['n_models'] = D.groupby(['kind', 'model']).size()
    for c in ('r_beyond_distance', 'close_weak_drop_recovered', 'anticorr_auroc', 'r_within_negative'):
        W = D.pivot_table(index=['kind', 'seed', 'fold'], columns='model', values=c)
        win = (W['SMT true'] > W['SMT null']).groupby(level='kind').agg(lambda x: f'{int(x.sum())}/{len(x)}')
        S[f'{c}_true_gt_null'] = [win[k] if m == 'SMT true' else '' for k, m in S.index]
    S.to_csv(tab('summary'))
    rep = []
    for kind, (key, c9) in REP.items():
        te, tr = edges(MODELS / f'smt_true_{key}_preds.npz')
        C = curve(tr)
        rep.append(dict(kind=kind, model='Distance curve (training fit)', **metrics(te, C['f'](te['d']), C)))
        for name, f in [('SMT', MODELS / f'smt_true_{key}_preds.npz'), ('SMT spin null', MODELS / f'smt_null_{key}_preds.npz')] + \
                       [(n, CH9 / f'{m}_{c9}.npz') for n, m in BASELINES.items()] + [('CM-LR', MODELS / f'blr_true_{key}_preds.npz')]:
            if not f.exists():
                continue
            te_m, tr_m = edges(f)
            same = len(te_m['t']) == len(te['t']) and np.array_equal(te_m['reg'], te['reg'])
            Cm = C if same else curve(tr_m)  # other held-out regions (spin moves one region): own curve
            rep.append(dict(kind=kind, model=name, **metrics(te_m, te_m['p'], Cm)))
    R = pd.DataFrame(rep)
    R.to_csv(tab('rep'), index=False)
    return D, S, R


# ============================================================================================= figures
def axes_style(ax, ylabel=True):
    ax.axhline(0, color='0.75', lw=1.2, zorder=0)
    ax.set_xlim(0, XMAX); ax.set_ylim(*YLIM)
    ax.set_xticks([0, 50, 100, 150]); ax.set_yticks([-0.5, 0, 0.5, 1])
    ax.set_xlabel('Distance (mm)', fontsize=FS['axis'])
    if ylabel:
        ax.set_ylabel(YLAB, fontsize=FS['axis'])
    ax.tick_params(labelsize=FS['tick'])


def fit_line(ax, C):
    xg = np.linspace(0, XMAX, 300)
    ax.plot(xg, C['f'](xg), color=TRUE_C, lw=4.6, zorder=5)
    return Line2D([], [], color=TRUE_C, lw=4.6, label=f'{"Cortex-wide" if REGIONS == "cortex" else "Whole-brain"} fit, λ = {C["fit"]["params"][1]:.0f} mm')


def legend(ax, h):
    ax.legend(handles=h, loc='upper right', fontsize=FS['legend'], handlelength=1.0, handletextpad=0.5,
              labelspacing=0.35, borderaxespad=0.2)


def panel_curve(ax, te, C, ylabel=True):
    """The intro curve on this split: held-out cortex edges (grey) and the exponential fitted on its training edges."""
    ax.scatter(te['d'], te['t'], s=10, color=DOT_C, alpha=0.25, lw=0, zorder=3, rasterized=True)
    legend(ax, [fit_line(ax, C), Line2D([], [], color=DOT_C, marker='o', ls='', ms=10, label='Held-out edges')])
    axes_style(ax, ylabel)


def panel_matched(ax, te, sel, order, C, text, ylabel=True, text_pos=(0.97, 0.76, 'top')):
    """Matched held-out edges: true FC (open black) and the SMT prediction (red), joined at the edge's distance."""
    idx = np.where(sel)[0]
    idx = idx[np.argsort(order[idx])][:NSHOW]
    d, t, p = te['d'][idx], te['t'][idx], te['p'][idx]
    ax.scatter(te['d'], te['t'], s=10, color=DOT_C, alpha=0.12, lw=0, zorder=2, rasterized=True)
    fit_line(ax, C)  # introduced on the first panel; not repeated in the legend
    ax.vlines(d, t, p, color='0.5', lw=1.3, zorder=3)
    ax.scatter(d, t, s=60, facecolor='white', edgecolor=TRUE_C, lw=1.6, zorder=6)
    ax.scatter(d, p, s=60, color=FC_C, lw=0, zorder=7)
    legend(ax, [Line2D([], [], color=TRUE_C, marker='o', mfc='white', mew=1.6, ls='', ms=10, label='True FC'),
                Line2D([], [], color=FC_C, marker='o', ls='', ms=10, label='SMT prediction')])
    x, y, va = text_pos
    ax.text(x, y, text, transform=ax.transAxes, ha='right', va=va, fontsize=FS['text'], linespacing=1.3)
    axes_style(ax, ylabel)


def figures(D, R):
    use_style('slides')
    OUT.mkdir(parents=True, exist_ok=True)
    for kind, (key, _) in REP.items():
        te, tr = edges(MODELS / f'smt_true_{key}_preds.npz')
        C = curve(tr)
        close, anti, rt = selections(te, C)
        Dk = D[D.kind == kind].groupby('model')
        mt, mn = Dk.get_group('SMT true'), Dk.get_group('SMT null')
        Rk = R[R.kind == kind].set_index('model')
        texts = dict(
            close=(f'≤ {CLOSE_MM} mm, below the curve\nSMT recovers {mt.close_weak_drop_recovered.mean():.0%} of the gap\n'
                   f'spin null {mn.close_weak_drop_recovered.mean():.0%}'),
            anticorr=(f'FC < {C["thr"]:.2f} (bottom 5%)\nAUROC: SMT {mt.anticorr_auroc.mean():.2f}, '
                      f'spin null {mn.anticorr_auroc.mean():.2f}\ndistance {Rk.loc["Distance curve (training fit)", "anticorr_auroc"]:.2f}, '
                      f'CGE {Rk.loc["CGE", "anticorr_auroc"]:.2f}'))
        draw = dict(curve=lambda ax, yl=True: panel_curve(ax, te, C, yl),
                    close=lambda ax, yl=True: panel_matched(ax, te, close, rt, C, texts['close'], yl, (0.97, 0.04, 'bottom')),
                    anticorr=lambda ax, yl=True: panel_matched(ax, te, anti, te['t'], C, texts['anticorr'], yl))
        for name, f in draw.items():
            fig, ax = plt.subplots(figsize=PANEL)
            fig.subplots_adjust(left=0.18, right=0.97, bottom=0.16, top=0.96)
            f(ax)
            fig.savefig(OUT / f'ch9_decay_{kind}_{REGIONS}_{name}.png', dpi=300, facecolor='white')
            plt.close(fig)
        fig, axs = plt.subplots(1, 3, figsize=(PANEL[0] * 3, PANEL[1]), gridspec_kw=dict(wspace=0.18))
        fig.subplots_adjust(left=0.06, right=0.99, bottom=0.16, top=0.96)
        for i, (ax, f) in enumerate(zip(axs, draw.values())):
            f(ax, i == 0)
        fig.savefig(OUT / f'ch9_decay_{kind}_{REGIONS}_row.png', dpi=300, facecolor='white')
        plt.close(fig)
        print(f'wrote {OUT.relative_to(NI)}/ch9_decay_{kind}_{REGIONS}_{{curve,close,anticorr,row}}.png '
              f'(lambda {C["fit"]["params"][1]:.1f} mm; {close.sum()} close-but-weak, {anti.sum()} anticorrelated edges)', flush=True)


def main(a):
    global REGIONS
    REGIONS = a.regions
    TAB.mkdir(exist_ok=True)
    if a.figs_only:
        D = pd.read_csv(tab('models')); R = pd.read_csv(tab('rep'))
    else:
        D, S, R = stats()
        with pd.option_context('display.width', 250, 'display.max_columns', 40):
            print(S.T.to_string())
            print(R.round(3).to_string())
    figures(D, R)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--figs-only', action='store_true')
    p.add_argument('--regions', default='cortex', choices=('cortex', 'all'))
    main(p.parse_args())
