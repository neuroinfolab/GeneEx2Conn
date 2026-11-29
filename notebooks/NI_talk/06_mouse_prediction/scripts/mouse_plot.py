"""Mouse plotting helpers shared by Ch6 (plot_ch6.py) and Ch7: division colours, matrix panels, distance-decay panels.

Matrices use the _shared/connectome.py conventions of the human figures; regions in Allen major-division order
(Fulcher & Fornito 2016 Fig 1) with Allen colour strips. Decay panels use _shared/decay_plot.py.
"""
import numpy as np

from _shared.connectome import add_group_bars, max_scale, plot_matrix
from _shared.decay_plot import draw_decay_panel
from mouse_data import DIV_ACRONYM, division_colors


def div_colors():
    c = division_colors()
    c['Cerebellar Nuclei'] = '#B8B84A'  # Allen gives CBX and CBN the same yellow; darken CBN to tell them apart
    return c


def matrix_panel(ax, M, kind, div, colors, title, src_tgt=False, labels=True, **kw):
    """One region x region matrix with division strips. kind: FC | SC | sim | dist | comm (communicability / max,
    colour clipped at the 99th percentile, as the Ch5 SC figures)."""
    if kind == 'comm':
        Ms = max_scale(M)
        off = Ms[~np.eye(len(Ms), dtype=bool)]
        im = plot_matrix(Ms, kind='SC', ax=ax, networks=div, vmax=float(np.quantile(off, 0.99)), **kw)
    else:
        im = plot_matrix(M, kind=kind, ax=ax, networks=div, **kw)
    add_group_bars(ax, div, colors, labels=DIV_ACRONYM if labels else None)
    ax.set_title(title, pad=24)
    if src_tgt:
        ax.set_xlabel('target')
        ax.text(-0.33, 0.5, 'source', rotation=90, ha='center', va='center', transform=ax.transAxes)
    return im


def heatmap_panel(fig, ax, X, div, colors, title, cmap='viridis', vmin=0, vmax=1, xlabel=None):
    """Region x gene matrix with division strips on the left."""
    from _shared.connectome import add_small_colorbar
    im = ax.imshow(X, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    if div is not None:
        add_group_bars(ax, div, colors, labels=DIV_ACRONYM, sides=('left',), width=0.02, min_label=6)
    add_small_colorbar(fig, ax, im, ticks=[vmin, (vmin + vmax) / 2, vmax], fmt='{:.1f}')
    ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    return im


def param_text(tab, view, form, xmax):
    r = tab.query('view == @view and fit == @form').iloc[0]
    if form == 'poly3':
        return f'cubic R² = {r.r2_bins:.2f}'
    if form.endswith('@edges'):
        return f'all pairs: λ = {r.SA_lambda:.2f} mm\nA = {r.SA_amp:.2f}, B = {r.SA_inf:.2f}'
    lam = f'λ = {r.SA_lambda:.2f} mm' if r.SA_lambda < xmax else f'λ = {r.SA_lambda:.0f} mm (> range)'
    return f'{lam}\nSA∞ = {r.SA_inf:.2f}\nR² = {r.r2_bins:.2f}'


def fit_panel(ax, F, tab, view, d, y, color, ylabel, title, ylim, points='scatter', forms=None, show_sd=True):
    """Distance-decay panel from a cached fits_<view>.npz (F) and the params table rows of `view`.
    show_sd=False hides the bin SD (e.g. for a 0/1 variable, where the bin mean is a proportion)."""
    xmax = F['bin_edges'][-1]
    forms = forms or [k[len('curve_'):] for k in F if k.startswith('curve_')]
    draw_decay_panel(ax, d, y, dict(centers=F['bin_centers'], mean=F['bin_mean'], sd=F['bin_sd'] if show_sd else np.zeros_like(F['bin_sd']), n=F['bin_n']),
                     [(f, F['x_grid'], F[f'curve_{f}']) for f in forms], color, xmax, ylim=ylim, ylabel=ylabel,
                     title=title, text='\n'.join(param_text(tab, view, f, xmax) for f in forms if '@' not in f),
                     text2='\n'.join(param_text(tab, view, f, xmax) for f in forms if '@' in f) or None,
                     points=points, point_size=8, point_alpha=0.12)
