"""Distance-decay panels in one style for every NI talk chapter (Ch1 human, Ch6 mouse). No repo or model imports.

draw_decay_panel: faint edge scatter (or hexbin), bin mean +- SD in the modality colour, fitted curves, parameter text.
fig_legend: one legend under the panels.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

FORM_LABEL = {'exp': 'exponential', 'exp_amp': 'exponential', 'poly3': 'cubic'}


def fig_legend(fig, entries):
    """One legend under the panels; entries: list of (label, Line2D kwargs)."""
    handles = [Line2D([], [], label=lab, **kw) for lab, kw in entries]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=len(handles))


def curve_style(form, color):
    """Exponential fits: solid, modality colour. Cubic: dashed black. Pair-level fits ('<form>@edges'): dotted black."""
    if form.endswith('@edges'):
        return dict(ls=':', color='black', lw=2.4)
    if form == 'poly3':
        return dict(ls='--', color='black', lw=1.8)
    return dict(ls='-', color=color, lw=2.5)


def draw_decay_panel(ax, d, y, bins, curves, color, xmax, ylim=None, ylabel=None, title=None, text=None,
                     points='scatter', point_size=4, point_alpha=0.08, unit='mm', text2=None, xlabel=None):
    """One distance-trend panel.

    d, y: edge distances and values (drawn up to xmax).
    bins: dict(centers, mean, sd, n) (as decay.binned_stats or a cached fit file).
    curves: list of (form, x_grid, y_grid); styled by curve_style.
    text: parameter text in the upper right; text2: extra text in the lower left (e.g. a second fit).
    """
    keep = d <= xmax
    if points == 'hexbin':
        ax.hexbin(d[keep], y[keep], gridsize=60, bins='log', cmap='Greys', mincnt=1, linewidths=0,
                  rasterized=True, alpha=0.8)
    elif points == 'scatter':
        ax.scatter(d[keep], y[keep], s=point_size, color='0.55', alpha=point_alpha, linewidths=0, rasterized=True)
    ok = np.asarray(bins['n']) > 0
    ax.errorbar(np.asarray(bins['centers'])[ok], np.asarray(bins['mean'])[ok], yerr=np.asarray(bins['sd'])[ok],
                fmt='o', ms=6, color=color, mec='white', mew=0.4, elinewidth=0.8, capsize=0, zorder=3)
    for form, xg, yg in curves:
        ax.plot(xg, yg, zorder=5, **curve_style(form, color))
    if text:
        ax.text(0.97, 0.97, text, transform=ax.transAxes, ha='right', va='top', fontsize='small')
    if text2:
        ax.text(0.03, 0.03, text2, transform=ax.transAxes, ha='left', va='bottom', fontsize='small')
    ax.set_xlim(0, xmax)
    ax.set_xlabel(xlabel or f'Euclidean distance ({unit})')
    if ylabel:
        ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)
    if title:
        ax.set_title(title, color=color, fontweight='bold')
    return ax


def default_legend_entries(cubic=True, pairs=False):
    entries = [('bin mean ± SD', dict(marker='o', color='0.3', ls='-', lw=1.2, ms=7)),
               ('exponential fit (modality colour)', dict(color='0.3', lw=2.5))]
    if cubic:
        entries.append(('cubic fit (CGE)', dict(color='black', lw=1.8, ls='--')))
    if pairs:
        entries.append(('A·exp(−d/λ)+B, all pairs (Fulcher)', dict(color='black', lw=2.4, ls=':')))
    return entries
