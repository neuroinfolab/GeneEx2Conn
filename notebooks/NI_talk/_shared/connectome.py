"""Connectome matrix panels in one style for every NI talk chapter. No repo or model imports.

Conventions follow GeneEx2Conn `data/data_viz.py:plot_connectome` (the NeurIPS Fig 11 view):
  FC  -> RdBu_r, fixed [-0.8, 0.8];  SC -> viridis (Conn2Conn SC cmap), [0, 1] (log1p(count)/max from load_connectome);
  diagonal shown as 0; nearest interpolation; hemisphere labels LH | RH (| SCTX) on the left axis;
  optional black boxes around network blocks.
plus the Conn2Conn small inset colorbar (`data/data_viz.py:_add_small_colorbar`) and its
distance colormap (viridis_r, [0, q99]).

Other similarity-valued matrices (CGE, receptor, laminar, metabolic, MEG, ...) use kind='sim':
RdBu_r, symmetric about 0, vmax = 99th percentile of |off-diagonal| (robust to skewed matrices such as
our all-positive AHBA CGE, and never wider than the data).
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

KINDS = {
    'FC': dict(cmap='RdBu_r', vmin=-0.8, vmax=0.8),
    'SC': dict(cmap='viridis', vmin=0.0, vmax=1.0),
    'sim': dict(cmap='RdBu_r', vmin=None, vmax=None),
    'dist': dict(cmap='viridis_r', vmin=0.0, vmax=None),
}

# S456 family: LH 0-199, RH 200-399, then subcortex + cerebellum 400-455 (as in plot_connectome).
HEMI_SPANS = {
    400: ([0, 200, 400], ['LH', 'RH']),
    456: ([0, 200, 400, 456], ['LH', 'RH', 'SCTX']),
}


def color_range(M, kind):
    """(cmap, vmin, vmax) for matrix M under the kind's convention."""
    spec = KINDS[kind]
    off = M[~np.eye(len(M), dtype=bool)]
    off = off[np.isfinite(off)]
    vmin, vmax = spec['vmin'], spec['vmax']
    if kind == 'sim':
        vmax = float(np.quantile(np.abs(off), 0.99))
        vmin = -vmax
    elif kind == 'dist':
        vmax = float(np.quantile(off, 0.99))
    return spec['cmap'], vmin, vmax


def add_small_colorbar(fig, ax, im, ticks=None, fmt='{:.2g}'):
    """Small colorbar inset at the lower right of ax (port of Conn2Conn _add_small_colorbar)."""
    # Axes.inset_axes (axes coords) instead of mpl_toolkits inset_axes: same placement, but it survives
    # savefig(bbox_inches='tight') in mpl 3.7.
    cax = ax.inset_axes([1.02, 0.06, 0.035, 0.34])
    cb = fig.colorbar(im, cax=cax)
    if ticks is not None:
        cb.set_ticks(ticks)
        cb.set_ticklabels([fmt.format(t) for t in ticks])
    cb.ax.tick_params(labelsize='small', length=2, width=mpl.rcParams['axes.linewidth'])
    cb.outline.set_linewidth(mpl.rcParams['axes.linewidth'])
    return cb


def add_hemisphere_labels(ax, n):
    """LH | RH (| SCTX) labels and boundary ticks on the left axis, as in plot_connectome."""
    if n not in HEMI_SPANS:
        raise ValueError(f'no hemisphere layout for n={n}; expected one of {list(HEMI_SPANS)}')
    bounds, labels = HEMI_SPANS[n]
    centers = [(a + b) / 2 for a, b in zip(bounds[:-1], bounds[1:])]
    lw = mpl.rcParams['axes.linewidth']
    lab = ax.secondary_yaxis('left')
    lab.set_yticks(centers, labels)
    lab.tick_params('y', length=0, labelsize='small')
    lines = ax.secondary_yaxis('left')
    lines.set_yticks([b - 0.5 for b in bounds], labels=[])
    lines.tick_params('y', length=8, width=lw)
    for s in (lab, lines):
        s.spines['left'].set_visible(False)


def add_network_boxes(ax, networks, lw=None, color='black'):
    """Boxes around contiguous diagonal blocks of the same network label (as in plot_connectome)."""
    networks = np.asarray(networks)
    lw = mpl.rcParams['axes.linewidth'] if lw is None else lw
    edges = np.flatnonzero(networks[1:] != networks[:-1]) + 1
    starts, stops = np.r_[0, edges], np.r_[edges, len(networks)]
    for a, b in zip(starts, stops):
        ax.add_patch(plt.Rectangle((a - 0.5, a - 0.5), b - a, b - a, fill=False, color=color, linewidth=lw))


def add_group_bars(ax, groups, colors, labels=None, sides=('left', 'top'), width=0.035, min_label=8,
                   label_size='small'):
    """Colour strips along the matrix edges, one colour per contiguous group (e.g. mouse major divisions, as in
    Fulcher & Fornito 2016 Fig 1). labels: {group: short label}; drawn beside the left strip for blocks with at
    least `min_label` rows (small blocks rely on the figure legend). Assumes a square, aspect-equal matrix."""
    from matplotlib.colors import ListedColormap
    groups = np.asarray(groups)
    uniq = list(dict.fromkeys(groups))
    idx = np.array([uniq.index(g) for g in groups])
    cmap = ListedColormap([colors[g] for g in uniq])
    n = len(groups)
    edges = np.flatnonzero(groups[1:] != groups[:-1]) + 1
    starts, stops = np.r_[0, edges], np.r_[edges, n]
    bars = []
    for side in sides:
        if side == 'left':
            bax = ax.inset_axes([-width - 0.01, 0, width, 1])
            bax.imshow(idx[:, None], cmap=cmap, vmin=-0.5, vmax=len(uniq) - 0.5, aspect='auto', interpolation='nearest')
            if labels:
                for a, b in zip(starts, stops):
                    if b - a >= min_label:
                        bax.text(-0.25, (a + b - 1) / 2, labels.get(groups[a], groups[a]), ha='right', va='center',
                                 fontsize=label_size, transform=bax.get_yaxis_transform())
        else:
            bax = ax.inset_axes([0, 1.01, 1, width])
            bax.imshow(idx[None, :], cmap=cmap, vmin=-0.5, vmax=len(uniq) - 0.5, aspect='auto', interpolation='nearest')
        bax.set_xticks([])
        bax.set_yticks([])
        for s in bax.spines.values():
            s.set_linewidth(0.5 * mpl.rcParams['axes.linewidth'])
        bars.append(bax)
    return bars


def group_legend(fig, groups, colors, labels=None, ncol=7, y=0.0):
    """Legend of group colour patches under the panels (pairs with add_group_bars)."""
    from matplotlib.patches import Patch
    uniq = list(dict.fromkeys(groups))
    handles = [Patch(facecolor=colors[g], edgecolor='0.3', label=(labels or {}).get(g, g)) for g in uniq]
    return fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, y), ncol=ncol, fontsize='small',
                      handlelength=1.0, columnspacing=1.0)


def plot_matrix(M, kind='FC', ax=None, title=None, vmin=None, vmax=None, cmap=None,
                hemi_labels=False, networks=None, colorbar=True, cbar_fmt='{:.2g}'):
    """Draw one region x region matrix. Returns the AxesImage.

    kind: 'FC' | 'SC' | 'sim' | 'dist' (sets cmap and range; vmin/vmax/cmap override).
    hemi_labels: LH/RH(/SCTX) on the left axis (n must be 400 or 456).
    networks: per-region network labels -> boxes around network blocks.
    """
    ax = plt.gca() if ax is None else ax
    M = np.array(M, dtype=float)
    np.fill_diagonal(M, 0)
    c, lo, hi = color_range(M, kind)
    cmap, vmin, vmax = cmap or c, lo if vmin is None else vmin, hi if vmax is None else vmax
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect='equal', interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(mpl.rcParams['axes.linewidth'])
    if networks is not None:
        add_network_boxes(ax, networks)
    if hemi_labels:
        add_hemisphere_labels(ax, len(M))
    if title:
        ax.set_title(title)
    if colorbar:
        ticks = [vmin, 0.0, vmax] if vmin < 0 < vmax else [vmin, vmax]
        add_small_colorbar(ax.figure, ax, im, ticks=ticks, fmt=cbar_fmt)
    return im


def max_scale(M):
    """Linear [0, 1] view: M / max(off-diagonal). Diagonal 0."""
    M = np.array(M, dtype=float)
    np.fill_diagonal(M, 0)
    return M / M.max()


def log_hist(ax, v, color, bins=60, lo_q=0.001, **kw):
    """Histogram of the positive values of v on a log10 x axis (log-spaced bins). Returns the fraction of v that is 0
    (those values cannot sit on a log axis; report it in the panel text). The axis starts at the lo_q quantile of the
    positive values, so a thin tail of near-zero long-walk values (mouse: down to 1e-17) does not squash the bulk."""
    v = np.asarray(v, dtype=float)
    pos = v[v > 0]
    lo = np.quantile(pos, lo_q)
    edges = np.logspace(np.log10(lo), np.log10(pos.max()), bins + 1)
    ax.hist(pos[pos >= lo], bins=edges, color=color, alpha=0.85, **kw)
    ax.set_xscale('log')
    return 1 - len(pos) / len(v)
