"""Ch7 homology, step 3: figures from cache/pairs.npz and tables/ (no model code) -> homology/figures/.

  ch7_5_homology_map        what is matched: mouse tiers by division; homolog groups on the brain (human RH cortex surface,
                            human subcortex + cerebellum slices, mouse CCFv3 slices as Hansen 2026 Fig 1C-D); regions per group
  ch7_6_xspecies_similarity Beauchamp 2022 Fig 1A analogue on the matched domain: human parcels x mouse regions,
                            Pearson r over ortholog genes, under beau_matched | srs_matched | srs_full; homolog blocks boxed
  ch7_6b_similarity_all     the same over every human RH (+ cerebellum) parcel x all Oh 213 regions (beau, full atlases)
  ch7_7_homolog_groups      group x group mean r; homolog recovery per normalisation; rank of each mouse region's own group
  ch7_7b_recovery_brains    the same ranks on the brain (human -> mouse groups, mouse -> human groups)
  ch7_8_matched_inputs      paired X under the default normalisation (main_norm, D7.9: beau), per-gene spread and CGE
                            vs relative distance (matched vs full); SRS shown as the alternative where it adds

  python notebooks/NI_talk/07_cross_species/homology/scripts/plot_homology.py   (after prep_pairs.py)
"""
import sys
from pathlib import Path

HOM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOM.parents[1]))  # NI_talk
sys.path.insert(0, str(HOM.parents[1] / '06_mouse_prediction/scripts'))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

from _shared import paths  # noqa: E402
from _shared.connectome import add_group_bars, add_small_colorbar, group_legend  # noqa: E402
from _shared.style import MODALITY_COLORS, use_style  # noqa: E402
from mouse_data import DIV_ACRONYM, DIVISIONS  # noqa: E402
from mouse_plot import div_colors  # noqa: E402

FIG = HOM / 'figures'
SPECIES = {'h': ('human', MODALITY_COLORS['CGE']), 'm': ('mouse', '#C9A24E')}  # as plot_xspecies_views.SET_STYLE
NORMS = [('beau_matched', 'Beauchamp centring\n(matched domain)'), ('srs_matched', 'SRS per gene\n(matched domain)'),
         ('srs_full', 'SRS per gene\n(full atlases)')]
NORM_NAMES = {'beau': 'Beauchamp centring', 'srs': 'SRS per gene'}
RECOVERY = NORMS[:1] + [('beau_full', 'Beauchamp centring\n(full atlases)')] + NORMS[1:]
TIER_COLORS = {'CHA': '#3B6FB6', 'ext': '#7FA7DC', 'division': '#C7D7EE', 'none': '#D9D9D9'}
TIER_LABELS = {'CHA': 'CHA Level-2 group', 'ext': 'subcortical extension', 'division': 'division only (cerebellum)',
               'none': 'no human homolog in S456'}


def save(fig, name):
    for fmt in ('png',):
        fig.savefig(FIG / f'{name}.{fmt}', dpi=300)
    plt.close(fig)
    print(f'-> {FIG.relative_to(paths.REPO_ROOT)}/{name}.png')


# one distinct colour per homolog group (Level-1 families share a hue where it helps: FRO reds, TEM blues, ...)
GROUP_COLORS = {
    'FRO_Prefrontal': '#B2182B', 'FRO_Premotor': '#E7298A', 'FRO_Precentral': '#FB9A99', 'PAR': '#FF7F00',
    'TEM_Superior': '#1F78B4', 'TEM_Inferior': '#A6CEE3', 'TEM_Medial': '#08306B',
    'OCC_Lateral': '#6A3D9A', 'OCC_Medial': '#CAB2D6', 'INS_Anterior': '#33A02C', 'INS_Posterior': '#B2DF8A',
    'CIN_Anterior': '#FDBF6F', 'CIN_Posterior': '#B15928', 'OLF_Anterior': '#999999', 'OLF_Piriform': '#999999',
    'TEM_Hippocampus': '#01665E', 'TEM_Amygdala': '#80CDC1', 'BG_CaudoPutamen': '#8C6D31',
    'BG_Accumbens': '#E7CB94', 'BG_Pallidum': '#843C39', 'THL_Thalamus': '#BCBD22', 'THL_Hypothalamus': '#FFD92F',
    'HY_Subthalamic': '#D6616B', 'MB_SNc_VTA': '#252525', 'MB_SNr': '#636363', 'MB_RedNucleus': '#7B4173',
    'CB_Cortex': '#17BECF'}


def group_colors(groups):
    out = {g: to_rgb(GROUP_COLORS[g]) for g in groups if g in GROUP_COLORS}
    out['none'] = (0.85, 0.85, 0.85)
    return out


def short(g):
    return g.replace('TEM_Hippocampus', 'HIP').replace('TEM_Amygdala', 'AMY').replace('THL_Hypothalamus', 'HY') \
        .replace('THL_Thalamus', 'TH').replace('BG_CaudoPutamen', 'CPu').replace('BG_Accumbens', 'ACB') \
        .replace('BG_Pallidum', 'PAL').replace('HY_Subthalamic', 'STN').replace('MB_SNc_VTA', 'SNc/VTA') \
        .replace('MB_SNr', 'SNr').replace('MB_RedNucleus', 'RN').replace('CB_Cortex', 'CBX') \
        .replace('FRO_', '').replace('Prefrontal', 'PFC').replace('Premotor', 'PMC').replace('Precentral', 'M1') \
        .replace('_', ' ').replace('Superior', 'sup').replace('Inferior', 'inf').replace('Medial', 'med') \
        .replace('Lateral', 'lat').replace('Anterior', 'ant').replace('Posterior', 'post')


def boxes(ax, rows, cols, groups, color='black'):
    """Outline each homolog block (rows of group g x columns of group g); rows/cols are group arrays in display order."""
    for g in groups:
        r, c = np.flatnonzero(rows == g), np.flatnonzero(cols == g)
        if len(r) and len(c):
            ax.add_patch(plt.Rectangle((c[0] - 0.5, r[0] - 0.5), len(c), len(r), fill=False, ec=color, lw=1.2))


def brain_panel(fig, spec, h_colors, m_colors, row_labels=True):
    """Three rows inside `spec`: human RH cortex (surface, lateral | medial), human subcortex + cerebellum (MNI
    slices), mouse Oh 213 (CCFv3 slices; right hemisphere coloured). Colours: {S456 row: rgb}, {Oh index: rgb}."""
    import brain_maps as bm
    rows = spec.subgridspec(3, 4, height_ratios=[1.6, 1, 1], hspace=0.2, wspace=0.04)
    # row 1: cortex surfaces, centred across the 4 columns
    r1 = rows[0, :].subgridspec(1, 2, wspace=0.0)
    a1, a2 = (fig.add_subplot(r1[0, k], projection='3d') for k in range(2))
    bm.human_surface(fig, a1, a2, h_colors)
    a_sub = [fig.add_subplot(rows[1, k]) for k in range(4)]
    bm.human_slices(a_sub, h_colors)
    a_m = [fig.add_subplot(rows[2, k]) for k in range(4)]
    bm.mouse_slices(a_m, m_colors)
    if row_labels:
        for ax, lab in ((a1, 'Human\ncortex'), (a_sub[0], 'Human\nslices'), (a_m[0], 'Mouse')):
            ax.text2D(-0.08, 0.5, lab, transform=ax.transAxes, ha='right', va='center', fontsize='medium',
                      fontweight='bold') if hasattr(ax, 'text2D') else \
                ax.text(-0.08, 0.5, lab, transform=ax.transAxes, ha='right', va='center', fontsize='medium',
                        fontweight='bold')
    return a1, a_sub, a_m


BIG_TEXT = {'font.size': 34, 'axes.titlesize': 36, 'axes.labelsize': 34, 'xtick.labelsize': 32, 'ytick.labelsize': 32,
            'legend.fontsize': 32, 'figure.titlesize': 40}  # ch7_5 is 34 x 24 in: the 22 pt slides base reads too small


def fig_map(P, hm, hh, hg, gc):
    with plt.rc_context(BIG_TEXT):
        _fig_map(P, hm, hh, hg, gc)


def _fig_map(P, hm, hh, hg, gc):
    from matplotlib.ticker import FixedLocator
    fig = plt.figure(figsize=(34, 24))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.62, 1.78], height_ratios=[1.6, 1], hspace=0.16, wspace=0.27,
                          left=0.06, right=0.98, top=0.93, bottom=0.08)
    # A: mouse tiers by division
    ax = fig.add_subplot(gs[:, 0])
    tiers = list(TIER_COLORS)
    cnt = hm.groupby(['major_region', 'tier']).size().unstack(fill_value=0).reindex(index=DIVISIONS, columns=tiers,
                                                                                     fill_value=0)
    left = np.zeros(len(cnt))
    for t in tiers:
        ax.barh(range(len(cnt)), cnt[t], left=left, height=0.72, color=TIER_COLORS[t], label=TIER_LABELS[t],
                edgecolor='none')
        left += cnt[t].to_numpy()
    for i, (n, m) in enumerate(zip(left, cnt[tiers[:3]].sum(1))):
        ax.text(n + 0.6, i, f'{m}/{int(n)}', va='center', fontsize='small', color='0.25')
    ax.set_yticks(range(len(cnt)), [DIV_ACRONYM[d] for d in DIVISIONS])
    ax.tick_params(axis='y', length=0)
    ax.invert_yaxis()
    ax.set_xlim(0, left.max() * 1.18)
    ax.set_xlabel('Oh regions')
    ax.set_title(f'Mouse divisions ({int(hm.matched.sum())}/213 matched)', loc='left', pad=20)
    ax.legend(loc='upper left', bbox_to_anchor=(-0.02, -0.07), ncol=1, fontsize='small', frameon=False,
              handlelength=1.2)
    # B: on-brain homolog groups, both species (top-right quadrant)
    h_col = {int(i): gc[g] for i, g in zip(hh.s456_index, hh.group) if g in gc and g != 'none' and m_ok(hg, g)}
    m_col = {int(i): gc[g] for i, g in zip(hm.oh213_index, hm.group) if g in gc and g != 'none' and m_ok(hg, g)}
    brain_panel(fig, gs[0, 1], h_col, m_col)
    bb = gs[0, 1].get_position(fig)
    fig.text(bb.x0, bb.y1 + 0.012, 'Homolog groups on the brain (right hemisphere; grey = no homolog)',
             fontsize=plt.rcParams['axes.titlesize'], ha='left', va='bottom')
    # C: regions per group (bars double as the colour legend)
    ax = fig.add_subplot(gs[1, 1])
    g = hg[hg.matched].reset_index(drop=True)
    x = np.arange(len(g))
    cols = [gc[k] for k in g.group]
    ax.bar(x, g.n_mouse, width=0.75, color=cols, edgecolor='black', lw=1)
    ax.bar(x, -g.n_human, width=0.75, color=cols, edgecolor='black', lw=1, hatch='//', alpha=0.85)
    ax.bar(x, -g.n_human_sampled, width=0.75, fill=False, edgecolor='black', lw=2.5)
    ax.axhline(0, color='black', lw=1.5)
    ax.set_xticks(x, [short(k) for k in g.group], rotation=60, ha='right', rotation_mode='anchor')
    ax.tick_params(axis='x', length=0)
    for t, k in zip(ax.get_xticklabels(), g.group):
        t.set_color(tuple(np.array(gc[k][:3]) * 0.75))
    yt = [-40, -20, 0, 20, 40]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.set_yticklabels([str(abs(v)) for v in yt])
    ax.set_ylim(-58, 40)
    ax.set_ylabel('regions')
    ax.set_xlim(-0.6, len(g) - 0.4)
    ax.text(0.01, 0.97, 'mouse ↑', transform=ax.transAxes, ha='left', va='top', fontweight='bold')
    ax.text(0.01, 0.03, 'human ↓', transform=ax.transAxes, ha='left', va='bottom', fontweight='bold')
    ax.text(0.99, 0.03, 'thick outline: human parcels with AHBA samples', transform=ax.transAxes, ha='right',
            va='bottom', fontsize='small')
    ax.set_title('Regions per homolog group (colours as on the brains)', loc='left', pad=20)
    for lab, (px, py) in (('A', (0.01, 0.955)), ('B', (0.30, 0.955)), ('C', (0.30, 0.375))):
        fig.text(px, py, lab, fontsize=48, fontweight='bold', ha='left', va='bottom')
    save(fig, 'ch7_5_homology_map')


def m_ok(hg, g):
    return bool(hg.set_index('group').matched.get(g, False))


def fig_brain_scores(P, sc, hh):
    """Homolog recovery on the brain: rank of each region's own group in the other species (default norm)."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    main = str(P['main_norm'])
    n = len(P['group_order'])
    cmap, norm = plt.get_cmap('viridis_r'), Normalize(1, 13)
    t = sc[sc.norm == f'{main}_matched']
    lab2row = dict(zip(hh.label, hh.s456_index))
    h = t[t.species == 'human']
    h_col = {int(lab2row[r]): cmap(norm(min(k, 13))) for r, k in zip(h.region, h['rank'])}
    acr = P['m_acronym']
    m = t[t.species == 'mouse'].reset_index(drop=True)
    m_col = {int(i): cmap(norm(min(k, 13))) for i, k in zip(P['m_rows'], m['rank'])}
    assert (m.region.to_numpy() == acr).all()
    fig = plt.figure(figsize=(24, 15))
    gs = fig.add_gridspec(1, 1)
    brain_panel(fig, gs[0], h_col, m_col)
    cax = fig.add_axes([0.92, 0.35, 0.012, 0.3])
    cb = fig.colorbar(ScalarMappable(norm, cmap), cax=cax, ticks=[1, 4, 7, 10, 13])
    cb.set_ticklabels(['1 (own group best)', '4', '7', '10', '≥ 13 (chance)'])
    cb.ax.tick_params(labelsize='small')
    fig.suptitle(f'Homolog recovery on the brain ({NORM_NAMES[main]}, matched): rank of each region\'s own group '
                 f'among {n} groups of the other species; grey = no homolog', y=0.95, fontsize='medium')
    save(fig, 'ch7_7b_recovery_brains')


def fig_similarity(P, gc, dc):
    order = list(P['group_order'])
    fig, axes = plt.subplots(1, 3, figsize=(30, 15))
    for ax, (k, lab) in zip(axes, NORMS):
        S = P[f'S_{k}']
        v = float(np.quantile(np.abs(S), 0.99))
        im = ax.imshow(S, aspect='auto', cmap='RdBu_r', vmin=-v, vmax=v, interpolation='nearest')
        ax.set_xticks([])
        ax.set_yticks([])
        boxes(ax, P['h_group'], P['m_group'], order)
        add_group_bars(ax, P['h_group'], gc, labels={g: short(g) for g in order} if ax is axes[0] else None,
                       sides=('left',), width=0.025, min_label=6)
        add_group_bars(ax, P['m_division'], dc, sides=('top',), width=0.02)
        add_small_colorbar(fig, ax, im, ticks=[-v, 0, v], fmt='{:.2f}')
        ax.set_title(lab, pad=30)
        ax.set_xlabel(f'mouse regions ({S.shape[1]}, by homolog group)')
    axes[0].set_ylabel(f'human RH parcels ({P["S_srs_matched"].shape[0]}, by group)', labelpad=110)
    group_legend(fig, list(dict.fromkeys(P['m_division'])), dc, labels=DIV_ACRONYM, ncol=10, y=0.035)
    fig.text(0.5, 0.075, f'Pearson r across {len(P["genes_human"]):,} one-to-one ortholog genes; boxes = assigned '
             'homolog blocks; top strip = mouse major division', ha='center', fontsize='small')
    fig.suptitle('Mouse × human regional transcriptomic similarity (cf. Beauchamp et al. 2022, Fig 1A)', y=0.99)
    save(fig, 'ch7_6_xspecies_similarity')


def fig_similarity_all(P, gc, dc):
    S = P['S_beau_full']
    hgrp, mdiv = P['full_h_group'], P['full_m_division']
    order = list(P['group_order'])
    rank = np.array([order.index(g) if g in order else len(order) for g in hgrp])
    ri = np.argsort(rank, kind='stable')
    S = S[ri]
    fig, ax = plt.subplots(figsize=(22, 18))
    v = float(np.quantile(np.abs(S), 0.99))
    im = ax.imshow(S, aspect='auto', cmap='RdBu_r', vmin=-v, vmax=v, interpolation='nearest')
    ax.set_xticks([])
    ax.set_yticks([])
    add_group_bars(ax, hgrp[ri], gc, labels={g: short(g) for g in order + ['none']}, sides=('left',), width=0.02,
                   min_label=6)
    add_group_bars(ax, mdiv, dc, sides=('top',), width=0.02)
    edges = np.flatnonzero(mdiv[1:] != mdiv[:-1]) + 1
    for e in edges:
        ax.axvline(e - 0.5, color='black', lw=0.6)
    add_small_colorbar(fig, ax, im, ticks=[-v, 0, v], fmt='{:.2f}')
    ax.set_xlabel('mouse Oh 213 (Allen major-division order)')
    ax.set_ylabel(f'human S456 RH + cerebellum ({len(S)}, by group; unmatched last)', labelpad=150)
    group_legend(fig, list(dict.fromkeys(mdiv)), dc, labels=DIV_ACRONYM, ncol=7, y=0.06)
    ax.set_title('All regions, Beauchamp centring over the full atlases', pad=30)
    save(fig, 'ch7_6b_similarity_all')


def fig_groups(P, sc, gc, dc):
    order = list(P['group_order'])
    n = len(order)
    fig = plt.figure(figsize=(32, 12))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 0.55, 1.3], wspace=0.35)
    ax = fig.add_subplot(gs[0])
    main, alt = str(P['main_norm']), 'srs' if str(P['main_norm']) == 'beau' else 'beau'
    G = P[f'G_{main}_matched']
    v = float(np.abs(G).max())
    im = ax.imshow(G, cmap='RdBu_r', vmin=-v, vmax=v)
    ax.set_xticks(range(n), [short(g) for g in order], rotation=90, fontsize='x-small')
    ax.set_yticks(range(n), [short(g) for g in order], fontsize='x-small')
    for i in range(n):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec='black', lw=1.5))
    add_small_colorbar(fig, ax, im, ticks=[-v, 0, v], fmt='{:.2f}')
    ax.set_xlabel('mouse group')
    ax.set_ylabel('human group')
    ax.set_title(f'Group × group mean r ({NORM_NAMES[main]}, matched)', loc='left', fontsize='small')
    # recovery per normalisation
    ax = fig.add_subplot(gs[1])
    w = 0.38
    for j, (sp, (name, col)) in enumerate({'mouse': SPECIES['m'], 'human': SPECIES['h']}.items()):
        vals = [np.mean(sc[(sc.norm == k) & (sc.species == sp)]['rank'] == 1) for k, _ in RECOVERY]
        v3 = [np.mean(sc[(sc.norm == k) & (sc.species == sp)]['rank'] <= 3) for k, _ in RECOVERY]
        x = np.arange(len(RECOVERY)) + (j - 0.5) * w
        ax.bar(x, v3, w, color=col, alpha=0.35, edgecolor=col)
        ax.bar(x, vals, w, color=col, label=f'{sp} → other species')
    ax.axhline(1 / n, color='0.3', ls='--', lw=1.5)
    ax.text(len(RECOVERY) - 0.5, 1 / n + 0.01, f'chance top-1 = 1/{n}', ha='right', va='bottom', fontsize='x-small')
    ax.set_xticks(range(len(RECOVERY)), [lab for _, lab in RECOVERY], fontsize='x-small', rotation=30,
                  ha='right')
    ax.set_ylabel('own homolog group ranked 1st\n(light: top 3)')
    ax.set_ylim(0, 1)
    ax.legend(loc='upper right', fontsize='x-small')
    ax.set_title('Homolog recovery', loc='left')
    # rank per mouse region
    ax = fig.add_subplot(gs[2])
    t = sc[(sc.norm == f'{main}_matched') & (sc.species == 'mouse')].reset_index(drop=True)
    rng = np.random.default_rng(0)
    x = np.array([order.index(g) for g in t.group]) + rng.uniform(-0.25, 0.25, len(t))
    ax.scatter(x, t['rank'], c=[dc[d] for d in t.division], s=70, edgecolor='0.2', lw=0.6, zorder=3)
    tb = sc[(sc.norm == f'{alt}_matched') & (sc.species == 'mouse')].groupby('group')['rank'].median()
    ax.scatter(range(n), [tb[g] for g in order], marker='_', s=500, color='black', lw=2.5, zorder=4,
               label=f'median, {NORM_NAMES[alt]}')
    ax.axhline((n + 1) / 2, color='0.3', ls='--', lw=1.5, label='chance (median)')
    ax.set_xticks(range(n), [short(g) for g in order], rotation=90, fontsize='x-small')
    ax.set_ylim(n + 0.5, 0.5)
    ax.set_ylabel(f'rank of own human group (of {n})')
    ax.set_title(f'Each mouse region (dots: {NORM_NAMES[main]}, matched; colour = division)', loc='left',
                 fontsize='small')
    ax.legend(loc='lower right', fontsize='x-small')
    group_legend(fig, list(dict.fromkeys(t.division)), dc, labels=DIV_ACRONYM, ncol=10, y=0.0)
    save(fig, 'ch7_7_homolog_groups')


def fig_inputs(P, gc):
    """Paired X under the default normalisation (main_norm); SRS / Beauchamp alternative as thin dotted CGE curves."""
    order = list(P['group_order'])
    main, alt = str(P['main_norm']), 'srs' if str(P['main_norm']) == 'beau' else 'beau'
    fig = plt.figure(figsize=(30, 17))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.35, wspace=0.25)
    Xs = {sp: P[f'{"H" if sp == "h" else "M"}_{main}_matched'] for sp in 'hm'}
    v = float(max(np.quantile(np.abs(X), 0.99) for X in Xs.values()))  # one colour scale for both species
    for j, (sp, grp) in enumerate((('h', P['h_group']), ('m', P['m_group']))):
        ax = fig.add_subplot(gs[0, j])
        X = Xs[sp]
        if main == 'srs':
            im = ax.imshow(X, aspect='auto', cmap='viridis', vmin=0, vmax=1, interpolation='nearest')
            ticks, fmt = [0, 0.5, 1], '{:.1f}'
        else:
            im = ax.imshow(X, aspect='auto', cmap='RdBu_r', vmin=-v, vmax=v, interpolation='nearest')
            ticks, fmt = [-v, 0, v], '{:.1f}'
        ax.set_xticks([])
        ax.set_yticks([])
        add_group_bars(ax, grp, gc, labels={g: short(g) for g in order}, sides=('left',), width=0.02, min_label=5)
        add_small_colorbar(fig, ax, im, ticks=ticks, fmt=fmt)
        ax.set_title(f'{SPECIES[sp][0].capitalize()} X: {X.shape[0]} regions × {X.shape[1]:,} ortholog genes '
                     f'({NORM_NAMES[main]}, matched)', fontsize='small')
        ax.set_xlabel('genes (human refgenome order, same columns in both species)', fontsize='small')
    # per-gene spread across the matched regions: statistics fit on the matched domain vs the full atlas
    ax = fig.add_subplot(gs[1, 0])
    sds = {(sp, k): P[f'{"H" if sp == "h" else "M"}_{main}_{k}'].std(0) for sp in 'hm' for k in ('matched', 'full')}
    hi = float(np.quantile(np.concatenate(list(sds.values())), 0.999))
    bins = np.linspace(0, hi, 60)
    for (sp, k), sd in sds.items():
        name, col = SPECIES[sp]
        h, e = np.histogram(sd, bins=bins, density=True)
        ax.plot((e[:-1] + e[1:]) / 2, h, color=col, ls='-' if k == 'matched' else '--',
                label=f'{name}, fit on {k} (median {np.median(sd):.2f})')
    ax.set_xlabel(f'per-gene SD across matched regions ({NORM_NAMES[main]})')
    ax.set_ylabel('density')
    ax.legend(fontsize='x-small', loc='upper right')
    ax.set_title('How much each gene varies across the matched regions', loc='left', fontsize='small')
    # CGE vs relative distance
    ax = fig.add_subplot(gs[1, 1])
    for sp in 'hm':
        name, col = SPECIES[sp]
        for nm, dom, ls, mk, lw in ((main, 'matched', '-', 'o', None), (main, 'full', '--', None, None),
                                    (alt, 'matched', ':', None, 1.5)):
            k = f'cge_{nm}_{dom}_{sp}'
            f = P[f'{k}_fit']
            if mk:
                ax.plot(P[f'{k}_centers'], P[f'{k}_mean'], mk, color=col, ms=6, alpha=0.7)
            ax.plot(P[f'{k}_grid'], P[f'{k}_curve'], ls, color=col, lw=lw,
                    label=f'{name}, {NORM_NAMES[nm]} {dom}: λ {f[1]:.2f}, SA∞ {f[0]:.2f}')
    ax.axhline(0, color='0.5', lw=1)
    ax.set_xlabel('distance / 99th-percentile distance (human 142 mm, mouse 8 mm)')
    ax.set_ylabel(f'CGE (Pearson r, {NORM_NAMES[main]} X)')
    ax.legend(fontsize='x-small', loc='upper right')
    ax.set_title('CGE vs relative distance (dots: matched bin means)', loc='left', fontsize='small')
    fig.suptitle(f'Paired cross-species inputs on the matched domain ({NORM_NAMES[main]}, D7.9 default)', y=0.97)
    save(fig, 'ch7_8_matched_inputs')


def main():
    use_style('slides')
    FIG.mkdir(exist_ok=True)
    P = dict(np.load(HOM / 'cache/pairs.npz'))
    tab = HOM / 'tables'
    hm, hh, hg = (pd.read_csv(tab / f'homology_{k}.csv') for k in ('mouse', 'human', 'groups'))
    sc = pd.read_csv(tab / 'ch7_homology_scores.csv')
    gc = group_colors(list(hg.group))
    dc = div_colors()
    fig_map(P, hm, hh, hg, gc)
    fig_similarity(P, gc, dc)
    fig_similarity_all(P, gc, dc)
    fig_groups(P, sc, gc, dc)
    fig_brain_scores(P, sc, hh)
    fig_inputs(P, gc)


if __name__ == '__main__':
    main()
