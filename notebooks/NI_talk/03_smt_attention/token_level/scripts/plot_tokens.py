"""Ch3 token-level figures (CLOSED, see ../README.md), from token_level/tables (CPU; no model imports).

Test regions (seed 42 fold 0), layer 1, head 3. For each measure M in {attn = attention received, ig = IG share}:
  ch3_circos_<M>_HCP       rings: HCP FC, focal decay, focal residual (seed A)
  ch3_circos_<M>_HCP_rep   the same rings for seed B
  ch3_circos_<M>_UKBB      rings: UKBB FC seed A, seed B
  ch3_top_tokens           top 60-gene tokens by attention (top row) and IG (bottom row), per dataset and target
  ch3_agreement            Spearman rho between token profiles of all models, attention and IG panels

  python notebooks/NI_talk/03_smt_attention/token_level/scripts/plot_tokens.py [--svg] [--no-circos]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _shared import paths  # noqa: E402
from _shared.style import MODALITY_COLORS, use_style  # noqa: E402

OUT = paths.chapter_dir(3) / 'token_level'
MEASURES = {'attn': 'Attention received', 'ig': 'Integrated gradients'}
TARGETS = ('FC', 'FC_FOCAL_DECAY', 'FC_FOCAL_RES')
TARGET_LABELS = {'FC': 'FC', 'FC_FOCAL_DECAY': 'FC focal decay', 'FC_FOCAL_RES': 'FC focal residual'}
COLORS = {('HCP', 'FC'): MODALITY_COLORS['FC'], ('HCP', 'FC_FOCAL_DECAY'): MODALITY_COLORS['distance'],
          ('HCP', 'FC_FOCAL_RES'): '#C77B30', ('UKBB', 'FC'): '#3775BA'}
CHROMS = [str(c) for c in range(1, 23)] + ['X', 'Y']


def tag(dataset, target, rep=False):
    return f'full_{dataset}_{target}' + ('_rep' if rep else '')


def parse(t):
    rep = t.endswith('_rep')
    ds, target = t[len('full_'):-4 if rep else None].split('_', 1)
    return ds, target, rep


def label(t, short=False):
    ds, target, rep = parse(t)
    return f'{ds} {TARGET_LABELS[target]}' + ('' if short else f" ({'seed B' if rep else 'seed A'})")


def color(t):
    ds, target, _ = parse(t)
    return COLORS[(ds, target)]


def profile(df, tags, measure):
    d = df[(df.track == measure) & df.tag.isin(tags)]
    return d.pivot(index='unit', columns='tag', values='rel_uniform')[list(tags)]


def fig_circos(df, units, rings, measure, title, n_label=3):
    try:
        from pycirclize import Circos
    except ImportError as e:
        raise SystemExit('pyCirclize is not installed in this env (pip install pycirclize==1.10.1 with -c pins); '
                         'skip with --no-circos') from e
    ref = pd.read_csv(paths.REPO_ROOT / 'data/enigma/gene_lists/human_refgenome_ordered.csv')
    ref = ref[ref['chromosome'].str.match(r'NC_0000(0[1-9]|1\d|2[0-4])\.')]
    ref['chrom'] = ref['chromosome'].str[7:9].astype(int).map(lambda c: {23: 'X', 24: 'Y'}.get(c, str(c)))
    sizes = ref.groupby('chrom')['start_site'].max().reindex(CHROMS)
    pos = units.assign(chrom=units.chrom.astype(str)).set_index('unit')
    pos = pos[pos.chrom.isin(CHROMS)]
    V = profile(df, rings, measure)
    vmax = float(np.nanmax(V.values))
    labelled = set()
    for t in rings:
        labelled |= set(V[t].sort_values(ascending=False).head(n_label).index)
    min_w = 0.003 * float(sizes.sum())
    ring = 20 if len(rings) <= 3 else 72 / len(rings)
    one_target = len({parse(x)[1] for x in rings}) == 1

    circos = Circos({c: (0, int(sizes[c])) for c in CHROMS}, space=1.5)
    for sector in circos.sectors:
        sector.text(f'chr{sector.name}' if sector.name in ('1', 'X') else sector.name, r=104, size=11)
        g = pos[pos.chrom == sector.name]
        outer = sector.add_track((95, 100))
        outer.axis(fc='#EEEEEE', ec='none')
        for u, row in g.iterrows():
            if u in labelled:
                outer.annotate((row.start + row.end) / 2, row.label, label_size=9, max_r=118)
        for k, t in enumerate(rings):
            r1 = 92 - k * ring
            tr = sector.add_track((r1 - ring + 2, r1))
            tr.axis(fc='none', ec='#BBBBBB', lw=0.4)
            if len(g):
                tr.bar(((g.start + g.end) / 2).values, V.loc[g.index, t].values,
                       width=np.maximum(g.end - g.start, min_w).values, vmax=vmax, color=color(t),
                       alpha=0.6 if parse(t)[2] and one_target else 1.0)
    fig = circos.plotfig(figsize=(11, 11), dpi=300)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color(t)) for t in rings]
    fig.legend(handles, [f'ring {k + 1}: {label(t)}' for k, t in enumerate(rings)],
               loc='lower center', ncol=1, fontsize=14, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(f'{MEASURES[measure]} per 60-gene token, {title} (layer 1, head 3; test regions; bars up to '
                 f'{vmax:.1f}x uniform)', fontsize=13, y=0.98)
    return fig


def fig_top(df, units, panels, top=12):
    labels = units.set_index('unit').label
    fig, axes = plt.subplots(2, len(panels), figsize=(6.4 * len(panels), 2 * (0.42 * top + 1.6)),
                             constrained_layout=True, squeeze=False)
    for r, measure in enumerate(MEASURES):
        V = profile(df, panels, measure)
        for c, t in enumerate(panels):
            ax = axes[r, c]
            s = V[t].sort_values(ascending=False).head(top)[::-1]
            ax.barh(range(len(s)), s.values, color=color(t), alpha=1.0 if measure == 'attn' else 0.6)
            ax.set_yticks(range(len(s)), labels.loc[s.index], fontsize=12)
            ax.axvline(1, color='k', ls='--', lw=1.5)
            ax.set_title(f'{label(t, short=True)}\n{MEASURES[measure].lower()}', fontsize=17)
            ax.set_xlabel('x uniform')
    return fig


def fig_agreement(tags):
    df = pd.read_csv(OUT / 'tables' / 'ch3_agreement.csv')
    fig, axes = plt.subplots(1, 2, figsize=(22, 10), constrained_layout=True)
    lbl = [label(t).replace(' (', '\n(') for t in tags]
    for ax, measure in zip(axes, MEASURES):
        d = df[(df.track_a == measure) & (df.track_b == measure)]
        R = d.pivot(index='tag_a', columns='tag_b', values='spearman_rho').loc[list(tags), list(tags)].values
        im = ax.imshow(R, cmap='RdBu_r', vmin=-1, vmax=1)
        for i in range(len(tags)):
            for j in range(len(tags)):
                ax.text(j, i, f'{R[i, j]:.2f}', ha='center', va='center', fontsize=12)
        ax.set_xticks(range(len(tags)), lbl, fontsize=11, rotation=90)
        ax.set_yticks(range(len(tags)), lbl, fontsize=11)
        ax.set_title(MEASURES[measure])
    fig.colorbar(im, ax=axes, fraction=0.02, label='Spearman ρ (token profiles, test regions)')
    return fig


def main(a):
    use_style('slides')
    (OUT / 'figures').mkdir(exist_ok=True)
    df = pd.read_csv(OUT / 'tables' / 'ch3_unit_attention.csv')
    df = df[df.region_set == 'test']
    units = pd.read_csv(OUT / 'tables' / 'ch3_units.csv')

    def save(fig, name):
        for f in (('png', 'svg') if a.svg else ('png',)):
            fig.savefig(OUT / 'figures' / f'{name}.{f}', dpi=300)
        plt.close(fig)

    hcp = [tag('HCP', t) for t in TARGETS]
    hcp_rep = [tag('HCP', t, rep=True) for t in TARGETS]
    ukbb = [tag('UKBB', 'FC'), tag('UKBB', 'FC', rep=True)]
    for measure in ([] if a.no_circos else MEASURES):
        save(fig_circos(df, units, hcp, measure, 'HCP, seed A'), f'ch3_circos_{measure}_HCP')
        save(fig_circos(df, units, hcp_rep, measure, 'HCP, seed B'), f'ch3_circos_{measure}_HCP_rep')
        save(fig_circos(df, units, ukbb, measure, 'UKBB FC, seeds A and B'), f'ch3_circos_{measure}_UKBB')
    save(fig_top(df, units, hcp + [tag('UKBB', 'FC')]), 'ch3_top_tokens')
    save(fig_agreement(hcp + [tag('UKBB', 'FC')] + hcp_rep + [tag('UKBB', 'FC', rep=True)]), 'ch3_agreement')
    print(f'wrote {OUT / "figures"}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--no-circos', action='store_true')
    p.add_argument('--svg', action='store_true')
    main(p.parse_args())
