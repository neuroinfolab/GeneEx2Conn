"""Ch3 token-level analysis (CLOSED, see ../README.md): per-token attention received and IG share (CPU, < 1 min).

Reads ../../full/cache/attn_<tag>.npz (extract_attention.py) and writes, in token_level/tables/:
  ch3_units.csv            60-gene tokens at their genome span (chromosome with most of their genes)
  ch3_unit_attention.csv   per token, model and track (attn = attention received, norm, ig = IG share):
                           mean over regions, x uniform, rank, per region set
  ch3_agreement.csv        Spearman rho between every (model, track) pair of token profiles (attn, ig)

  python notebooks/NI_talk/03_smt_attention/token_level/scripts/summarize_tokens.py \\
      --tags full_HCP_FC full_HCP_FC_FOCAL_DECAY full_HCP_FC_FOCAL_RES full_UKBB_FC \\
             full_HCP_FC_rep full_HCP_FC_FOCAL_DECAY_rep full_HCP_FC_FOCAL_RES_rep full_UKBB_FC_rep
Settings used for the figures (D3.9): layer 1, head 3 (smallest ALiBi slope), shared seed-42 fold-0 test regions.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from _shared import paths  # noqa: E402
import attn_metrics as am  # noqa: E402

CH = paths.chapter_dir(3)
OUT = CH / 'token_level'


def gene_positions(genes):
    """Chromosome (1-22, X, Y) and start site per gene from the repo's reference genome table."""
    ref = pd.read_csv(paths.REPO_ROOT / 'data/enigma/gene_lists/human_refgenome_ordered.csv')
    ref = ref[ref['chromosome'].str.match(r'NC_0000(0[1-9]|1\d|2[0-4])\.')].drop_duplicates('gene_id')
    ref['chrom'] = ref['chromosome'].str[7:9].astype(int).map(lambda c: {23: 'X', 24: 'Y'}.get(c, str(c)))
    ref = ref.set_index('gene_id')
    return ref['chrom'].reindex(genes).fillna('NA').values, ref['start_site'].reindex(genes).values


def units(genes, token_size):
    """One row per token of `token_size` consecutive genes, placed on the chromosome holding most of its genes."""
    chrom, start = gene_positions(genes)
    rows = []
    for t in range(len(genes) // token_size):
        sl = slice(t * token_size, (t + 1) * token_size)
        c = pd.Series(chrom[sl]).value_counts().index[0]
        s = start[sl][chrom[sl] == c]
        rows.append({'unit': f'T{t:03d}', 'label': f'chr{c}:{np.nanmin(s) / 1e6:.0f}-{np.nanmax(s) / 1e6:.0f}Mb',
                     'chrom': c, 'start': np.nanmin(s), 'end': np.nanmax(s), 'n_genes': int((chrom[sl] == c).sum())})
    return pd.DataFrame(rows)


def main(a):
    rows, profiles = [], {}
    U = genes_ref = split_ref = None
    for tag in a.tags:
        z = dict(np.load(CH / 'full' / 'cache' / f'attn_{tag}.npz', allow_pickle=True))
        genes, n_reg, ts = z['genes'].tolist(), int(z['n_register_tokens']), int(z['token_size'])
        if U is None:
            U, genes_ref, split_ref = units(genes, ts), genes, z['split']
        elif genes != genes_ref or not (z['split'] == split_ref).all():
            raise ValueError(f'{tag}: gene order or split differs from {a.tags[0]}')
        sets = am.region_sets(z['split'], z['networks'])
        li = a.layer % z['attn'].shape[1]
        H, L = z['attn'].shape[2], z['attn'].shape[-1]
        heads = list(range(H)) if a.head == 'mean' else [int(a.head)]
        print(f"{tag}: r_test={json.loads(str(z['meta']))['r_test']:.3f}; layer {int(z['layers'][li])}, head {a.head}")
        per_region = {track: am.received(am.token_maps(z['attn'][:, li][:, heads], z['value_norms'][:, li][:, heads], track), n_reg) * L
                      for track in am.TRACKS}
        share = am.ig_share(z['ig_abs'], ts)
        per_region['ig'] = share * share.shape[1]
        for track, v in per_region.items():
            for name, mask in sets.items():
                m = v[mask].mean(axis=0)
                rows.append(U[['unit']].assign(tag=tag, track=track, region_set=name, rel_uniform=m,
                                               rank=(-m).argsort().argsort() + 1))
            profiles[(tag, track)] = v[sets[a.region_set]].mean(axis=0)
    (OUT / 'tables').mkdir(parents=True, exist_ok=True)
    U.to_csv(OUT / 'tables' / 'ch3_units.csv', index=False)
    pd.concat(rows).to_csv(OUT / 'tables' / 'ch3_unit_attention.csv', index=False)
    keys = [k for k in profiles if k[1] in ('attn', 'ig')]
    pd.DataFrame([{'tag_a': x[0], 'track_a': x[1], 'tag_b': y[0], 'track_b': y[1],
                   'spearman_rho': spearmanr(profiles[x], profiles[y])[0]} for x in keys for y in keys]
                 ).to_csv(OUT / 'tables' / 'ch3_agreement.csv', index=False)
    print(f'wrote token_level/tables/ (layer index {a.layer}, head {a.head}, {a.region_set} regions)')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tags', nargs='+', required=True)
    p.add_argument('--layer', type=int, default=1)
    p.add_argument('--head', default='3', help="head index or 'mean'")
    p.add_argument('--region-set', default='test')
    main(p.parse_args())
