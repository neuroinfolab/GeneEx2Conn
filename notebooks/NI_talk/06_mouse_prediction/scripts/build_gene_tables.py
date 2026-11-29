"""Ch6 step 2: build the gene-side mouse tables from raw/ (NCBI GRCm39 GTF, MGI homology report).

Writes to GeneEx2Conn_data/mouse/:
  refgenome/mouse_refgenome_ordered.csv  gene_index, gene_id, chromosome, start_site, feature, strand
      Same schema and rules as human_refgenome/human_refgenome_ordered.csv (NCBI RefSeq GTF, `gene` lines):
      genes sorted by chromosome accession then start (strand ignored); each gene's synonyms get extra rows that
      share its gene_index, start and strand. Includes MT and unplaced/alt contigs, as the human file does.
  homology/mouse_human_homology.csv      one row per (mouse gene, human gene) pair in an MGI homology class,
      with n_mouse / n_human per class and `one_to_one` (class with exactly one gene per species).
and to the chapter's tables/:
  ortholog_coverage.csv                  human SMT gene lists (stable_r0.2 S456, *_var) covered by one-to-one orthologs

Run from anywhere in main_env (CPU, ~1 min):
  python notebooks/NI_talk/06_mouse_prediction/scripts/build_gene_tables.py
"""
import gzip
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd  # noqa: E402

from _shared import paths  # noqa: E402

MOUSE = paths.DATA_ROOT / 'mouse'
GTF = MOUSE / 'raw/ncbi_GRCm39/GCF_000001635.27_GRCm39_genomic.gtf.gz'
MGI = MOUSE / 'raw/mgi/HOM_MouseHumanSequence.rpt'
GENE_LISTS = paths.REPO_ROOT / 'data/enigma/gene_lists'
BUILT_BY = 'GeneEx2Conn/notebooks/NI_talk/06_mouse_prediction/scripts/build_gene_tables.py'
README = {
    'refgenome': f"""# Mouse reference genome gene order (GRCm39)

`mouse_refgenome_ordered.csv`: gene_index, gene_id, chromosome, start_site, feature, strand. Same schema and rules as
`../../human_refgenome/human_refgenome_ordered.csv`: NCBI RefSeq GTF `gene` lines, sorted by chromosome accession then
start (strand ignored); synonyms are extra rows sharing the gene's index. Chromosomes NC_000067 (chr1) ... NC_000086 (X),
NC_000087 (Y), NC_005089 (MT), then unplaced / alt contigs.

Source: NCBI GCF_000001635.27 (GRCm39) genomic.gtf.gz, in ../raw/ncbi_GRCm39/ (date: ../raw/FETCH_LOG.tsv). Built by `{BUILT_BY}`.
""",
    'homology': f"""# Mouse-human orthologs

`mouse_human_homology.csv`: one row per (mouse gene, human gene) pair within an MGI homology class (DB Class Key).
`n_mouse`, `n_human`: genes per species in the class; `one_to_one`: exactly one of each (use these for mapping).
Classes with genes in only one species have the other side empty.

Source: MGI HOM_MouseHumanSequence.rpt, in ../raw/mgi/ (download date: ../raw/FETCH_LOG.tsv).
Built by `{BUILT_BY}`.
""",
}
ATTR = re.compile(r'(\w+) "([^"]*)"')


def parse_gtf_genes(lines):
    """Gene records from NCBI GTF lines: chromosome, start, strand, gene_id, synonyms."""
    rows = []
    for line in lines:
        if line.startswith('#'):
            continue
        f = line.rstrip('\n').split('\t')
        if len(f) < 9 or f[2] != 'gene':
            continue
        attrs = ATTR.findall(f[8])
        gid = next(v for k, v in attrs if k == 'gene_id')
        syn = [v for k, v in attrs if k == 'gene_synonym']
        rows.append((f[0], int(f[3]), f[6], gid, syn))
    return rows


def build_refgenome(rows):
    genes = pd.DataFrame(rows, columns=['chromosome', 'start_site', 'strand', 'gene_id', 'synonyms'])
    genes = genes.sort_values(['chromosome', 'start_site'], kind='stable').reset_index(drop=True)
    genes['gene_index'] = range(len(genes))
    syn = genes[['gene_index', 'synonyms', 'chromosome', 'start_site', 'strand']].explode('synonyms').dropna()
    syn = syn.rename(columns={'synonyms': 'gene_id'})
    out = pd.concat([genes.drop(columns='synonyms'), syn], ignore_index=True)
    out['_syn'] = out.index >= len(genes)  # primary symbol first within each index
    out = out.sort_values(['gene_index', '_syn'], kind='stable')
    out['feature'] = 'gene'
    return out[['gene_index', 'gene_id', 'chromosome', 'start_site', 'feature', 'strand']]


def build_homology(path):
    h = pd.read_csv(path, sep='\t', dtype=str)
    h['species'] = h['NCBI Taxon ID'].map({'10090': 'mouse', '9606': 'human'})
    h = h[h['species'].notna()]
    m = h[h.species == 'mouse'][['DB Class Key', 'Symbol', 'EntrezGene ID', 'Mouse MGI ID']]
    u = h[h.species == 'human'][['DB Class Key', 'Symbol', 'EntrezGene ID', 'HGNC ID']]
    m.columns = ['hom_class', 'mouse_symbol', 'mouse_entrez', 'mgi_id']
    u.columns = ['hom_class', 'human_symbol', 'human_entrez', 'hgnc_id']
    pairs = m.merge(u, on='hom_class', how='outer')
    pairs['n_mouse'] = pairs.groupby('hom_class')['mouse_symbol'].transform('nunique')
    pairs['n_human'] = pairs.groupby('hom_class')['human_symbol'].transform('nunique')
    pairs['one_to_one'] = (pairs.n_mouse == 1) & (pairs.n_human == 1)
    return pairs.sort_values(['hom_class', 'mouse_symbol', 'human_symbol']).reset_index(drop=True)


def coverage(pairs):
    o2o = set(pairs.loc[pairs.one_to_one, 'human_symbol'])
    anyh = set(pairs.loc[pairs.mouse_symbol.notna(), 'human_symbol'])
    lists = {'stable_r0.2_S456 (SMT default)': GENE_LISTS / 'stable_r0.2_schaefer_400.txt'}
    lists.update({p.stem.replace('_genes', ''): p for p in sorted(GENE_LISTS.glob('*_var_genes.txt'))})
    rows = []
    for name, p in lists.items():
        g = set(pd.read_csv(p, header=None)[0].astype(str))
        rows.append(dict(gene_list=name, n_human=len(g), n_one_to_one=len(g & o2o), frac_one_to_one=len(g & o2o) / len(g),
                         n_any_ortholog=len(g & anyh), frac_any_ortholog=len(g & anyh) / len(g)))
    return pd.DataFrame(rows)


def main():
    for p in (GTF, MGI):
        if not p.exists():
            sys.exit(f'{p} not found; run scripts/fetch_mouse_data.sh first')
    (MOUSE / 'refgenome').mkdir(exist_ok=True)
    (MOUSE / 'homology').mkdir(exist_ok=True)

    for d, text in README.items():
        (MOUSE / d / 'README.md').write_text(text)

    with gzip.open(GTF, 'rt') as fh:
        ref = build_refgenome(parse_gtf_genes(fh))
    ref.to_csv(MOUSE / 'refgenome/mouse_refgenome_ordered.csv', index=False)
    print(f'refgenome: {ref.gene_index.nunique()} genes, {len(ref)} rows (with synonyms), '
          f'{ref.chromosome.nunique()} sequences')

    pairs = build_homology(MGI)
    pairs.to_csv(MOUSE / 'homology/mouse_human_homology.csv', index=False)
    o2o = pairs[pairs.one_to_one]
    print(f'homology: {pairs.hom_class.nunique()} classes, {len(o2o)} one-to-one pairs')

    cov = coverage(pairs)
    out = paths.chapter_dir(6) / 'tables'
    out.mkdir(exist_ok=True)
    cov.to_csv(out / 'ortholog_coverage.csv', index=False)
    print(cov.to_string(index=False))


if __name__ == '__main__':
    main()
