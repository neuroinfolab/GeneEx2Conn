"""Load the Ch6 mouse data (Oh 213 regions): atlas table, directed SC, distances, ISH, divisions.

Reads the built files in GeneEx2Conn_data/mouse/ (build_region_tables.py). If they are not built yet, it rebuilds the
same arrays in memory from raw/ with build_region_tables.build(write=False) and says so; nothing is written.

Region order: the Allen major-division order of Fulcher & Fornito 2016 Fig 1 (Isocortex ... Cerebellar Nuclei),
which is also the row order of the source files (checked: each division is one contiguous block).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _shared import paths  # noqa: E402

MOUSE = paths.DATA_ROOT / 'mouse'
# Allen ontology order of the 13 major divisions (Fulcher & Fornito 2016 Fig 1; Oh 2014)
DIVISIONS = ['Isocortex', 'Olfactory Areas', 'Hippocampal Formation', 'Cortical Subplate', 'Striatum', 'Pallidum',
             'Thalamus', 'Hypothalamus', 'Midbrain', 'Pons', 'Medulla', 'Cerebellar Cortex', 'Cerebellar Nuclei']
DIV_ACRONYM = {'Isocortex': 'Isocortex', 'Olfactory Areas': 'OLF', 'Hippocampal Formation': 'HPF',
               'Cortical Subplate': 'CTXsp', 'Striatum': 'STR', 'Pallidum': 'PAL', 'Thalamus': 'TH',
               'Hypothalamus': 'HY', 'Midbrain': 'MB', 'Pons': 'P', 'Medulla': 'MY', 'Cerebellar Cortex': 'CBX',
               'Cerebellar Nuclei': 'CBN'}


def division_colors():
    """Allen atlas colour of each major division (from the structure graph), keyed by division name."""
    root = json.loads((MOUSE / 'raw/allen/structure_graph_1.json').read_text())['msg'][0]
    by_acr = {}

    def walk(n):
        by_acr[n['acronym']] = '#' + n['color_hex_triplet']
        for c in n['children']:
            walk(c)
    walk(root)
    return {d: by_acr[a] for d, a in DIV_ACRONYM.items()}


def load(verbose=True):
    """dict(regions, W_ipsi, W_contra, p_ipsi, p_contra, dist_ipsi_mm, dist_contra_mm, p_threshold,
    ish={variant_measure: regions x genes}, genes=gene_info DataFrame), rows in DIVISIONS order."""
    built = MOUSE / 'atlas/oh213_alignment.csv'
    if built.exists():
        regions = pd.read_csv(built)
        conn = dict(np.load(MOUSE / 'connectome/oh213_connectome.npz'))
        ishz = np.load(MOUSE / 'transcriptome/oh213_ish.npz')
        ish = {k: ishz[k] for k in ishz.files if k.endswith(('_energy', '_density'))}
        genes = pd.read_csv(MOUSE / 'transcriptome/gene_info.csv')
    else:
        if verbose:
            print(f'[mouse_data] {built} not built yet; rebuilding in memory from raw/ (nothing written)')
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import build_region_tables as brt
        regions, conn, ish, genes, _, _ = brt.build(write=False)
    order = np.argsort([DIVISIONS.index(d) for d in regions.major_region], kind='stable')
    assert (order == np.arange(len(order))).all(), 'source rows are not in division order; reorder everything'
    out = {k: conn[k] for k in ('W_ipsi', 'W_contra', 'p_ipsi', 'p_contra', 'dist_ipsi_mm', 'dist_contra_mm')}
    out.update(regions=regions, p_threshold=float(conn.get('p_threshold', 0.05)), ish=ish, genes=genes)
    return out


def sc(d, kind='all', hemi='ipsi'):
    """Directed SC (rows = source), diagonal zeroed. kind: 'all' (every W > 0) or 'p05' (Fulcher default: p < 0.05)."""
    W = d[f'W_{hemi}'].copy()
    if kind == 'p05':
        W[~(d[f'p_{hemi}'] < d['p_threshold'])] = 0  # NaN p (W = 0) also fails
    np.fill_diagonal(W, 0)
    return W


def sc_scaled(W, wmin):
    """Human-comparable SC scale in [0, 1]: log10(W / wmin) / log10(max / wmin) for W > 0, 0 for absent edges.

    wmin is a fixed floor shared across views (so 'all' and 'p05' use the same colour scale); weights below it
    map to a small positive value, never to 0, so presence stays distinguishable from absence.
    """
    S = np.zeros_like(W, dtype=float)
    pos = W > 0
    lo, hi = np.log10(wmin), np.log10(W.max())
    S[pos] = np.clip((np.log10(W[pos]) - lo) / (hi - lo), 0.01, 1)
    return S


def _gene_builder():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_gene_tables as bgt
    return bgt


def load_refgenome(verbose=True):
    """GRCm39 gene order table (built file, or rebuilt in memory from the raw GTF)."""
    p = MOUSE / 'refgenome/mouse_refgenome_ordered.csv'
    if p.exists():
        return pd.read_csv(p)
    if verbose:
        print(f'[mouse_data] {p} not built yet; rebuilding in memory from raw/ (nothing written)')
    import gzip
    bgt = _gene_builder()
    with gzip.open(bgt.GTF, 'rt') as fh:
        return bgt.build_refgenome(bgt.parse_gtf_genes(fh))


def load_homology(verbose=True):
    """MGI mouse-human pairs with the one_to_one flag (built file, or rebuilt in memory)."""
    p = MOUSE / 'homology/mouse_human_homology.csv'
    if p.exists():
        return pd.read_csv(p, dtype=str).assign(one_to_one=lambda t: t.one_to_one == 'True')
    if verbose:
        print(f'[mouse_data] {p} not built yet; rebuilding in memory from raw/ (nothing written)')
    bgt = _gene_builder()
    return bgt.build_homology(bgt.MGI)


# ---------------------------------------------------------------- awake rs-fMRI (Gozzi lab, via Hansen 2026 v1.0)
HANSEN_RAW = MOUSE / 'raw/hansen_synaptome_v1.0'
HANSEN_URL = 'https://raw.githubusercontent.com/netneurolab/hansen_synaptome/v1.0/data/'
HANSEN_FILES = {  # local name -> path in the v1.0 release
    'BOLD_timeseries_Awake.mat': 'function/Gozzi/BOLD_timeseries_Awake.mat',
    'FD_scrubbed_Awake.csv': 'function/Gozzi/FD_scrubbed_Awake.csv',
    'mean_SNR_masked.csv': 'function/Gozzi/mean_SNR_masked.csv',
    'rois_id_acr_names_N_182_ORDER_and_Exclusions.xlsx': 'function/Gozzi/rois_id_acr_names_N_182_ORDER_and_Exclusions.xlsx',
    'region_mapping_fc.csv': 'region_mapping_fc.csv',
}
TR_S = 1.0  # Hansen 2026 methods: TR/TE = 1000/15 ms, 7 T; scrubbed (FD 0.075 mm), band-pass 0.01-0.1 Hz, no GSR


def _hansen_bytes(name, verbose=True):
    p = HANSEN_RAW / name
    if p.exists():
        return p.read_bytes()
    if verbose:
        print(f'[mouse_data] {p} not fetched yet; reading the pinned v1.0 file from GitHub into memory')
    import urllib.request
    return urllib.request.urlopen(HANSEN_URL + HANSEN_FILES[name], timeout=300).read()


def load_gozzi(verbose=True):
    """Awake mouse BOLD (N = 10): dict(ts = mice x 162 x T, rois = DataFrame of the 162 columns, snr, tr_s).

    Column order: 81 kept ROIs (REMOVED? != 1, in the atlas ORDER sheet order) for the right hemisphere, then the
    same 81 for the left, following Hansen's code (`fc_rh = region_mapping_fc.loc[:80]`) and the atlas numbering
    (right = 101.., left = 1001..). NB: the CCF z coordinates in region_mapping_fc.csv place the first half on the
    left (z < 5700 um); prep_fc.py reports how similar the two intra-hemisphere FC matrices are.
    """
    import io
    import h5py
    from xlsx_read import read_xlsx
    rois = read_xlsx(_hansen_bytes('rois_id_acr_names_N_182_ORDER_and_Exclusions.xlsx', verbose), 'Exclusions')
    rois = rois[rois['REMOVED?'] != 1].reset_index(drop=True)
    mapping = pd.read_csv(io.BytesIO(_hansen_bytes('region_mapping_fc.csv', verbose)), index_col=0)
    assert (mapping.fc81_acr.to_numpy()[:81] == rois.ACRO.to_numpy()).all(), 'ROI order differs from the mapping file'
    cols = pd.concat([rois.assign(hemisphere='R'), rois.assign(hemisphere='L')], ignore_index=True)
    cols[['x', 'y', 'z']] = mapping[['x', 'y', 'z']].to_numpy()
    with h5py.File(io.BytesIO(_hansen_bytes('BOLD_timeseries_Awake.mat', verbose)), 'r') as h:
        ts = np.stack([h[r][()].T for r in h['BOLD_timeseries_Awake'][()].ravel()])  # MATLAB 162 x T per mouse
    assert ts.shape[1] == len(cols)
    snr = pd.read_csv(io.BytesIO(_hansen_bytes('mean_SNR_masked.csv', verbose)))
    return dict(ts=ts, rois=cols, snr=snr, tr_s=TR_S)


# ---------------------------------------------------------------- ISH at the Gozzi FC ROIs (pull_mouse_ish.py cache)
GOZZI_ISH = paths.chapter_dir(6) / 'cache/ish_unionize'
NO_ISH_ROIS = {'ProS', 'HATA', 'VISli', 'VISpor'}  # newer CCF structures without ISH unionizes


def gozzi_gene_ish(gene, roi_ids):
    """One gene over roi_ids (Allen ids): Fulcher-style combZ (each section dataset z-scored across the ROIs it covers,
    then averaged over the gene's datasets in both planes) and the mean raw expression energy. NaN = not covered."""
    parts = []
    for plane in ('coronal', 'sagittal'):
        f = GOZZI_ISH / plane / f'{gene}.csv'
        if f.exists() and f.stat().st_size:
            parts.append(pd.read_csv(f))
    if not parts:
        nan = np.full(len(roi_ids), np.nan)
        return nan, nan, 0
    W = pd.concat(parts).pivot_table(index='experiment_id', columns='structure_id',
                                     values='expression_energy').reindex(columns=roi_ids)
    Z = W.sub(W.mean(1), axis=0).div(W.std(1), axis=0)
    return Z.mean(0).to_numpy(), W.mean(0).to_numpy(), len(W)


def load_gozzi_ish(roi_ids, genes):
    """ROIs x genes combZ and mean energy for the pulled genes, plus the number of datasets per gene."""
    cz, en, n = zip(*(gozzi_gene_ish(g, roi_ids) for g in genes))
    return np.array(cz).T, np.array(en).T, np.array(n)
