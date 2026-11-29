"""Paired cross-species inputs on one ortholog gene set, with the Ch7 input normalisation (D7.9).

  XSPECIES_NORM = 'beau'  default: Beauchamp et al. 2022 (z-score each region across genes, then centre each gene)
                  'srs'   alternative: per-gene scaled robust sigmoid (the NeurIPS-style model input operator)
Both go through the repo normaliser data.data_load.normalize_genes_across_regions, with the per-gene statistics taken
from reference rows (default: the homology-matched regions of each species, D7.8) and applied to every region.

Base matrices (regions x genes, human refgenome gene order, same columns in both species):
  human  AHBA S456 parcel means, SRS processing, mirror + interpolate, 456 rows. Ch7 uses the cerebellum-corrected
         table (AHBA_CBFIX, read in place from gtex_gp; built 2026-11-05 with abagen after the cerebellar structure
         fix). The GeneEx2Conn_data S456 tables predate that fix: their 10 cerebellar rows hold brainstem wells. Repo
         defaults are unchanged; human_table='default' reproduces the old input. Genes and order come from the
         repo loader (gene_list '0.2').
  mouse  'beau': log2(1 + ISH comb energy) (Beauchamp used log2 ISH energy); 'srs' / 'zscore': combZ energy; Oh 213
Genes: human 0.2 genes with an MGI one-to-one ortholog whose Oh ISH is measured in all 213 regions (3,324).

  from xspecies_inputs import XSPECIES_NORM, paired_inputs, matched_rows
"""
import sys
from functools import lru_cache
from pathlib import Path

HOM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOM.parents[1]))  # NI_talk
sys.path.insert(0, str(HOM.parents[1] / '06_mouse_prediction/scripts'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import mouse_data as md  # noqa: E402
from _shared import paths  # noqa: E402

XSPECIES_NORM = 'beau'
GTEX_AHBA = Path('/scratch/asr655/neuroinformatics/Seq2GeneEx/gtex_gp/data/raw/ahba/S456/microarray/srs')
AHBA_CBFIX = GTEX_AHBA / 'AHBA_schaefer456_mean_mirror_interpolate.csv'
HUMAN_TABLE = 'cbfix'
MOUSE_BASE = {'beau': 'log2_energy', 'srs': 'combZ', 'zscore': 'combZ'}


def ahba_donor_counts():
    """Number of AHBA donors with real samples in each S456 parcel (corrected per-donor tables), length 456."""
    n = np.zeros(456, dtype=int)
    for f in sorted(GTEX_AHBA.glob('AHBA_schaefer456_[0-9]*.csv')):
        n += pd.read_csv(f, usecols=[0, 1]).iloc[:, 1].notna().to_numpy()
    return n


@lru_cache(maxsize=2)
def paired_base(human_table=HUMAN_TABLE):
    """dict(genes_h, genes_m, H (456 x G), M_log2_energy (213 x G), M_combZ (213 x G))."""
    paths.enter_repo()
    from data.data_load import load_transcriptome
    H, hgenes = load_transcriptome(parcellation='S456', gene_list='0.2', sort_genes='refgenome',
                                   return_valid_genes=True)
    H, hgenes = np.asarray(H, float), list(hgenes)
    if human_table == 'cbfix':
        fix = pd.read_csv(AHBA_CBFIX, usecols=['label'] + hgenes)
        ref = pd.read_csv(paths.DATA_ROOT / 'Penn_UKBB_data/AHBA_population_MH/AHBA_schaefer456_mean_mirror_interpolate.csv',
                          usecols=['label'])
        assert (fix.label.to_numpy() == ref.label.to_numpy()).all(), 'cbfix table rows are not in S456 order'
        H = fix[hgenes].to_numpy(float)
    elif human_table != 'default':
        raise ValueError(f"human_table must be 'cbfix' or 'default', got {human_table!r}")
    hom = md.load_homology(verbose=False)
    h2m = dict(zip(hom.human_symbol[hom.one_to_one], hom.mouse_symbol[hom.one_to_one]))
    d = md.load(verbose=False)
    pos = {g: i for i, g in enumerate(d['genes'].acronym.astype(str))}
    Z, E = d['ish']['combZ_energy'], d['ish']['comb_energy']
    keep = [(j, pos[h2m[g]]) for j, g in enumerate(hgenes) if g in h2m and h2m[g] in pos]
    n_orth = len(keep)
    keep = [(j, k) for j, k in keep if not np.isnan(Z[:, k]).any() and not np.isnan(E[:, k]).any()]
    hcol, mcol = map(np.array, zip(*keep))
    genes_h = np.array([hgenes[j] for j in hcol], dtype='U')
    return dict(genes_h=genes_h, genes_m=np.array([h2m[g] for g in genes_h], dtype='U'), H=H[:, hcol],
                M_log2_energy=np.log2(1 + E[:, mcol]), M_combZ=Z[:, mcol],
                n_counts=(len(hgenes), n_orth, len(hcol)))


def matched_rows():
    """(human S456 row indices, mouse Oh row indices) of the homology-matched domain, each ordered by homolog group."""
    tab = HOM / 'tables'
    hm, hh, hg = (pd.read_csv(tab / f'homology_{k}.csv') for k in ('mouse', 'human', 'groups'))
    order = hg.group[hg.matched].tolist()
    H = paired_base()['H']
    hh = hh[hh.matched & ~np.isnan(H[hh.s456_index]).any(1)]
    hh = hh.iloc[np.argsort([order.index(g) for g in hh.group], kind='stable')]
    hm = hm[hm.matched]
    hm = hm.iloc[np.argsort([order.index(g) for g in hm.group], kind='stable')]
    return hh.s456_index.to_numpy(), hm.oh213_index.to_numpy()


def paired_inputs(norm=XSPECIES_NORM, h_ref='matched', m_ref='matched', scale=None):
    """(human X 456 x G, mouse X 213 x G) normalised with `norm`; h_ref / m_ref: 'matched' (default), None (whole
    atlas) or explicit row indices. Rows outside the reference are transformed with the reference statistics.
    scale: None (as Beauchamp) or 'global': divide each species' X by one number, its RMS over the reference rows, so
    both species have unit overall spread while every gene and region keeps its relative scale (the closest change
    to the Beauchamp recipe that removes the human/mouse scale gap; transfer inputs, checkpoint 2)."""
    from data.data_load import normalize_genes_across_regions
    B = paired_base()
    hr, mr = matched_rows() if 'matched' in (h_ref, m_ref) else (None, None)
    h_ref = hr if isinstance(h_ref, str) else h_ref
    m_ref = mr if isinstance(m_ref, str) else m_ref
    Hx = normalize_genes_across_regions(B['H'], norm, ref_rows=h_ref)
    Mx = normalize_genes_across_regions(B[f'M_{MOUSE_BASE[norm]}'], norm, ref_rows=m_ref)
    if scale == 'global':
        Hx = Hx / np.sqrt(np.nanmean(Hx[h_ref if h_ref is not None else slice(None)] ** 2))
        Mx = Mx / np.sqrt(np.nanmean(Mx[m_ref if m_ref is not None else slice(None)] ** 2))
    elif scale is not None:
        raise ValueError(f"scale must be None or 'global', got {scale!r}")
    return Hx, Mx
