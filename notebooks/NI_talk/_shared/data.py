"""Thin wrappers over data/data_load.py for HCP-YA S456: connectomes, CGE, distances and edge masks.

Importing this module chdirs to the repo root, because the repo loaders read './data/...' paths.
regions: 'all' = 456 parcels (cortex + subcortex + cerebellum), 'cortex' = first 400 (Schaefer-400, 7-Networks order).
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from _shared import paths

paths.enter_repo()
from data.data_load import load_connectome, load_coords, load_transcriptome  # noqa: E402

N_REGIONS = {'all': 456, 'cortex': 400}
ATLAS_CSV = paths.REPO_ROOT / 'data/atlases/atlas-4S456Parcels_dseg_reformatted.csv'


def atlas(regions='all'):
    """S456 atlas table (label, network_label, hemisphere L/R/B, structure, mni_x/y/z, ...)."""
    return pd.read_csv(ATLAS_CSV).iloc[:N_REGIONS[regions]].reset_index(drop=True)


def load_hcp(measure='FC', regions='all'):
    """HCP-YA group connectome via load_connectome (FC: mean FC; SC: log1p(count)/max). Diagonal 0."""
    return load_connectome(parcellation='S456', dataset='HCP', measure=measure,
                           omit_subcortical=(regions == 'cortex'))


def load_cge(regions='all', gene_list='0.2', zscore=False, run_PCA=None):
    """Correlated gene expression: Pearson r between regional AHBA profiles. Regions without data are NaN rows/cols.

    zscore=True z-scores each gene across the selected regions first (as Hansen 2023 / abagen CGE), which removes
    the shared mean-expression profile; the raw version is mostly positive. The result depends on `regions`.
    run_PCA='95var' correlates the 95%-variance PC scores instead, exactly the `transcriptome_PCA_95var` input that
    Simulation gives PCA-input models (sim/sim.py); PCA is fit on the selected regions.
    """
    X = load_transcriptome(parcellation='S456', gene_list=gene_list, sort_genes='refgenome',
                           omit_subcortical=(regions == 'cortex'), run_PCA=run_PCA)
    with np.errstate(invalid='ignore', divide='ignore'):
        if zscore:
            X = (X - np.nanmean(X, axis=0)) / np.nanstd(X, axis=0)
        return np.corrcoef(X)


def load_dist(regions='all'):
    """Euclidean distance (mm) between MNI parcel centroids."""
    coords = load_coords(parcellation='S456', omit_subcortical=(regions == 'cortex'))
    return cdist(coords, coords)


def edge_mask(kind='full', regions='all'):
    """Symmetric n x n bool mask, diagonal False.

    kind: 'full' (all pairs), 'intra' (L-L and R-R; cerebellar 'B' parcels excluded), 'inter' (L-R),
    'LL', 'RR'. Hemisphere comes from the atlas `hemisphere` column, not from folding coordinates.
    """
    h = atlas(regions)['hemisphere'].to_numpy()
    hi, hj = h[:, None], h[None, :]
    lateral = np.isin(hi, ['L', 'R']) & np.isin(hj, ['L', 'R'])
    masks = {
        'full': np.ones((len(h), len(h)), dtype=bool),
        'intra': lateral & (hi == hj),
        'inter': lateral & (hi != hj),
        'LL': (hi == 'L') & (hj == 'L'),
        'RR': (hi == 'R') & (hj == 'R'),
    }
    m = masks[kind]
    np.fill_diagonal(m, False)
    return m
