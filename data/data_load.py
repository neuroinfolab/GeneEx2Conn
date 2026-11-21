from env.imports import *

relative_data_path = os.path.normpath(os.getcwd() + os.sep + os.pardir) + '/GeneEx2Conn_data'
absolute_data_path = '/scratch/asr655/neuroinformatics/GeneEx2Conn_data'

def _apply_pca(data, var_thresh=0.95, version='95var'):
        """
        Helper to apply PCA with variance threshold.
        Args:
            data: Input data matrix
            var_thresh: Variance threshold for PCA components (default 0.95)
            version: Either '95var' for variance threshold or 'full' for all components
        """
        # Find rows without NaNs
        valid_rows = ~np.isnan(data).any(axis=1)
        
        # Fit PCA on valid rows only
        pca = PCA()
        data_valid = data[valid_rows]
        data_pca_valid = pca.fit_transform(data_valid)
        
        if version == '95var':
            # Get number of components based on variance threshold
            cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
            n_components = np.argmax(cumulative_variance >= var_thresh) + 1
            print(f"Number of components for 95% variance PCA: {n_components}")
            
            data_pca = np.full((data.shape[0], n_components), np.nan)
            data_pca[valid_rows] = data_pca_valid[:, :n_components]
        else:
            # Return full PCA matrix
            data_pca = np.full((data.shape[0], data_pca_valid.shape[1]), np.nan)
            data_pca[valid_rows] = data_pca_valid
            
        return data_pca

def get_iPA_masks(parcellation):
    """
    Get hemisphere and subcortical masks for a given parcellation.
    
    Args:
        parcellation (str): Name of parcellation (e.g. 'iPA_391')
        
    Returns:
        tuple: (hemi_mask_list, subcort_mask_list, n_cortical)
            - hemi_mask_list: List of 0s and 1s indicating right (1) vs left (0) hemisphere
            - subcort_mask_list: List of 0s and 1s indicating subcortical (1) vs cortical (0) regions
            - n_cortical: Number of cortical regions (optional)
    """
    BHA2_path = absolute_data_path + '/BHA2/'
    metadata = pd.read_csv(os.path.join(BHA2_path, parcellation, f'{parcellation}.csv'), index_col=0)

    # Create hemisphere mask based on right-sided regions
    right_cols = [col for col in metadata.columns if '_R' in col]
    hemi_mask = (metadata[right_cols] > 0).any(axis=1).astype(int)
    hemi_mask_list = hemi_mask.tolist()

    # Create subcortical mask based on subcortical regions 
    subcort_cols = [col for col in metadata.columns if 'Subcortical' in col]
    subcort_mask = (metadata[subcort_cols] > 0).any(axis=1).astype(int)
    subcort_mask_list = subcort_mask.tolist()

    # Count number of cortical regions (where subcortical mask is 0)
    n_cortical = sum(x == 0 for x in subcort_mask_list)

    return hemi_mask_list, subcort_mask_list, n_cortical

def load_transcriptome(parcellation='S456', gene_list='0.2', dataset='AHBA', run_PCA=None, omit_subcortical=False, hemisphere='both', impute_strategy='mirror_interpolate', sort_genes='refgenome', return_valid_genes=False, null_model='none', random_seed=42, gene_norm=None, gene_norm_ref=None):
    """
    Load transcriptome data with optional PCA reduction.
    
    Args:
        parcellation (str): Brain parcellation ('S100', 'S400'). Default: 'S100'
        gene_list (str): Gene subset ('0.2', '1', 'brain', 'neuron', 'oligodendrocyte', 
            'synaptome', 'layers', 'all_abagen', 'syngo'). Default: '0.2'
        dataset (str): Source dataset ('AHBA', 'GTEx', 'AHBA in GTEx', 'UTSW', 
            'AHBA in UTSW'). Default: 'AHBA'
        run_PCA (bool): Apply PCA with 95% variance threshold. Default: False
        omit_subcortical (bool): Exclude subcortical regions. Default: False
        hemisphere (str): Brain hemisphere ('both', 'left', 'right'). Default: 'both'
        impute_strategy (str): How to impute missing values ('mirror', 'interpolate', 'mirror_interpolate'). Default: None (otherwise: 'mirror_interpolate' recommended)
        sort_genes (str): Sort genes based on reference genome order 'refgenome', or by mean expression across brain 'expression', or alphabetically (None). Default: 'expression'
        null_model (str): Shuffle gene expression data as in spin test null model. Default: none, spin, random
        gene_norm (str): Opt-in per-gene renormalisation across all parcels before PCA, region subsetting and nulls:
            None (default, unchanged), 'srs' (abagen scaled robust sigmoid), 'zscore', or 'beau' (Beauchamp et al.
            2022: z-score each parcel across genes, then centre each gene). NaN parcels stay NaN.
            Matches inputs normalised per gene across regions, e.g. mouse ISH for cross-species transfer (NI talk Ch7).
        gene_norm_ref (array of int): Opt-in reference parcels (row indices of the full parcellation) whose per-gene
            statistics define gene_norm; the transform is then applied to every parcel. Default None: all parcels.
    Returns
        np.ndarray: Processed gene expression data
    """
    if dataset == 'AHBA':
        # Load in global gene data for a given parcellation
        if parcellation == 'S100':
            region_labels = [label.replace('L', 'LH_', 1) if label.startswith('L') else label.replace('R', 'RH_', 1) if label.startswith('R') else label for label in pd.read_csv('./data/enigma/schaef114_regions.txt', header=None).values.flatten().tolist()]
            genes_data = pd.read_csv(f"./data/enigma/allgenes_stable_r{gene_list}_schaefer_{parcellation[1:]}.csv") # from https://github.com/saratheriver/enigma-extra/tree/master/ahba
        elif parcellation == 'S456':
            AHBA_UKBB_path = absolute_data_path + '/Penn_UKBB_data/AHBA_population_MH/'
            if impute_strategy == 'mirror':
                genes_data = pd.read_csv(os.path.join(AHBA_UKBB_path, 'AHBA_schaefer456_mean_mirror.csv'))
            elif impute_strategy == 'interpolate':
                genes_data = pd.read_csv(os.path.join(AHBA_UKBB_path, 'AHBA_schaefer456_mean_interpolate.csv'))
            elif impute_strategy == 'mirror_interpolate':
                genes_data = pd.read_csv(os.path.join(AHBA_UKBB_path, 'AHBA_schaefer456_mean_mirror_interpolate.csv'))
            elif impute_strategy == 'raw_mirror_interpolate':
                genes_data = pd.read_csv(os.path.join(AHBA_UKBB_path, 'AHBA_schaefer456_raw_mean_mirror_interpolate.csv'))
            else:
                genes_data = pd.read_csv(os.path.join(AHBA_UKBB_path, 'AHBA_schaefer456_mean.csv'))
            genes_data = genes_data.drop('label', axis=1)
            region_labels = [row['label_7network'] if pd.notna(row['label_7network']) else row['label'] for _, row in pd.read_csv('./data/atlases/atlas-4S456Parcels_dseg_reformatted.csv').iterrows()]
        elif 'iPA' in parcellation: # options are iPA_183, iPA_391, iPA_568. iPA_729
            BHA2_path = './data/BHA2/' if parcellation == 'iPA_183' else absolute_data_path + '/BHA2/'
            genes_data = pd.read_csv(os.path.join(BHA2_path, parcellation, 'transcriptomics.csv'), index_col=0).T
            genes_list = genes_data.columns.tolist()
        
        # Choose gene list for subsetting genes_data
        if 'var' in gene_list: # ~250 most variable genes of 0.2 across brain
            var_num = gene_list.split('_')[0]
            genes_list = pd.read_csv(f'./data/enigma/gene_lists/{var_num}_var_genes.txt', header=None)[0].tolist()
        elif 'iPA' in parcellation:
            genes_list_abagen = pd.read_csv(f"./data/enigma/gene_lists/stable_r{gene_list}_schaefer_400.txt", header=None)[0].tolist() # broadest gene list
            genes_list = list(set(genes_list).intersection(set(genes_list_abagen)))
        elif gene_list == '0.2' or gene_list == '1': # ~7.5k for 0.2, ~15k for 1
            if parcellation == 'S156':
                genes_list = pd.read_csv(f"./data/enigma/gene_lists/stable_r{gene_list}_schaefer_100.txt", header=None)[0].tolist()
            elif parcellation == 'S456':
                genes_list = pd.read_csv(f"./data/enigma/gene_lists/stable_r{gene_list}_schaefer_400.txt", header=None)[0].tolist()
            else:
                genes_list = pd.read_csv(f"./data/enigma/gene_lists/stable_r{gene_list}_schaefer_{parcellation[1:]}.txt", header=None)[0].tolist()
        elif gene_list == 'richiardi2015': # 136 genes usually subset to ~105
            genes_list = pd.read_csv('./data/enigma/gene_lists/richiardi2015.txt', header=None)[0].tolist()
        elif gene_list == 'syngo': # ~1.5k genes
            genes_list = pd.read_csv('./data/enigma/gene_lists/syngo.txt', header=None)[0].tolist()
        elif gene_list in ['brain', 'neuron', 'oligodendrocyte', 'synaptome', 'layers']:
            genes_list = abagen.fetch_gene_group(gene_list)
        elif gene_list == 'all_abagen':  # ~5.4k genes defined by Burt, Nat. Neuro. (2018)
            genes_list = set.union(
                        set(abagen.fetch_gene_group('brain')), # ~1.8k genes
                        set(abagen.fetch_gene_group('neuron')), # ~2.3k genes
                        set(abagen.fetch_gene_group('oligodendrocyte')), # 1.6k genes
                        set(abagen.fetch_gene_group('synaptome')), # 1.7k genes
                        set(abagen.fetch_gene_group('layers'))) # 45 genes
        elif gene_list == 'mouse_orth': # human 0.2 genes with a 1:1 mouse ortholog measured by Allen ISH in all 77 cross-species test ROIs (NI talk Ch7)
            genes_list = pd.read_csv('./data/enigma/gene_lists/mouse_orth_r0.2_gozzi77.txt', header=None)[0].tolist()
        elif gene_list == 'lake_shared': # ~500 genes
            genes_list = pd.read_csv('./data/enigma/gene_lists/lake_shared.txt', header=None)[0].tolist()
    
        # Default subset genes to reference genome or keep all
        if gene_list == '1': # specifically for autoencoder style model
            if return_valid_genes:
                return np.array(genes_data), genes_list
            return np.array(genes_data)
        else:
            human_refgenome = pd.read_csv(absolute_data_path + '/human_refgenome/human_refgenome_ordered.csv')
            ordered_genes = human_refgenome['gene_id'].tolist()
            gene_order_dict = {gene: idx for idx, gene in enumerate(ordered_genes)}
            valid_genes = [gene for gene in genes_list if gene in gene_order_dict and gene in genes_data.columns]

        if sort_genes == 'refgenome':
            print("Resorting genes by reference genome order")
            # Resort genes data based on reference genome order
            valid_genes.sort(key=lambda x: gene_order_dict[x])
            genes_data = np.array(genes_data[valid_genes])
        elif sort_genes == 'expression':
            print("Resorting genes by expression level")
            genes_data = np.array(genes_data[valid_genes])
            mean_expr = np.nanmean(genes_data, axis=0)
            sort_idx = np.argsort(mean_expr)
            genes_data = genes_data[:, sort_idx]
            valid_genes = [valid_genes[i] for i in sort_idx]
        elif sort_genes == 'random':
            print("Randomly resorting genes")
            np.random.seed(random_seed)
            random_genes = np.random.permutation(valid_genes)
            genes_data = np.array(genes_data[random_genes])
            valid_genes = random_genes
        elif 'kmeans' in sort_genes: 
            # gene bin clusters based on contsrained k-means, options: 20bin_constrained_kmeans, 60bin_constrained_kmeans, 180bin_constrained_kmeans
            genes_list = pd.read_csv(f'./data/enigma/gene_lists/{sort_genes}.txt', header=None)[0].tolist()
            genes_data = np.array(genes_data[genes_list])
            valid_genes = genes_list
        # Geneformer embeddings hack
        elif sort_genes == 'geneformer_raw':
            genes_data = pd.read_csv("./data/gene_emb/geneformer_raw/embeddings/ahba_embeddings.csv", index_col=0)
            genes_data = genes_data.to_numpy()
            # Z-score normalize the embeddings
            genes_data = (genes_data - np.mean(genes_data, axis=0)) / np.std(genes_data, axis=0)
            # Shift rows 454 and above down by 1 and insert NaN row at 454
            genes_data = np.insert(genes_data, 454, np.nan, axis=0)
            return genes_data, genes_list
        elif sort_genes == 'geneformer_srs':
            genes_data = pd.read_csv("./data/gene_emb/geneformer_srs/embeddings/ahba_embeddings.csv", index_col=0)
            genes_data = genes_data.to_numpy()
            # Z-score normalize the embeddings
            genes_data = (genes_data - np.mean(genes_data, axis=0)) / np.std(genes_data, axis=0)
            # Shift rows 454 and above down by 1 and insert NaN row at 454
            genes_data = np.insert(genes_data, 454, np.nan, axis=0)
            return genes_data, genes_list
        else:
             genes_data = np.array(genes_data[valid_genes])

        # Opt-in per-gene renormalisation across parcels (before PCA, region subsetting and nulls)
        if gene_norm is not None:
            genes_data = normalize_genes_across_regions(genes_data, gene_norm, ref_rows=gene_norm_ref)

        # Apply PCA if specified
        if run_PCA is not None:
            genes_data = _apply_pca(genes_data, version=run_PCA)

        # base return for iPA parcellation
        
        if null_model == 'spin' and 'iPA' in parcellation:
            hemi_mask, subcortical_mask, n_cortical = get_iPA_masks(parcellation)
            # load spins
            spins_df_10k = pd.read_csv(f'./data/enigma/10000_{parcellation}_null_spins.csv')
            spins_df_10k = spins_df_10k.sort_values('mean_error_rank', ascending=True)
            seed_to_index = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 42: 9}
            # Get spin index based on random seed
            spin_idx = seed_to_index.get(random_seed, 0)# Get spin indices
            cortical_spins_list = spins_df_10k['cortical_spins'].tolist()
            cortical_spins_list = [eval(x) for x in cortical_spins_list]
            cortical_spin_indices = np.array(cortical_spins_list)
            subcortical_spins_list = spins_df_10k['subcortical_spins'].tolist()
            subcortical_spins_list = [eval(x) for x in subcortical_spins_list]
            subcortical_spin_indices = np.array(subcortical_spins_list)
    
            cortical_spin_idx = cortical_spin_indices[spin_idx]
            subcortical_spin_idx = subcortical_spin_indices[spin_idx]

            genes_data = np.vstack([genes_data[cortical_spin_idx], genes_data[subcortical_spin_idx+n_cortical]])
        elif 'iPA' not in parcellation:
            # Drop subcortical regions if specified
            if omit_subcortical:
                n = (genes_data.shape[0] // 100) * 100 # Hacky way to retain only cortical regions by rounding down to nearest hundred
                genes_data = genes_data[:n, :]
                region_labels = region_labels[:n]
            
            # Subset genes_data and region_labels based on hemisphere
            lh_indices, rh_indices = [i for i, label in enumerate(region_labels) if 'LH' in label], [i for i, label in enumerate(region_labels) if 'RH' in label]
            lh_labels, rh_labels = [region_labels[i] for i in lh_indices], [region_labels[i] for i in rh_indices]
            if hemisphere == 'left':
                genes_data = genes_data[lh_indices, :]
                region_labels = lh_labels
            elif hemisphere == 'right':
                genes_data = genes_data[rh_indices, :]
                region_labels = rh_labels
        
        if null_model == 'spin' and parcellation == 'S456':
            print('Spinning gene expression')
            spins_df_10k = pd.read_csv('./data/enigma/10000_null_spins.csv')
            spins_df_10k = spins_df_10k.sort_values('mean_error_rank', ascending=True)
            
            seed_to_index = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 42: 9}
            # Add mappings for seeds 10 to 1000 (excluding any already present)
            next_idx = max(seed_to_index.values()) + 1
            for seed in range(10, 1001):
                if seed not in seed_to_index:
                    seed_to_index[seed] = next_idx
                    next_idx += 1
            
            # Get spin index based on random seed
            spin_idx = seed_to_index.get(random_seed, 0)
            print(f"Spin index for seed {random_seed}: {spin_idx}")
            print(f"Mean error rank for spin index {spin_idx}: {spins_df_10k['mean_error_rank'].iloc[spin_idx]}")

            # Get spin indices
            cortical_spins_list = spins_df_10k['cortical_spins'].tolist()
            cortical_spins_list = [eval(x) for x in cortical_spins_list]
            cortical_spin_indices = np.array(cortical_spins_list)
            subcortical_spins_list = spins_df_10k['subcortical_spins'].tolist()
            subcortical_spins_list = [eval(x) for x in subcortical_spins_list]
            subcortical_spin_indices = np.array(subcortical_spins_list)
    
            cortical_spin_idx = cortical_spin_indices[spin_idx]
            subcortical_spin_idx = subcortical_spin_indices[spin_idx]
            
            if omit_subcortical:
                genes_data = genes_data[cortical_spin_idx]
            else:
                genes_data = np.vstack([genes_data[cortical_spin_idx], genes_data[subcortical_spin_idx+400]])
        elif null_model == 'random':
            print('Randomly permuting regional gene expression')
            rng = np.random.default_rng(random_seed)
            genes_data = rng.permutation(genes_data)
        
        if return_valid_genes:
            return genes_data, valid_genes
        
        return genes_data

def normalize_genes_across_regions(genes_data, gene_norm, ref_rows=None):
    """Normalise each gene (column) across regions (rows); rows with NaNs are left as NaN.

    gene_norm: 'srs' (abagen scaled robust sigmoid, as abagen's default gene normalisation), 'zscore', or 'beau'
        (Beauchamp et al. 2022, eLife 11:e79418: z-score each region across genes, then subtract each gene's mean).
    ref_rows: optional row indices of the reference regions. The per-gene statistics (median / IQR / min / max for
        'srs', mean / SD for 'zscore', mean for 'beau') come from the valid reference rows and are applied to every
        valid row, so non-reference rows can fall outside the reference range (e.g. outside [0, 1] for 'srs').
        Default None: every valid row (unchanged behaviour). Used by NI talk Ch7 for the homology-matched domain;
        works on any regions x genes array (human or mouse).
    """
    X = np.asarray(genes_data, dtype=float)
    ok = ~np.isnan(X).any(axis=1)
    ref = ok.copy() if ref_rows is None else np.zeros(len(X), dtype=bool)
    if ref_rows is not None:
        ref[np.asarray(ref_rows, dtype=int)] = True
        ref &= ok
    out = np.full_like(X, np.nan)
    if gene_norm == 'srs':
        if ref_rows is None:
            from abagen.correct import normalize_expression
            out[ok] = normalize_expression(pd.DataFrame(X[ok]), norm='srs').to_numpy()
        else:  # abagen's _srs (robust sigmoid, then min-max rescale) with reference-row statistics
            from scipy import stats as sstats
            med = np.median(X[ref], axis=0)
            iqr = sstats.iqr(X[ref], axis=0, scale='normal')
            sig = 1 / (1 + np.exp(-(X[ok] - med) / iqr))
            sig_ref = 1 / (1 + np.exp(-(X[ref] - med) / iqr))
            lo, hi = sig_ref.min(axis=0), sig_ref.max(axis=0)
            out[ok] = (sig - lo) / (hi - lo)
    elif gene_norm == 'zscore':
        out[ok] = (X[ok] - X[ref].mean(axis=0)) / X[ref].std(axis=0)
    elif gene_norm == 'beau':
        Z = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)
        out[ok] = Z[ok] - Z[ref].mean(axis=0)
    else:
        raise ValueError(f"gene_norm must be None, 'srs', 'zscore' or 'beau', got {gene_norm!r}")
    return out



def load_cell_types(parcellation='S456', omit_subcortical=True, ref_dataset='Jorstad'):
    """
    Load cell type data for Schaefer 400 parcellation
    
    Args:
        parcellation (str): Must be 'S456'
        omit_subcortical (bool): If False, array will be padded with zeros for subcortical regions
        ref_dataset (str): 'Jorstad' or 'LakeDFC' or 'LakeVIS'
    Returns:
        np.ndarray: Cell type data, padded to 456 regions if omit_subcortical=False
    """
    if parcellation != 'S456':
        print("Warning: Cell type data only available for S400/S456 parcellation")
    
    cell_types_df = pd.read_csv(f'./data/enigma/schaef400_{ref_dataset}_cell_types.csv', index_col=0)
    cell_types = np.array(cell_types_df)
    
    if not omit_subcortical:
        print("Warning: Cell type data only available for cortical regions. Padding array with zeros for subcortical regions (400->456)")
        n_subcort = 56  # Number of subcortical regions
        padded = np.zeros((456, cell_types.shape[1]))
        padded[:400] = cell_types
        return padded
        
    return cell_types

QSIRECON_SC_ROOT = '/scratch/asr655/neuroinformatics/GeneEx2Conn_data/HCP1200/HCP1200_DTI/npy_qsirecon'


QSIRECON_SC_METRICS = {'SC_QSI': 'sift_radius2_count',                 # SIFT2 streamline count (default)
                       'SC_QSI_INVVOL': 'sift_invnodevol_radius2_count',  # same, / node volume (Conn2Conn default)
                       'SC_QSI_INVVOL_MEDLOG': 'sift_invnodevol_radius2_count_medlog'}  # log1p(w / median w) per subject


def qsirecon_sc_dir(parcellation, measure='SC_QSI'):
    """Directory of the QSIRecon SC files for measure 'SC_QSI', 'SC_QSI_INVVOL' or 'SC_QSI_<metric>'."""
    metric = QSIRECON_SC_METRICS.get(measure, measure[len('SC_QSI_'):])
    return f'{QSIRECON_SC_ROOT}/{parcellation}/{metric}'


def load_connectome(parcellation='S456', omit_subcortical=False, dataset='UKBB', measure='FC', spectral=None, hemisphere='both', include_labels=False, diag=0, binarize=False):
    """
    Load and process connectome data with optional spectral decomposition.
    
    Args:
        parcellation (str): Brain parcellation ('S100', 'S156', 'S456'). Default: 'S456'
        dataset (str): Dataset to load ('UKBB', 'HCP', 'BHA2'). Default: 'UKBB'
        omit_subcortical (bool): Exclude subcortical regions. Default: True
        measure (str): Connectivity type ('FC', 'SC'). Default: 'FC'
        spectral (str): Decomposition type ('L', 'A', None). Default: None
    
    Returns:
        np.ndarray: Processed connectome data
    """
    if dataset == 'UKBB':
        if parcellation not in ['S156', 'S456']:
            raise ValueError("UKBB only supports S156/S456 parcellation")
        region_labels = [row['label_7network'] if pd.notna(row['label_7network']) else row['label'] for _, row in pd.read_csv(f'./data/atlases/atlas-4{parcellation}Parcels_dseg_reformatted.csv').iterrows()]
        if measure == 'SC':
            print("Warning: SC measure not available for UKBB dataset, returning HCP S456 SC")
            matrix = np.log1p(loadmat(f'./data/HCP1200/4{parcellation}_DTI_count.mat')['connectivity'])
            matrix = matrix / matrix.max()
        elif measure=='FC_EXP_DECAY':
            matrix = np.array(pd.read_csv(f'./data/UKBB/UKBB_{parcellation}_FC_exp_decay.csv', header=None))
        elif measure == 'FC_EXP_RES':
            matrix = np.array(pd.read_csv(f'./data/UKBB/UKBB_{parcellation}_FC_exp_decay_residual.csv', header=None))
        elif measure == 'FC_FOCAL_DECAY':
            matrix = np.array(pd.read_csv(f'./data/UKBB/UKBB_{parcellation}_FC_focal_exp_decay.csv', header=None))
        elif measure == 'FC_FOCAL_RES':
            matrix = np.array(pd.read_csv(f'./data/UKBB/UKBB_{parcellation}_FC_focal_exp_decay_residual.csv', header=None))
        else: # default mean FC
            matrix = np.array(pd.read_csv(f'./data/UKBB/UKBB_{parcellation}_FC_mu.csv'))
    elif dataset == 'HCP':
        if parcellation == 'S100':
            region_labels = [label.replace('L', 'LH_', 1) if label.startswith('L') else label.replace('R', 'RH_', 1) if label.startswith('R') else label for label in pd.read_csv('./data/enigma/schaef114_regions.txt', header=None).values.flatten().tolist()]
            if measure == 'FC':
                matrix, _ = load_fc_as_one(parcellation='schaefer_100')
                matrix = (matrix - matrix.min()) / (matrix.max() - matrix.min()) # a few values are slightly negative and some above 1 so scale into [0,1] range
            elif measure == 'SC':
                matrix, _ = load_sc_as_one(parcellation='schaefer_100')
                matrix[matrix < 0] = 0 # a handful of values are slightly negative so set to 0
                matrix = matrix / matrix.max()
        elif parcellation in ['S156', 'S456']:
            region_labels = [row['label_7network'] if pd.notna(row['label_7network']) else row['label'] for _, row in pd.read_csv(f'./data/atlases/atlas-4{parcellation}Parcels_dseg_reformatted.csv').iterrows()]
            if measure == 'FC':
                matrix = np.loadtxt(f'./data/HCP1200/HCP1200_{parcellation}_FC_mu.csv', delimiter=',')
            elif measure=='FC_EXP_DECAY':
                matrix = np.array(pd.read_csv(f'./data/HCP1200/HCP1200_{parcellation}_FC_exp_decay.csv', header=None))
            elif measure == 'FC_EXP_RES':
                matrix = np.array(pd.read_csv(f'./data/HCP1200/HCP1200_{parcellation}_FC_exp_decay_residual.csv', header=None))
            elif measure == 'FC_FOCAL_DECAY':
                matrix = np.array(pd.read_csv(f'./data/HCP1200/HCP1200_{parcellation}_FC_focal_exp_decay.csv', header=None))
            elif measure == 'FC_FOCAL_RES':
                matrix = np.array(pd.read_csv(f'./data/HCP1200/HCP1200_{parcellation}_FC_focal_exp_decay_residual.csv', header=None))
            elif measure == 'SC':
                matrix = np.log1p(loadmat(f'./data/HCP1200/4{parcellation}_DTI_count.mat')['connectivity'])
                matrix = matrix / matrix.max()
            elif measure.startswith('SC_QSI'):
                # QSIRecon population mean of per-subject log1p(<metric>) (data/build_hcp_sc_qsirecon.py), scaled to [0, 1].
                # 'SC_QSI' = sift_radius2_count, 'SC_QSI_INVVOL' = sift_invnodevol_radius2_count (volume-normalized;
                # strongly skewed after log1p), 'SC_QSI_<metric>' = any other QSIRecon metric.
                matrix = np.load(f'{qsirecon_sc_dir(parcellation, measure)}/population_mean.npy')
                matrix = matrix / matrix.max()
        else:
            raise ValueError("HCP only supports S100/S156/S400/S456 parcellation")
    elif dataset == 'BHA2':
        if 'iPA' not in parcellation:
            raise ValueError("BHA2 only supports iPA parcellations")
        BHA2_path = './data/BHA2/'
        matrix = np.array(pd.read_csv(os.path.join(BHA2_path, parcellation, 'fc/fc_mean.csv'), header=None))
        return matrix
        
    # Add diagonal as 1 if specified (diagonal is ignored in edge-wise reconstruction)
    if diag == 1:
        #matrix = matrix + np.eye(matrix.shape[0])
        np.fill_diagonal(matrix, 1)
    elif diag == 0:
        np.fill_diagonal(matrix, 0)

    if binarize:
        threshold = 0.01 if measure == 'SC' else 0.3 # 0.3 is an empirical hyperparameter for FC 
        matrix = (matrix >= threshold).astype(int)
        print(f'Number of 1s: {np.sum(matrix)}, Number of 0s: {np.sum(matrix==0)}, Class balance (1s): {np.mean(matrix):.3f}')

    # Remove subcortical if specified
    if omit_subcortical:
        n = (matrix.shape[0] // 100) * 100
        matrix = matrix[:n, :n]
        region_labels = region_labels[:n]

    # Subset based on hemisphere
    lh_indices, rh_indices = [i for i, label in enumerate(region_labels) if 'LH' in label], [i for i, label in enumerate(region_labels) if 'RH' in label]
    lh_labels, rh_labels = [region_labels[i] for i in lh_indices], [region_labels[i] for i in rh_indices]
    if hemisphere == 'left':
        matrix = matrix[lh_indices, :][:, lh_indices]
        region_labels = lh_labels
    elif hemisphere == 'right':
        matrix = matrix[rh_indices, :][:, rh_indices]
        region_labels = rh_labels
    
    # Apply appropriate spectral decomposition
    if spectral == 'L':
        L = laplacian(matrix, normed=True)
        _, eigenvectors = eig(L)
        k = int(L.shape[1]) - 1
        return eigenvectors[:, 1:k+1]  # Skip first eigenvector (zero eigenvalue) 
    elif spectral == 'A':
        _, eigenvectors = eig(matrix)
        k = int(matrix.shape[1])
        return eigenvectors[:, :k]
    
    if include_labels:
        return matrix, region_labels, lh_indices, rh_indices
    
    return matrix

def load_coords(parcellation='S456', omit_subcortical=True, hemisphere='both'):
    """
    Get MNI coordinates for brain regions in specified parcellation.

    Args:
        parcellation (str): Parcellation scheme ('S100' or 'S400'). Default: 'S100'
        omit_subcortical (bool): Exclude subcortical regions. Default: True
        hemisphere (str): 'both', 'left', or 'right'. Default: 'both'
    """
    if parcellation == 'S100':
        region_labels = [label.replace('L', 'LH_', 1) if label.startswith('L') else label.replace('R', 'RH_', 1) if label.startswith('R') else label for label in pd.read_csv('./data/enigma/schaef114_regions.txt', header=None).values.flatten().tolist()]
        hcp_schaef = pd.read_csv(absolute_data_path + '/atlas_info/schaef114.csv')
        coordinates = hcp_schaef[['mni_x', 'mni_y', 'mni_z']].values
    elif parcellation == 'S456':
        region_labels = [row['label_7network'] if pd.notna(row['label_7network']) else row['label'] for _, row in pd.read_csv('./data/atlases/atlas-4S456Parcels_dseg_reformatted.csv').iterrows()]
        UKBB_S456_atlas_info = pd.read_csv('./data/atlases/atlas-4S456Parcels_dseg_reformatted.csv')
        mni_coords = [[x, y, z] for x, y, z in zip(UKBB_S456_atlas_info['mni_x'], 
                                              UKBB_S456_atlas_info['mni_y'],
                                              UKBB_S456_atlas_info['mni_z'])]
        coordinates = np.array(mni_coords)
    elif 'iPA' in parcellation:
        BHA2_path = './data/BHA2/'
        atlas_info = pd.read_csv(os.path.join(BHA2_path, parcellation, f'{parcellation}.csv'))
        coordinates = atlas_info[['X_MNI', 'Y_MNI', 'Z_MNI']].values
        return np.array(coordinates)
    
    if omit_subcortical:
        n = (coordinates.shape[0] // 100) * 100 # retain only cortical regions by rounding down to nearest hundred
        coordinates = coordinates[:n, :]
        region_labels = region_labels[:n]

    lh_indices, rh_indices = [i for i, label in enumerate(region_labels) if 'LH' in label], [i for i, label in enumerate(region_labels) if 'RH' in label]
    if hemisphere == 'left':
        coordinates = coordinates[lh_indices, :]
    elif hemisphere == 'right':
        coordinates = coordinates[rh_indices, :]
    
    return coordinates

def load_network_labels(parcellation='S456', omit_subcortical=False, dataset='UKBB', hemisphere='both'):
    """
    Load network labels for a given parcellation and dataset.

    Args:
        parcellation (str): Parcellation scheme ('S100' or 'S400'). Default: 'S100'
        omit_subcortical (bool): Exclude subcortical regions. Default: False
        dataset (str): Dataset to load ('HCP', 'UKBB'). Default: 'HCP'
        hemisphere (str): Brain hemisphere ('both', 'left', 'right'). Default: 'both'
    """
    if parcellation == 'S100': 
        schaef156_atlas_info = pd.read_csv('./data/atlases/atlas-4S156Parcels_dseg_reformatted.csv')       
        schaef156_atlas_info.loc[schaef156_atlas_info['atlas_name'] == 'Cerebellum', 'network_label'] = 'Cerebellum'
        schaef156_atlas_info.loc[(schaef156_atlas_info['network_label'].isna()) & 
                                (schaef156_atlas_info['atlas_name'] != 'Cerebellum'), 'network_label'] = 'Subcortical'

        if omit_subcortical:
            schaef156_atlas_info = schaef156_atlas_info.iloc[:100]
        elif dataset == 'HCP' and parcellation == 'S100':
            schaef156_atlas_info = schaef156_atlas_info.iloc[:114]
        elif dataset == 'UKBB' and parcellation == 'S156':
            schaef156_atlas_info = schaef156_atlas_info.iloc[:156]
        
        labels = schaef156_atlas_info['label'].tolist()
        network_labels = schaef156_atlas_info['network_label'].values

    elif parcellation == 'S456':
        schaef456_atlas_info = pd.read_csv('./data/atlases/atlas-4S456Parcels_dseg_reformatted.csv')
        schaef456_atlas_info.loc[schaef456_atlas_info['atlas_name'] == 'Cerebellum', 'network_label'] = 'Cerebellum'
        schaef456_atlas_info.loc[(schaef456_atlas_info['network_label'].isna()) & 
                                (schaef456_atlas_info['atlas_name'] != 'Cerebellum'), 'network_label'] = 'Subcortical'
        
        if omit_subcortical:
            schaef456_atlas_info = schaef456_atlas_info.iloc[:400]
        else:
            schaef456_atlas_info = schaef456_atlas_info.iloc[:456]
        
        labels = schaef456_atlas_info['label'].tolist()
        network_labels = schaef456_atlas_info['network_label'].values
    elif 'iPA' in parcellation:
        BHA2_path = './data/BHA2/'
        atlas_info = pd.read_csv(os.path.join(BHA2_path, parcellation, f'{parcellation}.csv'))
        labels = atlas_info['ROI_number'].tolist()
        network_labels = atlas_info['VOL'].values
        return labels, network_labels

    # Add hemisphere prefix to labels
    labels = [label.replace('L', 'LH_', 1) if label.startswith('L') else label.replace('R', 'RH_', 1) if label.startswith('R') else label for label in labels]

    # Subset based on hemisphere
    lh_indices = [i for i, label in enumerate(labels) if 'LH' in label]
    rh_indices = [i for i, label in enumerate(labels) if 'RH' in label]
    
    if hemisphere == 'left':
        labels = [labels[i] for i in lh_indices]
        network_labels = network_labels[lh_indices]
    elif hemisphere == 'right':
        labels = [labels[i] for i in rh_indices]
        network_labels = network_labels[rh_indices]

    return labels, network_labels


def load_lobe_labels(parcellation='S456', omit_subcortical=False):
    """
    Load lobe labels for a given parcellation and dataset.

    Args:
        parcellation (str): Parcellation scheme ('S100' or 'S400'). Default: 'S100'
        omit_subcortical (bool): Exclude subcortical regions. Default: False
        dataset (str): Dataset to load ('HCP', 'UKBB'). Default: 'HCP'
        hemisphere (str): Brain hemisphere ('both', 'left', 'right'). Default: 'both'

    Lobes determined based on MNI coordinates of https://pmc.ncbi.nlm.nih.gov/articles/PMC5928390/#s6
    """
    try:
        schaef456_atlas_info = pd.read_csv('./data/atlases/atlas-4S456Parcels_dseg_reformatted.csv')
       
        if omit_subcortical:
            schaef456_atlas_info = schaef456_atlas_info.iloc[:400]
        else:
            schaef456_atlas_info = schaef456_atlas_info.iloc[:456]
        
        labels = schaef456_atlas_info['label'].tolist()
        lobe_labels = schaef456_atlas_info['lobe'].values
    except KeyError:
        raise ValueError("No lobe labels found in atlas file")

    return lobe_labels