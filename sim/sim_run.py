import sys
import os
import argparse
import json
from env.imports import *
from sim.sim import Simulation
import multiprocessing as mp

relative_root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
absolute_root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))  # repo root, derived from this file's location
sys.path.append(absolute_root_path)


def single_sim_run(
    feature_type='transcriptome',
    train_shared_regions=False,
    test_shared_regions=False,
    omit_subcortical=False,
    dataset='UKBB',
    parcellation='S456',
    hemisphere='both',
    connectome_target='FC',
    impute_strategy=None,
    sort_genes=None,
    gene_list='0.2',
    cv_type='random',
    resolution=1.0,
    random_seed=42,
    search_method=('random', 'mse', 5),
    track_wandb=False,
    skip_cv=False,
    model_type='dynamic_mlp',
    use_gpu=True, 
    null_model='none',
    save_model=None,
    use_folds=[0, 1, 2, 3],
    model_overrides=None,
    wandb_tags=None,
    save_preds=None,
    init_seed=None,
    gene_norm=None,
    sweep_config=None,
    split_from_true=False
):
    """
    Runs a single simulation for a given feature type and model configuration.

    Running options: 
    - Jupyter notebook: 
        Start HPC job with GPU, activate environment, run single_sim_run(params) (no wandb tracking available)
    - Command line: 
        Start gpu node in Greene terminal, ssh into GPU node, activate singularity environment with -nv support and -ssl certs, run python -m sim.sim_run example_config.yml
    - SBATCH job: 
        Setup SBATCH job in sim/experiment_configs/example_sbatch_config.yml
        Run sbatch run_sim.sh from root
    
    Parameters:
    ----------
    feature_type : list of dict
        List of feature dictionaries specifying the features to use.
        Each dict maps feature name to parameters (or None if no parameters).
        E.g. [{'transcriptome': None}, {'euclidean': None}]
    
    train_shared_regions : bool, optional
        Whether to train on shared regions between train and test sets. Default: False
    
    test_shared_regions : bool, optional
        Whether to test on shared regions. Default: False
    
    omit_subcortical : bool, optional
        Whether to omit subcortical regions. Default: False
    
    dataset : str, optional
        Dataset to use. Options: 'UKBB', 'HCP', 'BHA2'. Default: 'UKBB'
    
    parcellation : str, optional
        Parcellation scheme to use. Default: 'S456'
    
    hemisphere : str, optional
        Which hemisphere to use. Options: 'left', 'right', 'both'. Default: 'both'
    
    connectome_target : str, optional
        Target connectome type to predict. Options: 'FC' (functional) or 'SC' (structural).
        Default: 'FC'

    impute_strategy : str, optional
        Imputation strategy to use. Default: None. Options: None, 'mirror', 'interpolate', 'mirror_interpolate'

    sort_genes : str, optional
        Sort genes based on reference genome order 'refgenome', or by mean expression across brain 'expression', or alphabetically (None). Default: 'expression'
    
    gene_list : str, optional
        Gene list identifier to use. Default: '0.2'
    
    cv_type : str
        Type of cross-validation to use. Options: 'random', 'community', 'schaefer', 'spatial'
    
    resolution : float, optional
        Resolution parameter for community detection. Default: 1.0
    
    random_seed : int, optional
        Random seed for reproducibility. Default: 42
    
    search_method : tuple, optional
        Hyperparameter search configuration as (method, metric, n_iter).
        method: 'random', 'grid', 'bayes', 'wandb'
        metric: 'mse', 'pearson', 'r2'
        n_iter: number of search iterations
        Default: ('random', 'mse', 5)
    
    track_wandb : bool, optional
        Whether to log metrics to Weights & Biases. Default: False
    
    skip_cv : bool, optional
        Whether to skip cross-validation. Default: False
    
    model_type : str
        Type of model to use. Options: 'linear', 'ridge', 'pls', 'xgboost', 'dynamic_mlp',
        'random_forest', 'bilinear_lowrank', 'bilinear_SCM', 'shared_mlp_encoder',
        'shared_linear_encoder', 'shared_transformer'
    
    use_gpu : bool
        Whether to use GPU acceleration where available

    null_model : str
        Whether to generate a spatial null model of the transcriptome
        Options: 'none', 'random', 'spatial'
    
    save_model : str, optional
        Name of model to save. Saves to models/saved_models/<name>.pt, or to <name> itself if it ends in .pt. Default: None

    model_overrides : dict, optional
        Hyperparameters applied on top of the best/sweep config (e.g. {'nhead': 1, 'num_layers': 1}). Default: None

    wandb_tags : list of str, optional
        Extra W&B tags for the final_eval run. Default: None

    sweep_config : str, optional
        Path of a sweep yml used instead of models/configs/<model_type>_sweep_config.yml. Default: None
    split_from_true : bool, optional
        Null runs use the true-expression run's train / test regions (mapped by region identity). Default: False

    save_preds : str, optional
        npz path for each fold's train/test predictions, targets and region pairs; '{fold}', '{seed}' and '{cv}'
        are filled in. Default: None

    init_seed : int, optional
        Seed for model initialisation and training order only (the split keeps random_seed): seed replicates on a
        fixed split. Default: None (random_seed governs everything)
    """
    
    start_time = time.time()
    
    sim = Simulation(
                    feature_type=feature_type,
                    train_shared_regions=train_shared_regions,
                    test_shared_regions=test_shared_regions,
                    omit_subcortical=omit_subcortical,
                    dataset=dataset,
                    parcellation=parcellation,
                    hemisphere=hemisphere,
                    connectome_target=connectome_target,
                    impute_strategy=impute_strategy,
                    sort_genes=sort_genes,
                    gene_list=gene_list,
                    cv_type=cv_type,
                    resolution=resolution,
                    random_seed=random_seed,
                    model_type=model_type,
                    gpu_acceleration=use_gpu,
                    skip_cv=skip_cv,
                    null_model=null_model,
                    save_model=save_model,
                    model_overrides=model_overrides,
                    wandb_tags=wandb_tags,
                    save_preds=save_preds,
                    init_seed=init_seed,
                    gene_norm=gene_norm,
                    sweep_config=sweep_config,
                    split_from_true=split_from_true
                )
    
    if search_method[0] == 'wandb':
        sim.run_sim_torch(search_method, track_wandb, use_folds)
    else:
        sim.run_sim(search_method, track_wandb)
    
    elapsed_time = time.time() - start_time
    print(f'Simulation completed in {elapsed_time:.2f} seconds ({elapsed_time/60:.2f} minutes)')
    return

def load_config(config_path):
    config_path = os.path.join(absolute_root_path, 'sim/experiment_configs', config_path)
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

if __name__ == "__main__":
    
    mp.set_start_method("fork", force=True)

    parser = argparse.ArgumentParser(description='Run simulation with config file and optional overrides')
    parser.add_argument('config', help='Path to config file')
    parser.add_argument('--model_type', help='Override model type from config')
    parser.add_argument('--skip_cv', type=lambda v: str(v).lower() in ('1', 'true', 'yes'),
                        help='Override skip_cv from config (true / false; type=bool would read "false" as True)')
    parser.add_argument('--n_cvs', type=int, help='Override number of CVs from config')
    parser.add_argument('--feature_type', nargs='+', help='Override feature type from config. Options: transcriptome, euclidean')
    parser.add_argument('--random_seed', type=int, help='Override random seed from config')
    parser.add_argument('--null_model', help='Override null model type from config')
    parser.add_argument('--use_folds', nargs='+', type=int, help='Override use folds from config')
    parser.add_argument('--sort_genes', help='Override sort genes from config')
    parser.add_argument('--connectome_target', help='Override connectome target from config')
    parser.add_argument('--dataset', help='Override dataset from config (HCP, UKBB, ...)')
    parser.add_argument('--init_seed', type=int, help='Seed for model init + training order only (split keeps random_seed)')
    parser.add_argument('--save_model', help='Override save_model from config (name, or a path ending in .pt)')
    parser.add_argument('--cv_type', help='Override cv_type from config (random, spatial, ...)')
    parser.add_argument('--model_overrides', help='JSON dict merged over the config model_overrides, e.g. \'{"sc_loss": "mse"}\'')
    parser.add_argument('--wandb_tags', nargs='+', help='Extra W&B tags, appended to the config wandb_tags')
    parser.add_argument('--save_preds', help="Override save_preds from config (npz path; {fold}, {seed}, {cv} filled in)")
    parser.add_argument('--gene_norm', help="Per-gene renormalisation across parcels: srs | zscore (default: none)")
    parser.add_argument('--sweep_config', help='Sweep yml (path) replacing models/configs/<model_type>_sweep_config.yml')
    parser.add_argument('--split_from_true', action='store_true', help='null runs: use the true-expression train / test regions')

    args = parser.parse_args()

    config = load_config(args.config)
    
    # Override config values if command line arguments are provided
    if args.model_type:
        config['model_type'] = args.model_type
    if args.skip_cv is not None:
        config['skip_cv'] = args.skip_cv
    if args.n_cvs is not None: # Update the search_method tuple with new n_cvs value
        search_method = config.get('search_method', ('wandb', 'mse', 5))
        config['search_method'] = (search_method[0], search_method[1], args.n_cvs)
    if args.feature_type: # Split feature types and convert to list of dicts
        config['feature_type'] = [{ft: None} for ft in args.feature_type]
    if args.random_seed is not None:
        config['random_seed'] = args.random_seed
    if args.null_model:
        config['null_model'] = args.null_model
    if args.use_folds:
        config['use_folds'] = args.use_folds
    if args.sort_genes:
        config['sort_genes'] = args.sort_genes
    if args.connectome_target:
        config['connectome_target'] = args.connectome_target
    if args.dataset:
        config['dataset'] = args.dataset
    if args.init_seed is not None:
        config['init_seed'] = args.init_seed
    if args.save_model:
        config['save_model'] = args.save_model
    if args.cv_type:
        config['cv_type'] = args.cv_type
    if args.model_overrides:
        config['model_overrides'] = {**(config.get('model_overrides') or {}), **json.loads(args.model_overrides)}
    if args.wandb_tags:
        config['wandb_tags'] = list(config.get('wandb_tags') or []) + args.wandb_tags
    if args.save_preds:
        config['save_preds'] = args.save_preds
    if args.gene_norm:
        config['gene_norm'] = None if args.gene_norm == 'none' else args.gene_norm
    if args.sweep_config:
        config['sweep_config'] = args.sweep_config
    if args.split_from_true:
        config['split_from_true'] = True

    print(f"Running simulation with config: {args.config}")
    print(f"Model type: {config['model_type']}")
    print(f"Skip CV: {config['skip_cv']}")
    print(f"Search method: {config['search_method']}")
    print(f"Feature type: {config['feature_type']}")
    print(f"Random seed: {config['random_seed']}")
    print(f"Null model: {config['null_model']}")
    print(f"Use folds: {config['use_folds']}")
    print(f"Sort genes: {config['sort_genes']}")
    print(torch.cuda.is_available())
    print(os.environ.get("CUDA_VISIBLE_DEVICES"))
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)} - Memory Allocated: {torch.cuda.memory_allocated(i)/1024**3:.2f} GB")

    results = single_sim_run(**config)