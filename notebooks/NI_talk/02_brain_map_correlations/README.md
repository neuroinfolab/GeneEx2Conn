# Multimodal brain map correlations (Ch2)

Edgewise Spearman correlation of our HCP-YA SC (log SC) and FC with CGE (ours, AHBA) and Hansen 2023's receptor, laminar, metabolic and MEG matrices (S400). Hansen's own SC/FC/CGE are kept as a check. Status and decisions: [../NI_seminar.md](../NI_seminar.md) §2. Hansen data: `data/hansen_many_networks/` (git-ignored, provenance README there).

Run from the repo root in main_env (CPU):
1. `python notebooks/NI_talk/02_brain_map_correlations/scripts/build_cache.py [--cge pca|zscore|raw]`: aligned matrices (CGE default = PCA, the `cge` model's input) → `cache/modalities_S400.{npz,json}` (asserts Hansen label order = S456 rows 0–399; ~3 min, mostly the AHBA load)
2. `python notebooks/NI_talk/02_brain_map_correlations/scripts/correlate.py`: → `tables/corr_grid.csv`, `tables/crosscheck_ours_vs_hansen.csv`
3. `python notebooks/NI_talk/02_brain_map_correlations/scripts/plot_ch2.py [--networks] [--svg]`: → `figures/ch2_modalities`, `ch2_corr_grid` (rows FC, SC), `ch2_corr_grid_check`, `ch2_scatter` (Hansen Fig 1d style; reads cache/tables only)
