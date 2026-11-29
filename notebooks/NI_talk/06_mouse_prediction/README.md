# Mouse prediction, FC and SC (Ch6)

Main effects within mouse before any cross-species work: 10-fold random and spatial CV of exponential decay, CGE, bilinear low-rank and SMT, for FC (awake Gozzi rs-fMRI, 77 right-hemisphere ROIs with ISH) and SC (Oh 2014, 213 regions). Data live in `/scratch/asr655/neuroinformatics/GeneEx2Conn_data/mouse/` (see its README). Status and decisions: [../NI_seminar.md](../NI_seminar.md) §6.

Data build (repo root, main_env; CPU; done once):
1. `bash notebooks/NI_talk/06_mouse_prediction/scripts/fetch_mouse_data.sh`: raw downloads (Zenodo, Oh supplements, Allen, NCBI, MGI, Hansen v1.0)
2. `python .../scripts/inspect_raw.py` → `tables/raw_inventory.md`
3. `python .../scripts/build_gene_tables.py` → `mouse/refgenome/`, `mouse/homology/`
4. `python .../scripts/build_region_tables.py` → `mouse/atlas/`, `mouse/connectome/`, `mouse/transcriptome/`
5. `sbatch .../scripts/pull_mouse_ish.sbatch` → `cache/ish_unionize/` (ISH at the Gozzi FC ROIs, ~1 h, resumable)

EDA (cache-only figures):
6. `python .../scripts/prep_eda.py` (Oh 213: SC, ISH, CGE forms, fits) → `cache/mouse_matrices.npz`, `mouse_edges.npz`, `fits_*.npz`, `tables/mouse_decay_params.csv`
7. `python .../scripts/prep_fc.py` (FC, 77-ROI ISH, shared regions) → `cache/mouse_fc.npz`, `tables/fc_*.csv`
8. `python .../scripts/plot_ch6.py` → `figures/ch6_1_transcriptome`, `ch6_2_cge`, `ch6_3_fc`, `ch6_4_sc`, `ch6_5_shared`

`mouse_data.py` is the data layer (also used by Ch7); `mouse_plot.py` holds the shared mouse plotting helpers.
