# SC prediction (Ch5)

Does the SMT result on FC replicate for SC? Status, results and decisions: [../NI_seminar.md](../NI_seminar.md) §5.
Main SC target: `SC_QSI_INVVOL` (QSIRecon population mean, SIFT2 count / node volume; D5.4).

Data (once, CPU): `python data/build_hcp_sc_qsirecon.py --metric sift_radius2_count | sift_invnodevol_radius2_count`
(or `NI_talk/_shared/build_data_catalog.sbatch`). Repo code: `data/sc_transforms.py`, `models/losses.py`.

Run order (repo root, main_env):
1. `scripts/build_sc_reps.py` (~4 min; the only figure-input step that imports the repo): SC representations, existence
   masks and stats for `SC`, `SC_QSI`, `SC_QSI_INVVOL` → `cache/sc_reps_S456.npz`, `tables/sc_basic_stats.csv`, `tables/sc_reps_stats.csv`
2. Fits (Torch GPU, SLURM): `scripts/sc_pilot.sbatch` (PHASE / TARGET from `scripts/sc_pilot_grid.tsv`; config `sc_pilot.yml`)
   and bilinear low-rank via `sim/sbatch/submit_sim.py scripts/sc_bench_lowrank.yml` → `cache/pilot/[<target>/]*.npz`
3. Figures (cache only, ~70 s for all 12):
   - `scripts/plot_sc_reps.py` → `figures/reps/ch5_sc_reps_{dsi,qsi,qsi_invvol}.png`
   - `scripts/sc_pilot_report.py` → `figures/benches/ch5_bench_<tag>.png`, `figures/qualitative/ch5_qual_<tag>_{random,spatial}.png`, `figures/qualitative/ch5_smt_forms_{random,spatial}.png`, `tables/sc_pilot_metrics_<tag>.csv`
