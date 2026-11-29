# SMT connection-level embeddings: H1 (what can't we explain) and H2 (does the target reshape representations)

Chapter 4 of the NI talk. Plan, decisions (D4.x) and results: [../NI_seminar.md](../NI_seminar.md) §4 (phase 2: §4c).

HCP; FC and SC (`SC_QSI_INVVOL_MEDLOG`); two representative splits (NeurIPS UKBB folds near the across-fold mean):
`r42f0` = random seed 42 fold 0, `s42f3` = spatial seed 42 fold 3. Per (target, split): SMT and bilinear low-rank,
true and spin-null, each tuned on the split's validation fold with fixed embedding dims (SMT encoder output 5 → 615
per region; bilinear rank 10). Tags are `<FC|SC>_<split>`.

Look here first:
- `figures/h1_unexplained/smt/` (**SMT story, H1**; index + headline numbers in its `README.md`): `pooled/` = 10 seeds,
  one error per edge (headline); `seed42/` = seed 42 alone; each holds the sections below. Seed-42 description follows
  (Sydnor S-A axis; cortex-cortex edges; pooled 4 folds of seed 42,
  every region held out once; strength is the one control (variance scales with strength); distance gets its own analysis):
  - `1_error_vs_variability/ch4_h1_variability_<T>_<spatial|random>.png`: error map → variability map (spin) → Regions
    (400 parcels; linear fit + decile means; also beyond regional strength) → Connections (error vs variability, raw and
    beyond strength; fits through the edges + decile means). One row; the animation spans below. FC spatial is copied to
    `../slides/what_types_of_edges_can_t_we_predict/`.
  - `2_error_vs_sa_axis/ch4_h1_sa_<T>_<kind>.png`: S-A map + edge types (S–S / S–A / A–A terciles; SMT vs spin-null SMT, raw
    and beyond strength, spin-tested); S-A × S-A grids of variability and error, raw and beyond strength.
    `ch4_h1_sa_edge_types_<T>.png`: edge types for both splits, terciles and quintiles.
  - `3_error_vs_heritability/` (FC only): `ch4_h1_heritability_overview_FC.png` (400 x 400 matrices by Yeo network: mean FC,
    variability, variability beyond strength, SMT error spatial / random; r_TR, A, C, E, measurement error) and
    `ch4_h1_heritability_FC_<kind>.png` (error map → heritability map (spin) → Regions → Connections: error vs edge A raw /
    beyond strength / beyond strength + variability). Heritability: Raghav et al. 2026 ACEE / ADEE on day-level FC
    (Conn2Conn `session{1,2}` = test-retest oracle; HCP twins from HCP1200_RESTRICTED: 136 MZ / 75 DZ pairs, 1,018
    subjects with both days); edges without a decomposition (not applicable / epistatic, 40%) left out.
    `heritability_stats.py` (sbatch `STEP=herit`, ~5 min) → `cache/heritability/`; `h1_heritability.py` draws
    (`--maps-only` → `render_brain.sh --maps h1_h2_FC_cortex` → draw, ~15 s).
    `supplementary/ch4_h1_heritability_vs_variability_FC.png`: A vs variability / beyond strength / r_TR / strength.
  - `supplementary/ch4_h1_<fig>_<T>.png`: `sa_profile` (error by edge S-A position, short / long span), `regional` (spin
    scatters with fits), `slopes` (error per feature decile; variability slope vs spin null), `commonality`, `features`.
  - `--views full` (opt-in) adds `_full` files (+ subcortex / cerebellum). Earlier layouts (cortex/, full/, g1/, single
    split): `smt/superseded/2026-11-24/`; older drafts `superseded/smt_v3/`.
  Two stages: `h1_story_stats.py` (sbatch `STEP=story`; `ARGS="--only sa fits"` refreshes the S-A analyses and fit lines in
  existing bundles, ~4 min for 8 bundles) → `cache/h1/<T>_<kind>_seed_<V>/*.csv`; `h1_story.py` only draws (login, ~40 s
  for all FC + SC figures; knobs at the top). Brains: `h1_story.py --maps-only` → `render_brain.sh --maps ...` (house render
  `cortex_inflated` = yabplot Schaefer-400, inflated, sharp parcels, left lateral + medial; ~10 s per map) → `h1_story.py`.
  S-A axis: Sydnor 2021 via neuromaps (`cache/sa_axis/`, Schaefer-400 parcel means, ranked; stats keep `--sa-axis g1`).
  Spin tests: the 1,000 best-ranked rotations of `data/enigma/10000_null_spins.csv` (same ordering as the spin-null models).
  Colours: variability `GnBu`, error `Reds`, S-A yellow→purple, strength orange.
- `figures/h1_unexplained/<V>/`: `ch4_h1_main_<T>_<V>.png` (tiers 1–2 + null gain), `ch4_h1_stats_<T>_<V>.png`
  (tiers 3–4), `ch4_h1_where_<TAG>_<V>.png` (network pairs, regions, spin test). Pre-views outputs: `superseded/`.
- `figures/h2_embeddings/`: `umap/`, `phate/` (`ch4_h2_<method>_<TAG>_<all|cortex>.png`), `ch4_h2_knn_readout_<TAG>.png`.
- `figures/h2_joint/`: `ch4_h2_joint_<split>.png` (FC- vs SC-trained models, one embedding), `ch4_h2_divergence_<split>.png`.
- `figures/intro_fc/` (`intro_fc.py`): intro-slide animations (rest BOLD → sliding-window FC, Schaefer and S-A ROI sets;
  HCP-YA subjects flowing into the population FC; top-20% variable edges on matrix + glass brain) and static UKBB vs HCP-YA
  population FC; slide copies and layout notes in `../slides/intrinsic_fc_as_a_canonical_view_of_the_human_brain/`.
- `figures/viewer/ch4_variability_waves_<T>.html` (`variability_waves.py`): population waves viewer (matrix + glass brain).
- `figures/viewer/ch4_edge_viewer.html`: interactive (target × split, method, regions, colour, filters).
- `tables/`: `h1_*_<TAG>_<V>`, `h2_*`, `ch4_knn_readout_<TAG>.csv`, `ch4_region_axes_<TAG>.csv`.

Pipeline (each layer cached; resources in the `ch4.sbatch` header). From the repo root, `S=notebooks/NI_talk/04_connection_embeddings/scripts`:
1. Models: `python3 $S/runs.py list` (status; 0-23 the representative-split models, 24-47 SMT true + spin null on the
   other three folds of each seed-42 split for the full-seed H1); `sbatch --export=ALL,STEP=train --array=<i> ... $S/ch4.sbatch`
   → `cache/models/<FC|SC>/<smt|blr>_<true|null>_<split>.pt` + `_preds.npz`. Configs: `models.yml`, `sweep_smt_fc.yml`,
   `sweep_smt_sc.yml`, `sweep_blr.yml`.
2. `STEP=edges TAG=<TAG>` (GPU): `edge_features.py` → `cache/edges/<TAG>.npz` (all four models' predictions and region
   embeddings, true-SMT edge IG).
3. `STEP=spaces TAG` (CPU): `edge_spaces.py` → kNN readout + `cache/embed/` (UMAP, PHATE; all and cortex).
4. `STEP=attrs TAG` (CPU): `edge_attributes.py` → `cache/edge_attrs_<TAG>.npz` (distance, decay, hierarchy, population
   variability, SC consensus).
4b. Full seed: `STEP=fold --array=0-11` (GPU, after the 24-47 trainings): `edge_features.py --preds-only` (SMT
   predictions only) + `edge_attributes.py` per fold tag (`runs.py foldtag`).
4c. `STEP=story` (CPU): `h1_story_stats.py` → `cache/h1/` bundles; then `h1_story.py` on login.
4d. `STEP=herit` (CPU, after 4c): `heritability_stats.py` → `cache/heritability/`; then `h1_heritability.py` on login.
5. Login / CPU, seconds to minutes: `plot_edges.py --tag <TAG>`, `h1_variability.py`, `h2_joint.py`, `export_viewer.py`.
