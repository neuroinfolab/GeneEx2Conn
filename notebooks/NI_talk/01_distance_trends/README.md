# Distance trends (Ch1)

FC, SC and CGE edge strength vs Euclidean distance (HCP-YA S456), with global and focal (per-region) fits. Status and decisions: [../NI_seminar.md](../NI_seminar.md) §1.

Run from the repo root in main_env (CPU, a few minutes, mostly imports):
1. `python notebooks/NI_talk/01_distance_trends/scripts/verify_focal_repro.py`: checks that `sim/null.compute_focal_exponential_decay` reproduces the stored OHBM FC focal target → `tables/focal_repro_check.csv`
2. `python notebooks/NI_talk/01_distance_trends/scripts/fit_decay.py`: fits → `cache/` (edges, fits, manifest) + `tables/decay_params.csv`
3. `python notebooks/NI_talk/01_distance_trends/scripts/plot_decay.py`: figures → `figures/bin_2.5mm/{full_brain,intra_hemi}/{ctx_only,ctx_sub}/ch1_*.png` and `figures/bin_2.5mm/sc_density/` (reads cache/tables only)

Other bin widths: pass the same `--bin-mm` to steps 2 and 3, e.g. `--bin-mm 5` → `cache/bin_5mm/`, `tables/bin_5mm/`, `figures/bin_5mm/`. The default 2.5 mm keeps the top-level `cache/` and `tables/` (read by the slide scripts).

## Spin-null slide build (2026-11-27, in progress)

Building blocks for the two autocorrelation slides; the user's schematics are `figures/slide/slide_refs/SA_slide{1,2}.png`.
Map: SST (Moran's I). Subcortex is spun in the analysis but not shown. Older files in `figures/slide/` (`true/`, `nulls/`,
`fc_views/`, top-level `ch1_*`) predate this build; the earlier FC panels now sit in `true/fc_views_old/`.

| Step | Script (env) | Output |
|---|---|---|
| 1. exact rotation per stored spin (seed-42 stream, verified against the Vasa assignment) | `spin_geometry.py` (either) | `cache/sphere/spins.npz` |
| 2. sphere + brain stills, per-spin movies (folded → sphere → rotate → Vasa reassignment → null brain) | `spin_render.py` / `.sh` / `.sbatch` (vformer) | `figures/slide/sphere/sa_gene/`, `figures/slide/anim/sa_gene/spin_row<r>.{mp4,gif}` |
| 3. null curves, all 10k spins, any CGE space / binning | `null_curves.py` / `.sbatch` (main) | `cache/null_curves[_<space>][_bin<mm>mm][_archivebins].npz` |
| 4. curve figures (default: all-PC CGE on the ranking's own 5 mm, 0–max bins) | `plot_null_curves.py` (main) | `figures/slide/curves/` |
| 5. which curve setting tracks the ranking (space × bin × range) | `null_curve_check.py` (main) | `tables/null_curve_space_check.csv`, `figures/slide/curves/checks/` |
| 6. 'repeat for each null' reel: cubic-fit curves (left) + one brain morphing through each of the top 10 nulls, then the worst spin (row 9999, red) | `spin_reel.py` / `.sh` (vformer) | `figures/slide/anim/sa_gene/reel_rows0-9.{mp4,gif}` |
| 7. true-brain statics in the reel layout (curve left, folded brain right): CGE (true cubic fit + bin means, SST brain) and FC (cortical exponential fit λ 13 mm, as the intro animations, + one visual seed's edges; seed FC brain) | `true_views.py` / `.sh` (vformer) | `figures/slide/true/{cge,fc}_view.png` + `true/assets/` panels |
| 8. held-out FC matrices, HCP spatial s42f3 test set, Ch9 qualitative styling: distance decay → target (vertical), SMT → target (horizontal) | `slide_matrices.py` (main) | `figures/slide/matrices/` + `assets/` |
| 9. spin-test reel with predictions: curves + brain morph + SMT prediction (true → null model, r updates) ↔ each seed's held-out target, side by side (HCP FC, spatial fold 3; Ch4 cache, all 10 seeds), then the rejected spin (matrices dimmed) | `spin_reel_pred.py` / `.sh` (vformer; `--target UKBB`) | `figures/slide/anim/sa_gene/reel_pred_rows0-9.{mp4,gif}`; intro with seed 42 only (`--rows 9 --bogus -1`): `reel_pred_s42f3.{mp4,gif}` |

Spin rows 0–9 are the ten selected nulls (seeds 1–9, 42; `data_load.seed_to_index`), 9999 the worst. Selection = mean of the
ranks of spin cost, exp-fit error and cubic-fit error (raw CGE, 5 mm bins to the max distance). The best-ranked spins are
small rotations (seeds 1, 5, 9: 12–17°), because the cost rank rewards small turns. Curves use all-PC CGE purely as a
denoised view; on the ranking's own bins its errors track the stored ones (ρ 0.89; raw reproduces them exactly).
The bin range is what matters (`tables/null_curve_space_check.csv`): with bins to the maximum distance every CGE space
tracks the ranking (combined ρ 0.87–1.00, 95 % PCs included); cut at the p99 distance (145 mm) none does (0.04–0.46);
2.5 vs 5 mm hardly matters. The 873 edges beyond 145 mm (0.8 %) set the cubic coefficients, half of the selection error.
Curve figures therefore use 5 mm bins to the maximum distance, with that tail shaded.
Next: the qualitative prediction and matrix views (after the Ch4 HCP + UKBB seed top-up to all 10 seeds).
