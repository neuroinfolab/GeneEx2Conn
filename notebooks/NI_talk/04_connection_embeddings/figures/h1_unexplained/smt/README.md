# H1: where does the SMT make errors, and why?

Story: errors concentrate on **variable** edges (beyond edge strength). These sit toward the **association** end of the
S-A axis, and are partly **heritable**. A population-level model can't capture individual-specific connectivity.

## Folders

| Folder | What |
|---|---|
| `pooled/` | **Headline.** 10 seeds (1–9, 42) × 4 folds, one error per edge (each model's errors centred, averaged over the models that held the edge out). Coverage: random 75,192 / 79,800 cortical edges (94%), spatial 61,919 (78%). |
| `seed42/` | The same figures from seed 42 alone (4 folds, ~20k edges). Kept for comparison. Slide copies (`--copy-slide`) come from here. |
| `superseded/` | Retired figures (SC analysis, 2026-11-25; earlier layouts). |

Each folder has the same four sections:

| Section | Figures (`<T>` = FC (HCP) or UKBB, `<kind>` = random or spatial) |
|---|---|
| `1_error_vs_variability/` | `ch4_h1_variability_<T>_<kind>`: error map, variability map; regions scatter (raw + beyond strength, spin tests); connections scatter (beyond strength, formal β). |
| `2_error_vs_sa_axis/` | `ch4_h1_sa_<T>_<kind>`: S-A map; S–S / S–A / A–A edge types (SMT vs spin null, beyond strength); S-A × S-A grids of variability and error (raw, beyond strength, spin null). `ch4_h1_sa_edge_types_<T>`: edge types for both splits. |
| `3_error_vs_heritability/` | HCP twin heritability (Raghav 2026 ACEE / ADEE). `ch4_h1_heritability_FC_<kind>`: same 2 × 2 layout as variability. `ch4_h1_heritability_sa_FC`: heritability along the S-A axis (split-free; the same in both folders). `ch4_h1_heritability_overview_FC`: 400 × 400 matrices. UKBB heritability figures are not drawn yet; the numbers are below. |
| `supplementary/` | Regional profiles, slopes, commonality analysis, feature panels, heritability vs variability. |

Random split is the headline (it samples the whole brain); spatial is reported alongside (test regions are contiguous
clusters, so mostly short-range edges).

## Headline numbers (pooled, 10 seeds; all "beyond strength")

| | HCP random | UKBB random | HCP spatial | UKBB spatial |
|---|---|---|---|---|
| Error vs variability, edges: β [95% CI] | **0.64 [0.56, 0.72]** | **0.51 [0.43, 0.60]** | 0.33 [0.24, 0.42] | 0.29 [0.20, 0.39] |
| Same, spin-null SMT β | −0.04 | −0.06 | −0.50 | −0.48 |
| Error vs variability, regions: ρ (raw / beyond strength) | 0.69 / 0.48 | 0.40 / – | 0.61 / – | 0.34 / – |
| A–A − S–S error, SMT minus null | **+0.036 [+0.027, +0.045], p_spin 0.001** | **+0.034 [+0.024, +0.044], p_spin 0.001** | +0.007, p_spin 0.40 | +0.009, p_spin 0.50 |
| Error vs heritability A, edges: β [95% CI] | **0.069 [0.052, 0.085]** | **0.065 [0.050, 0.083]** | 0.041 [0.023, 0.060] | 0.048 [0.029, 0.067] |
| Same, spin-null SMT β | −0.002 | +0.001 | −0.036 | −0.029 |
| Heritability, also beyond variability | 0.015 [−0.002, 0.032] | 0.024 [0.007, 0.040] | 0.018 [0.001, 0.037] | 0.028 [0.010, 0.047] |

β = change in |error| per unit of the predictor (variability SD across subjects; heritability A), after both are
linearly residualised on edge strength. 95% CIs and p_boot are from 500 region-bootstrap resamples. p_spin: 1,000 spin
rotations. UKBB uses UKBB variability and the HCP heritability (UKBB has no twins). "–" = in the figure, not tabled here.

Split-free heritability along the S-A axis (all 47,507 edges with A): within-zone minus cross-zone +0.043
[+0.036, +0.050], p_spin 0.001; A–A − S–S +0.016, p_spin 0.12 (not significant). Regional h2 vs S-A: ρ 0.28,
p_spin 0.043.

## Where the numbers come from

Stats: `scripts/h1_story_stats.py` and `scripts/heritability_stats.py` → `cache/h1/<T>_<kind>_<scope>_cortex/` and
`cache/heritability/`. Figures: `scripts/h1_story.py` and `scripts/h1_heritability.py` (`--scope seed|pooled`), which
only draw. Models: `scripts/runs.py` (seed 42 tuned; other seeds use the seed-42 majority config).

*Last updated: 2026-11-28*
