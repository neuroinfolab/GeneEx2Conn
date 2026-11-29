# Full benchmark (Ch9): SC on HCP-YA S456

NeurIPS main-results replication (Table 1, Fig 5B bar charts) for **SC**: target `SC_QSI_INVVOL_MEDLOG` (D5.4), true vs
spin-null transcriptome, random and spatial 4-fold, 5 seeds (1, 2, 3, 4, 42; D9.1). FC is taken from the NeurIPS UKBB
results (the claim: UKBB for FC, HCP for SC). Decisions and results: [../NI_seminar.md](../NI_seminar.md) §9.

## Design
| | |
|---|---|
| Models (top-down) | SMT two-head (λ ∈ {0.03, 0.1, 0.3}, lr 3e-4, target aug) · bilinear low-rank (SC grid: rank ≤ 20 × λ_reg {1e-4, 1e-5}) · dynamic MLP · bilinear CM · exponential decay (free amplitude) · CGE |
| Tuning (protocol B) | SMT and low-rank tune in **every** run, true and null, on the repo's validation split (inner fold 0 of the seed × split); the others use stored best parameters (NeurIPS) |
| Nulls | `--null_model spin`: the seed selects one of the 10 best spins, so seeds 1–4, 42 are 5 null brains shared with FC (D9.2) |
| Runs | 6 models × 2 splits × 2 nulls × 5 seeds × 4 folds = **480** |
| Output | `cache/SC_QSI_INVVOL_MEDLOG/<none|spin>/<model>_<split>_s<seed>_f<fold>.npz` (`save_preds`); a run is done when its file exists |
| Compute | ≈ 65 GPU-h packed (≈ 160 unpacked) + ~480 short CPU fits |

## Scripts (run from the repo root, main_env not needed for `bench.py`)
- `scripts/sc_bench.yml`: base config. `scripts/smt_sc_sweep.yml`: SMT λ sweep. Low-rank sweep: `05_sc_prediction/scripts/bilinear_lowrank_sc_sweep.yml`.
- `scripts/bench.py plan | submit | status | backfill`: submits through `sim/sbatch/run_sim.sbatch`, rotates GPU jobs over the
  `tandon_priority`, `general`, `tandon_advanced` allocations, logs every submission to `cache/submissions.tsv`.
  Modes: `pack` (SMT 2 folds, low-rank / MLP 4 folds per GPU; `seed_par`), `single` (one fold per job; fallback and
  backfill), `seq` (CPU models, folds in sequence).
- `scripts/ch9_report.py` (main_env, cache only, ~30 s): `tables/ch9_runs_sc.csv`, `tables/ch9_table1_sc.csv`,
  `figures/ch9_bars_sc_{random,spatial}.png` (NeurIPS style, true vs spin), `figures/ch9_gain_sc.png`.

## Overnight runbook
Each stage gates the next. "Check" = job states (`sacct`), the log (`sim/logs/ch9_<model>_<job>_<task>.{out,err}`), the npz
files (`bench.py status`), and for tuned models the sweep in the log (`Initialized sweep`, `BEST CONFIG`).

| Stage | Command | Gate to pass | Fallback |
|---|---|---|---|
| **0. SMT smoke, packed** | `submit --models smt --seeds 42 --splits random --nulls none --folds 0 1` | both npz written; 3 sweep trials + refit per fold in the log; `test_exist_prob` saved; wall < 1 h 50 | rerun `--mode single` (one fold per GPU). If single also fails: debug, nothing else launches |
| **1. SMT smoke, null** | same with `--nulls spin` | npz written; log shows `Spinning gene expression` and the spin index for seed 42 | as stage 0 |
| **2. Other models, smoke** (top-down) | `submit --models lowrank --seeds 42 --splits random --nulls none` → then `mlp` → then `cm decay cge` (CPU) | all 4 folds written per model; low-rank 8 sweep trials; decay log shows `SA_amp` (free amplitude) | per model: `--mode single`; packing failures (OOM, timeout) are the expected failure mode |
| **3. Full submission** | `submit --models smt lowrank mlp cm decay cge` (all seeds, splits, nulls; stage-0–2 runs are skipped by `backfill` later, duplicates just overwrite) | — | models whose packed smoke failed: `--mode single` |
| **4. Monitor + backfill** (every ~30–60 min) | `status`; then `backfill` | runs move to done; nothing stuck in PENDING > 2 h on one allocation | `backfill` resubmits missing runs one fold per job (max 3 attempts per run); persistent failures are listed for debugging. Long PENDING: resubmit that slice on another allocation |
| **5. Report** | `python .../ch9_report.py` (main_env) when `status` shows 480/480, and on partial data at checkpoints | figures and Table 1 written | partial bars are drawn with their n shown |

Known failure modes and responses: NFS `Errno 521` on the numba cache at import (transient; `backfill`); W&B sweep
agent errors (transient; `backfill`); group GPU caps (`QOSGrpGRES` / `QOSMaxGRESPerUser`; spread allocations, wait);
packed-job OOM or timeout (switch the model to `--mode single`). Torch cancels jobs averaging < 50% GPU use for
> 2 h: every packed job is sized to finish well within 2 h.
