# SMT attention

Chapter 3 of the NI talk. Plan, decisions (D3.x) and results are in [../NI_seminar.md](../NI_seminar.md) §3.

- `full/`: full SMT (60-gene tokens, 4 layers × 4 heads, ALiBi). Caches for all 8 models (HCP FC / focal decay / focal
  residual and UKBB FC, each with a seed replicate on the seed-42 fold-0 split) and the chapter figure:
  region × region similarity of gene expression, integrated-gradients profiles, embeddings and attention (test regions).
- `token_level/`: closed sub-analysis (per-token attention and IG maps; token identity does not replicate across
  seeds). See its README.
- `mini/`: SMT-mini caches and checkpoints only (results in the ledger).
- `scripts/`: training + extraction (shared) and the region pipeline.

Run order (from the repo root; `S=notebooks/NI_talk/03_smt_attention/scripts`):
1. `sbatch --export=ALL,VARIANT=full --array=0-7 --mem=64G --time=1:15:00 --job-name=ch3_full $S/train_smt.sbatch`:
   train, then `extract_attention.py` → `full/cache/attn_<tag>.npz`
2. `python $S/summarize_regions.py` → `full/cache/region_similarity.npz`, `full/tables/ch3_region_similarity.csv`
3. `python $S/plot_regions.py` → `full/figures/ch3_region_similarity.png`
