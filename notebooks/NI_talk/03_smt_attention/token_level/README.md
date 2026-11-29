# Token-level attention and IG maps (closed)

Per-token views of the full SMT: which 60-gene tokens receive attention (layer 1, head 3, the least bounded ALiBi
head) and which carry integrated-gradients attribution, averaged over the 114 test regions, for HCP FC / focal decay /
focal residual and UKBB FC, each with a seed replicate (same split, `init_seed`). Closed 2026-11-19; the chapter
moved to region-level views (`../full/`). Ledger: `../../NI_seminar.md` §9, 2026-11-18 entries.

**Why closed.** Token identity is not reproducible across initialisations:
- attention received, seed A vs B on the same data: ρ −0.14 to 0.14; token IG: ρ −0.08 to 0.09;
- models sharing an init agree (attention 0.03–0.66, IG 0.09–0.49), so the earlier "IG replicates across datasets
  (ρ 0.49)" was a shared-init artefact (retracted).

**Still informative.**
- `figures/ch3_circos_*_HCP` vs `*_HCP_rep`: the same data and split, different seeds, different token maps. This is
  the visual evidence that single-model token maps are not biology.
- Attention is nonetheless learned and region-specific from layer 1 on (init control, ledger 2026-11-18); layer 0 is
  the ALiBi prior.

Contents: `figures/` (6 circos, top tokens, agreement), `tables/` (`ch3_units`, `ch3_unit_attention`,
`ch3_agreement`), `scripts/` (`summarize_tokens.py` → `plot_tokens.py`; `attn_metrics.py`). Inputs are the caches in
`../full/cache/`. Circos needs pyCirclize (not installed in main_env).
