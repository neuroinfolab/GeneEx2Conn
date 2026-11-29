# Ch7 homology: mouse Oh 213 ↔ human S456 right hemisphere (checkpoint 1; checkpoint 2a transfer inputs)

Pairs the mouse and human transcriptomes on anatomically homologous regions and compares them as in Beauchamp et al. 2022 (eLife 11:e79418) Fig 1. Groups follow the CHA Level-2 regions (Nat Commun 2026, doi 10.1038/s41467-026-75837-5, Tables 1–2), with subcortical extensions (STN, SNc/VTA, SNr, RN) and a division-only cerebellum match. Plan and decisions: `../../NI_seminar.md` §7b.

Human AHBA: the cerebellum-corrected S456 table from gtex_gp (D7.10; the GeneEx2Conn_data cerebellar rows are brainstem wells). Repo defaults are unchanged.

Inputs: `scripts/xspecies_inputs.py` gives the paired human and mouse X on 3,324 ortholog genes. `XSPECIES_NORM = 'beau'` is the default (Beauchamp centring) and `'srs'` the alternative. Both are fit on the matched domain via the repo `normalize_genes_across_regions` (D7.9).

Run order (main_env, CPU, about 2 min each):
1. `scripts/build_homology.py` → `tables/homology_{mouse,human,groups}.csv`
2. `scripts/prep_pairs.py` → `cache/pairs.npz`, `tables/ch7_homology_scores.csv`
3. `scripts/plot_homology.py` → `figures/ch7_5_homology_map`, `ch7_6_xspecies_similarity`, `ch7_6b_similarity_all`, `ch7_7_homolog_groups`, `ch7_7b_recovery_brains`, `ch7_8_matched_inputs` (on-brain views from `scripts/brain_maps.py`)

Checkpoint 2a (SC transfer inputs, §7c, D7.11):
4. `scripts/prep_transfer.py` → `cache/transfer_inputs.npz`. Per species: X (3,300 genes, Beauchamp + one global scale), Y, E (existence), coords, D, matched indices, groups and names. Human rows are the 221 matched parcels; mouse rows are all 213.
5. `scripts/plot_transfer.py` → `figures/ch7_9_transfer_inputs`.
GPU training and evaluation (2b/2c) live in `../scripts/train_transfer.py` and read this cache.

Approximations (Brodmann overlay): occipital BA17/18 → medial, BA19 → lateral; insula split at MNI y = 0; BA38 is unmatched. The S456 cerebellar parcels are left-lateralised and data-driven, so they are matched at the division level only.
