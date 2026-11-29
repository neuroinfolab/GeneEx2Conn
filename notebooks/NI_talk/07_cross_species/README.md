# Cross-species transfer (Ch7)

Human ↔ mouse transfer for FC and SC, once inputs and targets are aligned. First pass (human → mouse FC) is done; paused until the Ch6 main effects are in. Status, plan and decisions: [../NI_seminar.md](../NI_seminar.md) §7. Uses the Ch6 data layer and caches (`06_mouse_prediction/scripts/`, `cache/`).

Run order (repo root, main_env):
1. `python notebooks/NI_talk/07_cross_species/scripts/build_xspecies.py`: ortholog gene list `data/enigma/gene_lists/mouse_orth_r0.2_gozzi77.txt` (2,820 genes), mouse X variants, Y → `cache/xspecies_test.npz`
2. `python .../scripts/prep_xspecies_views.py`: aligned inputs / CGE / FC / SC for both species + CGE-distance fits → `cache/xspecies_views.npz`
3. `python .../scripts/plot_xspecies_views.py` → `figures/ch7_1_inputs`, `ch7_2_cge_distance`, `ch7_3_joint_fc`, `ch7_4_joint_sc`
4. `python .../scripts/prep_sc_forms_xspecies.py` then `plot_sc_forms_xspecies.py`: mouse SC target forms incl. the cross-species target (symmetrised NCD median-log, D7.7) → `cache/sc_forms_xspecies.npz`, `figures/ch7_sc_forms`
5. Transfer (first pass): `sbatch .../train_xspecies_smt.sbatch` (`GENE_NORM=srs` for harmonised inputs), `sbatch .../eval_xspecies.sbatch` → `tables/xspecies_results.csv`; `python .../plot_xspecies.py` → `figures/ch7_xspecies_recon`
