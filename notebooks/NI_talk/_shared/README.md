# _shared

Helpers that every NI talk chapter imports: paths, house style + `save_fig`, data wrappers and distance-decay fits.
These are thin wrappers over the repo's `data/` and `sim/` functions. See NI_seminar.md §0.

| Module | Use |
|--------|-----|
| `paths.py` | `REPO_ROOT`, `DATA_ROOT`, `chapter_dir(n)`, `enter_repo()` |
| `style.py` | `use_style('slides'\|'print')`, `MODALITY_COLORS`, `save_fig(fig, name, chapter)` (SVG + 300-dpi PNG). No model imports, safe for figure scripts |
| `data.py` | `load_hcp`, `load_cge(zscore=False)`, `load_dist`, `atlas`, `edge_mask` (imports the repo loaders; chdirs to repo root) |
| `sc_metrics.py` | `auroc`, `auprc`, `metrics`, `existence` for SC predictions (Ch5, Ch9); numpy only |
| `decay.py` | `shared_bins`, `binned_stats`, `fit_global` (exp / exp_amp / poly3; opt-in `p0`, `bounds`, `on='edges'` pair-level fit), `fit_focal`, `predict` (wraps `sim/null.py`) |
| `decay_plot.py` | `draw_decay_panel`, `fig_legend`, `default_legend_entries`: the distance-trend panel used by Ch1 and Ch6. No repo imports |
| `connectome.py` | `plot_matrix(M, kind='FC'\|'SC'\|'sim'\|'dist', hemi_labels=, networks=)`, `add_small_colorbar`, `max_scale` (linear view), `log_hist` (log-axis distribution). `add_group_bars` + `group_legend` (colour strips for groups such as mouse divisions). GeneEx2Conn `plot_connectome` conventions (FC RdBu_r ±0.8, SC viridis 0–1, LH/RH/SCTX labels, network boxes) + Conn2Conn inset colorbar. No repo imports |

Scripts put `NI_talk/` on `sys.path` and import `from _shared import ...`.
