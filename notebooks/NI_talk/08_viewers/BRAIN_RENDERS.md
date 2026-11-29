# Brain renders: which renderer for which figure

Reference for every new on-brain figure in the NI talk. Pick the figure type below, use its renderer and settings, and
keep the house colours. The pilots that settled these choices (side-by-side sheets plus timings) are in
`figures/brain_renders/`. Existing chapter figures are not retrofitted; new builds follow this file.

## 1. Decision table

| Figure type | Renderer | Surface / hull | Settings | Entry point |
|---|---|---|---|---|
| **Parcel map, continuous** (error, variability, strength, gene PCs) | yabplot `plot_cortical`, Schaefer-400 | **inflated** fsLR 32k (very inflated for fully smooth; midthickness when anatomy matters) | `proc_vertices='sharp'` (crisp parcels) or `'blur'` (soft edges, continuous maps only) | `render_brain.yab_cortex(vals, cmap, vmin, vmax, bmesh, proc)` |
| **Parcel map, categorical** (networks, folds, clusters) | yabplot `plot_cortical` | inflated | **sharp only**; codes start at **1** (`'sharp'` treats 0 as unlabelled); `ListedColormap`, `vminmax=[0.5, K+0.5]` | `render_gallery.map_schaefer` pattern |
| **Vertex-wise cortex map** (S-A axis, gradients, any native fsLR 32k map) | yabplot `plot_vertexwise` + `load_vertexwise_mesh` | inflated or very inflated | mask the medial wall (neuromaps stores it as **0**, so set it to NaN); symmetric quantile limits | `render_pilots.pilot_vertex` |
| **Subcortex + cerebellum** | PyVista, `render_brain.Brain(...).render(vals, 'subcortex')` | 4S subcortical meshes inside a translucent left hemisphere | values + cmap, or fixed colours as a (456, 3) RGB array | `render_brain.Brain` |
| **Gyrified cortex, other angles** (dorsal, ventral, anterior, right) | PyVista `render_brain.Brain` | fsLR midthickness | `Brain(mesh=...)` also takes `inflated` / `very_inflated` | `render_brain.sh --maps NAME --views ...` |
| **Connectome on brain** (train/test split, variable edges vs backbone) | PyVista, own code | **MNI152 grey-matter hull** (1 mm marching cubes, exact MNI; contains subcortex and cerebellum) | hull grey (0.70), opacity **0.28**, specular 0.25; small nodes (train r 0.8, test r 1.3); tubes 0.22 / 0.38; top 1 % train-train, top 4 % test-test; omit edges the analysis never uses | `render_pilots.render_split` (reference: `figures/brain_renders/split/split_mni_gm_left_lateral.png`) |
| **Points in brain space** (AHBA wells, centroid values) | PyVista sphere glyphs | gyrified MNI152 grey-matter shell (exact MNI) | opacity about 0.22; show samples from the hemisphere you're viewing only; radius about 1.9 mm | `render_pilots.render_ahba` |
| **2D glass brain** (animation frames, quick looks) | nilearn `plot_connectome` / `plot_glass_brain` | n/a | cheap per frame | `intro_fc.py` (`waves`, `backbone`), `cv_split_views.py` |
| **Not for final figures** | nilearn `plot_surf` (matplotlib engine) on fsaverage5 | inflated fsaverage5 | low-resolution mesh, so parcel edges look jagged and fuzzy and shading is flat | (H1 slides used this; superseded) |

yabplot also offers `plot_connectome` (nodes and tubes inside a hull, with `edge_curve` and thresholds) and `plot_tracts`.
Neither is piloted yet: try them before writing new connectome code.

## 2. Data conventions

- **Parcels:** S456 order (Schaefer-400, 7 networks, then 56 subcortical/cerebellar). yabplot's `schaefer400` regions are
  the atlas column `label_7network` of `data/atlases/atlas-4S456Parcels_dseg_reformatted.csv`. Always map by that name,
  never by position.
- **S-A axis = Sydnor 2021** (decided 2026-11-24). Source: neuromaps `sydnor2021`/`SAaxis`, fsLR 32k vertex-wise, cached at
  `04_connection_embeddings/cache/sa_axis/`. Parcel version: Schaefer-400 means, ranked from 1 (sensorimotor) to 400
  (association): `sydnor2021_SAaxis_schaefer400.csv`.
  - Prefer the **vertex-wise** map for S-A figures; parcellate only when pairing with parcel data.
  - Subcortex has no S-A value. When one is needed, embed it as the FC-weighted mean rank of each region's top-10 %
    cortical partners (`h1_story_stats.sa_axis`).
  - FC G1 (our gradient, ρ 0.83 with Sydnor) is a robustness option only (`--sa-axis g1` in the H1 scripts).
- **MNI vs fsLR:** fsLR surfaces are only approximately MNI-aligned. Anything placed by MNI coordinates (wells,
  centroids, edges) goes on an **MNI152 hull**, never on fsLR.
- **S456 "cerebellar" rows are brainstem** in the current GeneEx2Conn_data AHBA build (see gtex_gp `cbfix`). Label
  subcortex panels accordingly.

## 3. House colours

| Quantity | Colours |
|---|---|
| S-A axis | yellow → purple: `#E0A800 #FFE98A #F2F0F7 #9E9AC8 #4A1486` (`sa_yellow_purple`) |
| Population variability | `GnBu` |
| SMT error | `Reds` |
| Strength | `Oranges` |
| Expression | `viridis` |
| Yeo-7 networks | Vis `#781286`, SomMot `#4682B4`, DorsAttn `#00760E`, SalVentAttn `#C43AFA`, Limbic `#DCF8A4`, Cont `#E69422`, Default `#CD3E4E` |
| Subcortex groups | Basal ganglia / midbrain `#8C6D46`, Thalamus `#2E8B8B`, Hippocampus `#D4A017`, Amygdala `#A0522D`, Cerebellum `#4D4D4D` |
| Train / test | grey `#9A9A9A` / orange `#F28E2B` |
| Missing / medial wall | `(0.82–0.85)` grey |

Custom colormaps don't travel between environments by name. Pass per-parcel RGB, or a `lut` (256 × 3) in the map npz.

## 4. Environments and commands

Everything 3D runs in **vformer_env** (yabplot 0.5.1, PyVista 0.48, VTK 9.6, nilearn 0.13, scikit-image) through the
`*.sh` wrappers, from the repo root. They're CPU only and fine on a login node for a handful of renders; use a job for
batches. main_env has neuromaps (`pylibs`) for fetching annotations, but no yabplot.

```bash
bash notebooks/NI_talk/08_viewers/scripts/render_gallery.sh [--maps schaefer sa] [--force]   # parcel gallery
bash notebooks/NI_talk/08_viewers/scripts/render_pilots.sh  [--pilots vertex ahba split]     # other pilots
bash notebooks/NI_talk/04_connection_embeddings/scripts/render_brain.sh --maps NAME [--views ...]  # cached map renders
python notebooks/NI_talk/08_viewers/scripts/brain_panel.py MAP.npz --out DIR               # lateral|medial|subcortex panel (vformer)
```

Map files (`04_connection_embeddings/cache/brain/<name>.npz`) hold `vals` (456), `vmin`, `vmax`, `cmap` (optional `lut`),
or fixed `rgb` (456 × 3). Renders are cached as `<name>__<view>.png` and redone only when the map is newer.

## 5. Timing (login node, CPU; `figures/brain_renders/timings*.csv`)

| Step | Seconds |
|---|---|
| Container + interpreter start | 6–15 |
| Import yabplot + PyVista (once per process) | 3.7–3.9 |
| First render in a process (mesh load) | +2–5 |
| Parcel cortex, 2 views, **sharp** | 4.9–8.2 |
| Parcel cortex, 2 views, **blur** | 2.9–3.4 |
| Vertex-wise cortex, 2 views | 1.7 (4.0 on first call) |
| Subcortex view (includes loading the 4S meshes) | 4.8–5.9 |
| Connectome on MNI GM hull, 1 view (hull build 0.8, once) | 0.65–1.0 |
| AHBA points, 1 view (GM shell build 0.8, once) | 0.7–1.1 |
| Compose a 3 × 3 gallery sheet at yabplot's 5× screenshot resolution | 18–30 |

**Batch many renders per process.** Fixed costs (container, import, first mesh) dominate. Downsample tiles before
composing multi-panel sheets: `render_brain.yab_cortex` returns half resolution, so composing is the slow step otherwise.

## 6. Gotchas

1. yabplot `'sharp'` treats a value of **0** as unlabelled (it renders grey). Shift categorical codes to start at 1, and nudge
   exact zeros in continuous maps (`yab_cortex` does this).
2. `'blur'` blends neighbouring colours. That's fine for continuous maps, but on categorical maps it draws halo lines along borders.
3. To drop yabplot's colourbar, pass your own `ax=` and read `ax.images[0].get_array()` (the raw screenshot). Then draw
   one shared colourbar in matplotlib.
4. neuromaps vertex files store the medial wall as 0: set it to NaN before plotting.
5. yabplot downloads meshes on first use (`~/.cache/yabplot`, pooch, a few MB each); midthickness, inflated and very
   inflated are cached.
6. Off-screen PyVista on login nodes works in vformer_env. Avoid `--nv` there (libGL; see the memory note on Torch).
7. Translucent hulls need about 0.2–0.3 opacity on a darker grey to read on slides; 0.1 disappears.

## 7. Pilot status (`figures/brain_renders/`)

| Sheet | Status |
|---|---|
| `gallery_schaefer.png` | settled: inflated, sharp |
| `gallery_sa.png` | settled: Sydnor vertex-wise on inflated / very inflated; parcel sharp when pairing with parcel data |
| `gallery_sa_vertex.png` | vertex vs parcel reference |
| `gallery_split.png` | settled: MNI GM hull (`split/split_mni_gm_left_lateral.png`); open: thin or curve the train edges, a dorsal pairing |
| `gallery_ahba.png` | in progress: GM shell, same-hemisphere samples; next: shell tone, depth cueing, a second view |
| not yet piloted | yabplot `plot_connectome` (curved edges), `plot_tracts`, glass-brain frames for animations |

## 8. Viewer inventory (`figures/`)

| Folder | What | Source |
|---|---|---|
| `brain_renders/` | renderer pilots, galleries, timings (this file) | `scripts/render_gallery.py`, `scripts/render_pilots.py` |
| `ahba/` | AHBA sample positions and the S456 mean (PVALB) | `scripts/ahba_pvalb_views.py` |
| `fold_view/` | CV split, glass-brain ortho views per fold (GIF + grid) | `scripts/cv_split_views.py` |
| `edge_viewer/` | interactive Ch4 edge viewer, variability-waves viewers (HTML) | `04_connection_embeddings/scripts/export_viewer.py`, `variability_waves.py` |
| `intro_fc/` | intro slide movies and stills (BOLD → FC, population FC, variable edges, backbone) | `04_connection_embeddings/scripts/intro_fc.py` |
