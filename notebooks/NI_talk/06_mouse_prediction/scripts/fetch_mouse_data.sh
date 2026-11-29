#!/usr/bin/env bash
# Ch6 step 0: download the raw mouse sources into GeneEx2Conn_data/mouse/raw/<source>/ and verify checksums.
# Network + disk only (~0.6 GB); fine on a login node. Idempotent: existing files that pass the checksum are skipped.
#
#   bash notebooks/NI_talk/06_mouse_prediction/scripts/fetch_mouse_data.sh
#
# Sources (see 06_mouse_prediction/SOURCES.md for what each file holds and why it is needed):
#   zenodo_4609603/  Fulcher 2021 GCEA data (Zenodo 4609603; concept DOI 10.5281/zenodo.3777552)
#   gcea_github/     Oh 2014 Nature supplements + ROI sizes, as vendored in benfulcher/GCEA_FalsePositives/MouseData
#   allen/           Allen Mouse Brain Atlas structure graph (graph id 1) + CCFv3 (2017) 25 um annotation volume
#   ncbi_GRCm39/     NCBI RefSeq GRCm39 annotation (GCF_000001635.27), same pipeline as the human refgenome file
#   mgi/             MGI mouse-human homology report (HOM_MouseHumanSequence.rpt)
#   hansen_synaptome_v1.0/  awake mouse rs-fMRI (Gozzi lab) as released with Hansen 2026 (GitHub tag v1.0 = Zenodo 18201390)
set -euo pipefail
MOUSE=/scratch/asr655/neuroinformatics/GeneEx2Conn_data/mouse

ROOT=$MOUSE/raw
ZEN=https://zenodo.org/api/records/4609603/files
GCEA=https://raw.githubusercontent.com/benfulcher/GCEA_FalsePositives/master/MouseData
NCBI=https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/001/635/GCF_000001635.27_GRCm39

get() {  # get <dir> <url> <file>
    mkdir -p "$ROOT/$1"
    if [[ -s "$ROOT/$1/$3" ]]; then echo "skip  $1/$3"; return; fi
    echo "fetch $1/$3"
    curl -fsSL --retry 3 -o "$ROOT/$1/$3.part" "$2" && mv "$ROOT/$1/$3.part" "$ROOT/$1/$3"
    printf '%s\t%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%MZ)" "$1/$3" "$2" >> "$ROOT/FETCH_LOG.tsv"
}

# 1. Zenodo: 213-region Oh connectome + 213 x 19,419 ISH expression (+ small cell-density tables)
for f in Mouse_Connectivity_Data.mat AllenGeneDataset_19419.mat CellDensities.xlsx \
         Data_Sheet_1_Cell_Atlas_for_Mouse_Brain.csv Data_Sheet_2_Cell_Atlas_for_Mouse_Brain.csv SupplementaryTables.zip; do
    get zenodo_4609603 "$ZEN/$f/content" "$f"
done
curl -fsSL https://zenodo.org/api/records/4609603 > "$ROOT/zenodo_4609603/record.json"

# 2. Oh 2014 supplements (s4 = Suppl. Table 3: 213-region W_ipsi / W_contra / p-values) and ROI sizes
for f in nature13186-s2.xlsx Suppl_Table_3_nature13186-s4.xlsx nature13186-s5.xlsx ROI_sizes_295.xlsx; do
    get gcea_github "$GCEA/$f" "$f"
done

# 3. Allen structure graph (adult mouse, graph 1) + CCFv3 2017 annotation volume (25 um; for region centroids)
get allen "https://api.brain-map.org/api/v2/structure_graph_download/1.json" structure_graph_1.json
get allen "http://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/annotation/ccf_2017/annotation_25.nrrd" \
    annotation_25.nrrd

# 4. NCBI GRCm39 annotation + assembly report (chromosome accession <-> name)
get ncbi_GRCm39 "$NCBI/GCF_000001635.27_GRCm39_genomic.gtf.gz" GCF_000001635.27_GRCm39_genomic.gtf.gz
get ncbi_GRCm39 "$NCBI/GCF_000001635.27_GRCm39_assembly_report.txt" GCF_000001635.27_GRCm39_assembly_report.txt
get ncbi_GRCm39 "$NCBI/md5checksums.txt" md5checksums.txt

# 5. MGI homology
get mgi "https://www.informatics.jax.org/downloads/reports/HOM_MouseHumanSequence.rpt" HOM_MouseHumanSequence.rpt

# 6. Awake mouse rs-fMRI (Gozzi lab; Gutierrez-Barragan 2022) as released with Hansen 2026 (netneurolab/hansen_synaptome,
#    tag v1.0 = Zenodo 18201390): BOLD time series (10 mice x 162 ARA ROIs x 1414 TRs), ROI table, FD, SNR, FC mapping,
#    hctsa feature definitions (the per-region feature values are not released)
HS=https://raw.githubusercontent.com/netneurolab/hansen_synaptome/v1.0/data
for f in BOLD_timeseries_Awake.mat FD_scrubbed_Awake.csv mean_SNR_masked.csv rois_id_acr_names_N_182_ORDER_and_Exclusions.xlsx; do
    get hansen_synaptome_v1.0 "$HS/function/Gozzi/$f" "$f"
done
get hansen_synaptome_v1.0 "$HS/function/Gozzi/HCTSA/HCTSA_normalized_features_noexcl.xlsx" HCTSA_normalized_features_noexcl.xlsx
get hansen_synaptome_v1.0 "$HS/region_mapping_fc.csv" region_mapping_fc.csv

# Checksums: Zenodo (record.json) and NCBI (md5checksums.txt). GitHub/Allen/MGI publish none; we record our own.
echo; echo "== checksums"
python3 - "$ROOT" <<'EOF'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
bad = 0
for f in json.loads((root / 'zenodo_4609603/record.json').read_text())['files']:
    p = root / 'zenodo_4609603' / f['key']
    if p.exists():
        ok = md5(p) == f['checksum'].split(':')[1]
        bad += not ok
        print('OK  ' if ok else 'BAD ', p.relative_to(root))
ref = {l.split()[1].lstrip('./'): l.split()[0] for l in (root / 'ncbi_GRCm39/md5checksums.txt').read_text().splitlines()}
for p in (root / 'ncbi_GRCm39').glob('GCF_*'):
    ok = md5(p) == ref.get(p.name)
    bad += not ok
    print('OK  ' if ok else 'BAD ', p.relative_to(root))
with open(root / 'MD5SUMS', 'w') as fh:
    for p in sorted(x for x in root.rglob('*') if x.is_file() and x.name != 'MD5SUMS'):
        fh.write(f'{md5(p)}  {p.relative_to(root)}\n')
print(f'wrote {root / "MD5SUMS"}')
sys.exit(1 if bad else 0)
EOF

cat > "$MOUSE/README.md" <<'MD'
# Mouse data (NI talk Ch6)

Everything is indexed to the Oh 2014 213-region atlas: row i of every matrix is row i of `atlas/oh213_alignment.csv`.

| folder | content | built by |
|---|---|---|
| `raw/` | untouched downloads, `FETCH_LOG.tsv` (date, url), `MD5SUMS` | `fetch_mouse_data.sh` |
| `atlas/` | `oh213_alignment.csv` master table (Allen ids, divisions, CCFv3 centroids, availability) | `build_region_tables.py` |
| `connectome/` | `oh213_connectome.npz`: directed W_ipsi / W_contra, p-values, distances | `build_region_tables.py` |
| `transcriptome/` | `oh213_ish.npz` (213 x 19,419 ISH, all variants), `oh213_ish_combZ_energy.csv`, gene/section info | `build_region_tables.py` |
| `refgenome/` | `mouse_refgenome_ordered.csv` (GRCm39, human-file schema) | `build_gene_tables.py` |
| `homology/` | `mouse_human_homology.csv` (MGI; `one_to_one` flag) | `build_gene_tables.py` |
| `fc/` | not yet: no public 213-region mouse FC (see NI_seminar.md §6) | – |

Scripts: `GeneEx2Conn/notebooks/NI_talk/06_mouse_prediction/scripts/`. Each folder has its own provenance README.
MD
du -sh "$ROOT"/*
