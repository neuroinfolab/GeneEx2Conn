"""Ch6 step 3: build the region-side mouse data (Oh 213 atlas, connectome, ISH transcriptome) from raw/.

Inputs (raw/, from fetch_mouse_data.sh):
  zenodo_4609603/Mouse_Connectivity_Data.mat  Oh 2014 213-region matrices as aligned by Fulcher & Fornito 2016:
      Conn_W{1}/{2} = W_ipsi / W_contra (normalized connection strength, rows = source/injection, cols = target),
      Conn_p{1}/{2} = their p-values (NaN where W = 0), Dist_Matrix{1,1}/{1,2} = ipsi/contra distances (um),
      RegionStruct (acronym, colour, Allen id, name, major region, Oh index), built from Oh Suppl. Table 3 (s4).
  zenodo_4609603/AllenGeneDataset_19419.mat   GeneExpData.<variant>.<energy|density>: 213 x 19,419 ISH (25,469 for
      `section`); geneInfo / structInfo / sectionInfo are MATLAB `table`s, decoded here from __function_workspace__.
  allen/structure_graph_1.json, allen/annotation_25.nrrd   CCFv3 (2017) ontology + 25 um labels -> centroids.

Outputs (GeneEx2Conn_data/mouse/):
  atlas/oh213_alignment.csv          master index; row i is region i in every matrix below
  connectome/oh213_connectome.npz    W_ipsi, W_contra, p_ipsi, p_contra, dist_ipsi_mm, dist_contra_mm, acronym
  transcriptome/oh213_ish.npz        <variant>_<energy|density> matrices (regions x genes), gene/region labels
  transcriptome/oh213_ish_combZ_energy.csv   default matrix (Fulcher's choice) as a region x gene table
  transcriptome/gene_info.csv, section_info.csv
and the chapter's tables/centroid_check.csv (CCFv3 centroid distances vs the stored Dist_Matrix).

Run from anywhere in main_env (CPU, ~1 min; reads ~0.3 GB):
  python notebooks/NI_talk/06_mouse_prediction/scripts/build_region_tables.py
"""
import gzip
import io
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.io import loadmat  # noqa: E402
from scipy.io.matlab._mio5 import MatFile5Reader  # noqa: E402

from _shared import paths  # noqa: E402

MOUSE = paths.DATA_ROOT / 'mouse'
RAW = MOUSE / 'raw'
CONN_MAT = RAW / 'zenodo_4609603/Mouse_Connectivity_Data.mat'
GENE_MAT = RAW / 'zenodo_4609603/AllenGeneDataset_19419.mat'
GRAPH = RAW / 'allen/structure_graph_1.json'
ANNOT = RAW / 'allen/annotation_25.nrrd'
CCF_RES_UM = 25.0
CCF_MIDLINE_UM = 5700.0  # CCFv3 is 11.4 mm wide (LR); z increases towards the right hemisphere


# ---------------------------------------------------------------- readers

def _src(src):
    """A path, or raw bytes (wrapped fresh on every use, so a source can be read twice)."""
    return io.BytesIO(src) if isinstance(src, bytes) else src


def _bytes(src):
    return src if isinstance(src, bytes) else Path(src).read_bytes()


def read_matlab_tables(src):
    """Decode every MATLAB `table` stored in a v5 .mat file's __function_workspace__ into DataFrames.

    scipy reads tables as opaque MCOS objects. Their payload is a hidden MAT stream: we give it a v5 header, read the
    FileWrapper__ object, then pair each `varnames` cell (all strings) with the preceding `data` cell that has one
    equal-length column per name. Returns a list of DataFrames in file order.
    """
    fw = loadmat(_src(src), variable_names=['__function_workspace__'])['__function_workspace__'].tobytes()
    stream = io.BytesIO(b'MATLAB 5.0 MAT-file'.ljust(116, b' ') + b'\x00' * 8 + fw[0:4] + fw[8:])
    r = MatFile5Reader(stream, squeeze_me=True, struct_as_record=True, chars_as_strings=True)
    r.initialize_read()
    r.mat_stream.seek(128)
    hdr, _ = r.read_var_header()
    mcos = r.read_var_array(hdr, process=True)['MCOS']
    mcos = mcos.item() if np.ndim(mcos) == 0 else mcos
    arr = np.asarray(mcos[0]['arr'] if np.ndim(mcos) else mcos['arr'], dtype=object).ravel()

    def is_names(a):
        a = np.asarray(a, dtype=object)
        return a.ndim == 1 and 0 < a.size <= 64 and all(isinstance(x, str) and x.isidentifier() for x in a)

    tables, last_data = [], None
    for a in arr:
        a = np.asarray(a, dtype=object) if isinstance(a, np.ndarray) and a.dtype == object else a
        if is_names(a) and last_data is not None and len(last_data) == len(a):
            tables.append(pd.DataFrame({n: np.asarray(c).ravel() for n, c in zip(a, last_data)}))
            last_data = None
        elif isinstance(a, np.ndarray) and a.dtype == object and a.ndim == 1 and a.size > 1:
            lens = {np.asarray(c).size for c in a}
            if len(lens) == 1 and lens.pop() > 1:
                last_data = a
    return tables


def read_nrrd(path):
    """Minimal NRRD reader for the Allen annotation volume (gzip or raw encoding; little-endian). Path or bytes."""
    blob = _bytes(path)
    head, _, body = blob.partition(b'\n\n')
    h = dict(re.findall(r'^([^#:][^:]*):\s*(.*)$', head.decode(), flags=re.M))
    sizes = tuple(int(x) for x in h['sizes'].split())
    dtype = {'unsigned int': '<u4', 'uint32': '<u4', 'unsigned short': '<u2', 'int': '<i4'}[h['type']]
    data = gzip.decompress(body) if h['encoding'] == 'gzip' else body
    return np.frombuffer(data, dtype=dtype).reshape(sizes, order='F')  # NRRD: first axis fastest


def descendants(graph_json):
    """{structure id: set of itself + all descendant ids} from the Allen structure graph."""
    root = json.loads(_bytes(graph_json))['msg'][0]
    out = {}

    def walk(n):
        ids = {n['id']}
        for c in n['children']:
            ids |= walk(c)
        out[n['id']] = ids
        return ids
    walk(root)
    return out


def centroids(annot, ids, desc):
    """Per-hemisphere centroid (um, CCF x=AP, y=DV, z=LR) and voxel count of each structure incl. descendants."""
    lab = annot.ravel(order='F')
    nz = np.flatnonzero(lab)
    order = nz[np.argsort(lab[nz], kind='stable')]  # voxel indices grouped by label
    labels, starts, counts = np.unique(lab[order], return_index=True, return_counts=True)
    where = {int(l): (s, s + c) for l, s, c in zip(labels, starts, counts)}
    out = []
    for sid in ids:
        sl = [order[a:b] for a, b in (where[i] for i in desc.get(sid, {sid}) if i in where)]
        vox = np.concatenate(sl) if sl else np.array([], dtype=np.int64)
        v = np.column_stack(np.unravel_index(vox, annot.shape, order='F')) * CCF_RES_UM
        row = dict(allen_id=sid, n_voxels_ccf=len(v))
        for hemi, keep in (('R', v[:, 2] >= CCF_MIDLINE_UM), ('L', v[:, 2] < CCF_MIDLINE_UM)):
            c = v[keep].mean(axis=0) if keep.any() else np.full(3, np.nan)
            row.update({f'ccf_{a}_{hemi}': c[k] for k, a in enumerate('xyz')})
        out.append(row)
    return pd.DataFrame(out)


def cell(m, key, i):
    """MATLAB cell element {i} (1-based) of a 1x2 / 2x1 / 2x2 cell, flattened in MATLAB (column-major) order."""
    return np.asarray(m[key].ravel(order='F')[i - 1], dtype=float)


# ---------------------------------------------------------------- provenance READMEs (written next to the outputs)

BUILT_BY = 'GeneEx2Conn/notebooks/NI_talk/06_mouse_prediction/scripts/build_region_tables.py'
README = {
    'atlas': f"""# Oh 2014 213-region atlas: master alignment table

`oh213_alignment.csv`: one row per region. Row i is region i in every mouse matrix (connectome, transcriptome).
Order: as in Fulcher & Fornito 2016 / Fulcher 2021 (grouped by major division), not Oh's spreadsheet order.

| column | meaning |
|---|---|
| oh213_index | 0-based row index used everywhere |
| acronym, name, allen_id, color_hex | Allen Mouse Brain Atlas structure (from RegionStruct in Mouse_Connectivity_Data.mat) |
| major_region / division_label | 13 major divisions (connectome file / ISH file; identical) |
| oh2014_region_index | Oh 2014 region index (RegionStruct.OhRegionIndex) |
| n_voxels_ccf, ccf_[xyz]_[R,L] | CCFv3 (2017, 25 um) centroid per hemisphere, um; x = AP, y = DV, z = LR (right: z >= 5700) |
| sc_out/in_degree_ipsi(_p05) | ipsilateral W > 0 counts (and with p < 0.05) |
| ish_frac_genes_measured | fraction of the 19,419 genes with a value (combZ energy) |
| has_sc / has_ish / has_ccf_centroid / has_fc | modality availability |
| mapping_notes | e.g. Allen ids absent from CCFv3 |

Caveat: Oh's regions predate CCFv3. Centroids are recomputed on CCFv3; their pairwise distances reproduce the
stored Dist_Matrix (see the chapter's tables/centroid_check.csv). SUBd/SUBv have no CCFv3 voxels.

Sources: Oh et al. 2014 Nature 508:207 (Zotero EM9LBMNS); Fulcher & Fornito 2016 PNAS (W4L95XTT); Allen CCFv3 2017.
Built by `{BUILT_BY}` from `../raw/`.
""",
    'connectome': f"""# Oh 2014 mesoscale connectome, 213 regions

`oh213_connectome.npz` (region order = `../atlas/oh213_alignment.csv`):

| key | shape | meaning |
|---|---|---|
| W_ipsi, W_contra | 213 x 213 | normalized connection strength (Oh 2014 model); **rows = source (injection), cols = target**; directed, not symmetric; the diagonal is NOT zeroed |
| p_ipsi, p_contra | 213 x 213 | p-values of each weight; NaN where W = 0 |
| dist_ipsi_mm, dist_contra_mm | 213 x 213 | Euclidean distance between region centroids (mm), from the source file |
| acronym, p_threshold | | region labels; the 0.05 threshold the source used |

Oh's injections were in the right hemisphere: ipsi = right -> right, contra = right -> left.
Population-level tracer data from 469 injections (C57BL/6J), not individual tractography.

Source: Mouse_Connectivity_Data.mat (Fulcher 2021 GCEA data, Zenodo 4609603), itself built from Oh 2014
Suppl. Table 3 (nature13186-s4.xlsx, kept in ../raw/gcea_github/). Built by `{BUILT_BY}`.
""",
    'transcriptome': f"""# Allen Mouse Brain Atlas ISH, 213 Oh regions x 19,419 genes

`oh213_ish.npz` (region order = `../atlas/oh213_alignment.csv`; gene order = `gene_info.csv`):
`<variant>_<energy|density>` float32 matrices, regions x genes. Variants (Fulcher's AllenSDK retrieval, 2017):
- `combZ` (**default**, as in Fulcher 2021): each section z-scored across regions, then sections of a gene combined
- `comb`: combined, not z-scored; `coronal`, `sagittal`: one plane only; `replicated`: genes with both planes;
  `benCombo`: Fulcher's curated combination; `section`: one column per ISH section (25,469; see `section_info.csv`)

`oh213_ish_combZ_energy.csv`: the default matrix as a region (acronym) x gene (symbol) table.
`gene_info.csv`: acronym, entrez_id, Allen gene_id, name, Cahoy 2008 cell type, number of coronal / sagittal sections.

ISH differs from AHBA microarray: fewer genes, most only sagittal; expression energy, not log2 intensity.
Source: AllenGeneDataset_19419.mat (Zenodo 4609603). Its geneInfo / structInfo / sectionInfo are MATLAB tables,
decoded from the file's __function_workspace__. Built by `{BUILT_BY}`.
""",
}


# ---------------------------------------------------------------- build

def build(conn_src=CONN_MAT, gene_src=GENE_MAT, graph=GRAPH, annot=ANNOT, write=True):
    C = loadmat(_src(conn_src))
    acr = np.array([str(np.asarray(a).ravel()[0]) for a in C['regionAcronyms'].ravel()])
    rs = C['RegionStruct'].ravel()
    regions = pd.DataFrame({
        'oh213_index': np.arange(len(acr)),
        'acronym': acr,
        'allen_id': [int(np.asarray(r['id']).ravel()[0]) for r in rs],
        'name': [str(np.asarray(r['name']).ravel()[0]) for r in rs],
        'color_hex': [str(np.asarray(r['color_hex_triplet']).ravel()[0]) for r in rs],
        'major_region': [str(np.asarray(r['MajorRegionName']).ravel()[0]) for r in rs],
        'oh2014_region_index': [int(np.asarray(r['OhRegionIndex']).ravel()[0]) for r in rs],
    })
    assert (regions.acronym == [str(np.asarray(r['acronym']).ravel()[0]) for r in rs]).all()

    conn = dict(
        W_ipsi=cell(C, 'Conn_W', 1), W_contra=cell(C, 'Conn_W', 2),
        p_ipsi=cell(C, 'Conn_p', 1), p_contra=cell(C, 'Conn_p', 2),
        dist_ipsi_mm=np.asarray(C['Dist_Matrix'][0, 0], float) / 1000,
        dist_contra_mm=np.asarray(C['Dist_Matrix'][0, 1], float) / 1000,
    )
    n = len(acr)
    assert all(v.shape == (n, n) for v in conn.values())
    p_th = float(np.asarray(C['p_th']).ravel()[0])

    # Expression: numeric arrays via loadmat, labels via the decoded MATLAB tables
    G = loadmat(_src(gene_src), variable_names=['GeneExpData'])['GeneExpData'][0, 0]  # 1x1 struct of 1x1 structs
    tabs = read_matlab_tables(gene_src)
    by_cols = {tuple(t.columns): t for t in tabs}
    gene_info = next(t for c, t in by_cols.items() if 'CahoyCellTypeName' in c)
    struct_info = next(t for c, t in by_cols.items() if 'color_hex_triplet' in c)
    section_info = next(t for c, t in by_cols.items() if 'plane_of_section_id' in c)
    assert (struct_info.acronym.to_numpy() == acr).all(), 'ISH regions are not in connectome order'
    assert (struct_info.id.astype(int).to_numpy() == regions.allen_id.to_numpy()).all()
    regions['division_label'] = struct_info.divisionLabel.to_numpy()
    expr = {}
    for variant in G.dtype.names:
        for meas in ('energy', 'density'):
            X = np.asarray(G[variant][0, 0][meas], dtype=np.float32)
            assert X.shape[0] == n
            expr[f'{variant}_{meas}'] = X
    assert expr['combZ_energy'].shape[1] == len(gene_info)
    assert expr['section_energy'].shape[1] == len(section_info)

    # CCFv3 centroids (one per hemisphere); the distance check tells which matches Dist_Matrix
    cen = centroids(read_nrrd(annot), regions.allen_id.tolist(), descendants(graph))
    regions = regions.merge(cen, on='allen_id', how='left')
    iu = np.triu_indices(n, 1)
    check = []
    for hemi in ('R', 'L'):
        xyz = regions[[f'ccf_{a}_{hemi}' for a in 'xyz']].to_numpy() / 1000
        D = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
        ok = np.isfinite(D[iu])
        d0 = conn['dist_ipsi_mm'][iu][ok]
        check.append(dict(hemisphere=hemi, n_pairs=int(ok.sum()), pearson_r=np.corrcoef(D[iu][ok], d0)[0, 1],
                          median_abs_err_mm=np.median(np.abs(D[iu][ok] - d0)), max_abs_err_mm=np.abs(D[iu][ok] - d0).max()))
    check = pd.DataFrame(check)

    # Per-region availability (the master table's per-modality columns)
    W = conn['W_ipsi']
    regions['sc_out_degree_ipsi'] = (W > 0).sum(1)
    regions['sc_in_degree_ipsi'] = (W > 0).sum(0)
    regions['sc_out_degree_ipsi_p05'] = ((W > 0) & (conn['p_ipsi'] < p_th)).sum(1)
    regions['ish_frac_genes_measured'] = np.isfinite(expr['combZ_energy']).mean(1)
    regions['has_sc'] = True
    regions['has_ish'] = regions.ish_frac_genes_measured > 0
    regions['has_ccf_centroid'] = regions.n_voxels_ccf > 0
    regions['has_fc'] = False  # no 213-region mouse FC yet (NI_seminar.md §6, FC options)
    regions['mapping_notes'] = np.where(regions.n_voxels_ccf == 0, 'Allen id has no voxels in CCFv3 2017', '')

    if write:
        for d in ('atlas', 'connectome', 'transcriptome'):
            (MOUSE / d).mkdir(exist_ok=True)
        for d, text in README.items():
            (MOUSE / d / 'README.md').write_text(text)
        regions.to_csv(MOUSE / 'atlas/oh213_alignment.csv', index=False)
        np.savez_compressed(MOUSE / 'connectome/oh213_connectome.npz', acronym=acr, p_threshold=p_th, **conn)
        np.savez_compressed(MOUSE / 'transcriptome/oh213_ish.npz', acronym=acr,
                            gene_acronym=gene_info.acronym.astype(str).to_numpy(),
                            gene_entrez=gene_info.entrez_id.astype(np.int64).to_numpy(),
                            section_id=section_info.section_id.astype(np.int64).to_numpy(), **expr)
        pd.DataFrame(expr['combZ_energy'], index=acr, columns=gene_info.acronym.astype(str)).rename_axis('acronym') \
            .to_csv(MOUSE / 'transcriptome/oh213_ish_combZ_energy.csv', float_format='%.5g')
        gene_info.to_csv(MOUSE / 'transcriptome/gene_info.csv', index=False)
        section_info.to_csv(MOUSE / 'transcriptome/section_info.csv', index=False)
        tables = paths.chapter_dir(6) / 'tables'
        tables.mkdir(exist_ok=True)
        check.to_csv(tables / 'centroid_check.csv', index=False)
    return regions, conn, expr, gene_info, section_info, check


def main():
    for p in (CONN_MAT, GENE_MAT, GRAPH, ANNOT):
        if not p.exists():
            sys.exit(f'{p} not found; run scripts/fetch_mouse_data.sh first')
    regions, conn, expr, gene_info, section_info, check = build()
    print(f'regions {len(regions)} · genes {len(gene_info)} · sections {len(section_info)}')
    print(regions.major_region.value_counts().to_string())
    print(check.to_string(index=False))


if __name__ == '__main__':
    main()
