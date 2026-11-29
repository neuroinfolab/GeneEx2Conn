"""Ch6: pull Allen Mouse Brain Atlas ISH unionized at the Gozzi FC ROIs, for the human-gene orthologs.

For each mouse gene that is the 1:1 MGI ortholog of a human `0.2` gene, and each plane (coronal, sagittal):
abagen.mouse.get_unionization_from_gene(acronym, plane, structures=<81 ROI Allen ids>, attributes=expression_energy,
average=False) -> one row per (section dataset, structure). One gene per call: abagen's API helper does not page, so
batched queries could be truncated silently at the API's default page size.

Output (resumable; a requeued job skips genes already done):
  cache/ish_unionize/<plane>/<gene>.csv     experiment_id, structure_id, expression_energy  (empty file = no data)
  cache/ish_unionize/manifest.json          date, gene count, planes, ROI ids, abagen version
Network-bound, light CPU: run as a CPU job (pull_mouse_ish.sbatch) or, for a smoke test, with --max-genes 10.

  python notebooks/NI_talk/07_cross_species/scripts/pull_mouse_ish.py [--workers 6] [--max-genes N]
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '06_mouse_prediction/scripts'))  # Ch6 mouse data layer
import pandas as pd  # noqa: E402

import mouse_data as md  # noqa: E402
from _shared import paths  # noqa: E402

CH = paths.chapter_dir(6)
OUT = CH / 'cache/ish_unionize'
PLANES = ('coronal', 'sagittal')
HUMAN_LIST = paths.REPO_ROOT / 'data/enigma/gene_lists/stable_r0.2_schaefer_400.txt'


def ortholog_genes():
    """Human 0.2 genes with a 1:1 mouse ortholog -> DataFrame(human_symbol, mouse_symbol)."""
    hom = md.load_homology(verbose=False)
    o2o = hom[hom.one_to_one].drop_duplicates('human_symbol')[['human_symbol', 'mouse_symbol']]
    human = pd.read_csv(HUMAN_LIST, header=None)[0].astype(str)
    return o2o[o2o.human_symbol.isin(set(human))].drop_duplicates('mouse_symbol').reset_index(drop=True)


def roi_ids():
    rois = pd.read_csv(CH / 'tables/fc_rois_right.csv')
    return rois.ID_ALLEN.astype(int).tolist()


def fetch(gene, plane, ids, retries=4):
    from abagen.mouse import get_unionization_from_gene
    path = OUT / plane / f'{gene}.csv'
    for k in range(retries):
        try:
            # one-element list: abagen then quotes the acronym ($in'..'); a bare $eq fails for symbols with '-' or a
            # leading digit (e.g. H2-Oa, 1600014C10Rik)
            df = get_unionization_from_gene(acronym=[gene], slicing_direction=plane, structures=ids,
                                            attributes='expression_energy', average=False)
            df.reset_index()[['experiment_id', 'structure_id', 'expression_energy']].to_csv(path, index=False)
            return gene, plane, len(df)
        except ValueError as e:  # abagen raises ValueError when the API returns no rows (no dataset in this plane)
            if 'returned no results' in str(e):
                path.write_text('')
                return gene, plane, 0
            err = e
        except Exception as e:  # network hiccup: back off and retry
            err = e
        time.sleep(2 ** k)
    raise RuntimeError(f'{gene} {plane}: {err}')


def main(workers, max_genes):
    import abagen
    genes = ortholog_genes()
    if max_genes:
        genes = genes.head(max_genes)
    ids = roi_ids()
    for plane in PLANES:
        (OUT / plane).mkdir(parents=True, exist_ok=True)
    todo = [(g, p) for g in genes.mouse_symbol for p in PLANES if not (OUT / p / f'{g}.csv').exists()]
    print(f'{len(genes)} genes x {len(PLANES)} planes; {len(todo)} to fetch; {len(ids)} ROIs; {workers} workers', flush=True)
    t0, done, failed = time.time(), 0, []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch, g, p, ids): (g, p) for g, p in todo}
        for f in as_completed(futs):
            try:
                f.result()
            except RuntimeError as e:
                failed.append(str(e))
            done += 1
            if done % 500 == 0 or done == len(todo):
                print(f'  {done}/{len(todo)} in {time.time() - t0:.0f} s ({len(failed)} failed)', flush=True)
    genes.to_csv(OUT / 'genes.csv', index=False)
    (OUT / 'manifest.json').write_text(json.dumps(dict(
        date=str(date.today()), script='scripts/pull_mouse_ish.py', abagen=abagen.__version__, n_genes=len(genes),
        planes=PLANES, attribute='expression_energy', roi_allen_ids=ids, failed=failed), indent=1))
    if failed:
        print('FAILED (rerun to retry):', *failed[:20], sep='\n  ')
        sys.exit(1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--max-genes', type=int, default=0)
    a = ap.parse_args()
    main(a.workers, a.max_genes)
