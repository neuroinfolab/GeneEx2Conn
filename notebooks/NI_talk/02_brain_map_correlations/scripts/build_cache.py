"""Ch2 step 1: put our HCP-YA / AHBA matrices and the Hansen 2023 modalities into one aligned S400 cache.

Ours (fitted/analysed): FC, SC (log1p(count)/max) and CGE (AHBA S456 gene_list='0.2'), cortex only
(first 400 S456 parcels = Schaefer-400, 7-Networks order).
Hansen (reference + check): data/hansen_many_networks/Schaefer400/*.npy, GitHub tag v1.0.0.
CGE forms, all cached: CGE_pca (correlation of the 95%-variance PC scores, i.e. the transcriptome_PCA_95var input
of the `cge` model; default), CGE_zscore (genes z-scored across regions, as Hansen), CGE_raw. `CGE` = the --cge choice.
Parcel order is asserted label by label against Hansen's Schaefer400_7Networks_order_info.txt (D0.1).

Writes cache/modalities_S400.npz (name -> 400x400 float64, diagonal as shipped) and
cache/modalities_S400.json (per-matrix source, units, construction; plus labels and provenance).

  python notebooks/NI_talk/02_brain_map_correlations/scripts/build_cache.py [--cge pca|zscore|raw]
"""
import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402

from _shared import paths  # noqa: E402
from _shared import data as sd  # noqa: E402

CH = paths.chapter_dir(2)
HANSEN_DIR = paths.REPO_ROOT / 'data/hansen_many_networks'
HANSEN_REF = 'netneurolab/hansen_many_networks@v1.0.0 (8b45cb4a34), data/Schaefer400'

OURS = {
    'FC': dict(units='Pearson r', source='HCP-YA (HCP1200) group-mean FC',
               how="load_connectome('S456', dataset='HCP', measure='FC', omit_subcortical=True)"),
    'SC': dict(units='log(1+count)/max', source='HCP-YA (HCP1200) DTI streamline counts',
               how="load_connectome('S456', dataset='HCP', measure='SC', omit_subcortical=True)"),
}
_AHBA = "AHBA S456 mean (mirror_interpolate), gene_list='0.2'"
CGE_FORMS = {  # --cge choice -> (cache key, load_cge kwargs, construction)
    'pca': ('CGE_pca', dict(run_PCA='95var'),
            "corrcoef of 95%-variance PC scores fit on the 400 cortical regions (load_cge(run_PCA='95var')); "
            "= transcriptome_PCA_95var input of the cge model"),
    'zscore': ('CGE_zscore', dict(zscore=True), 'corrcoef of genes z-scored across the 400 cortical regions (load_cge(zscore=True))'),
    'raw': ('CGE_raw', dict(), 'corrcoef of raw regional profiles (load_cge()); mostly positive'),
}
# cache name -> (Hansen file stem, units, construction)
HANSEN = {
    'receptor': ('receptor_similarity', 'Pearson r', '18 PET receptor/transporter maps, r of z-scored profiles'),
    'laminar': ('laminar_similarity', 'partial r', 'BigBrain intensity profiles, partial r controlling mean intensity'),
    'metabolic': ('metabolic_connectivity', 'r', 'dynamic FDG-PET, correlation of regional time series'),
    'MEG': ('electrophysiological_connectivity', 'AEC PC1 score', 'HCP MEG orthogonalised AEC, 6 bands, PC1'),
    'hansen_CGE': ('gene_coexpression', 'Pearson r', 'AHBA via abagen (stable genes), r of z-scored profiles'),
    'hansen_FC': ('haemodynamic_connectivity', 'Pearson r', 'HCP resting-state fMRI FC'),
    'hansen_SC': ('consensusSC_wei', 'weighted', 'group-consensus DWI tractography, weighted'),
    'hansen_SC_bin': ('consensusSC', 'binary', 'group-consensus DWI tractography, binary'),
}


def hansen_labels():
    lines = (HANSEN_DIR / 'parcellation_files/Schaefer400_7Networks_order_info.txt').read_text().splitlines()
    return [l.strip() for l in lines[::2] if l.strip()]


def main(cge):
    (CH / 'cache').mkdir(exist_ok=True)
    at = sd.atlas('cortex')
    ours_labels = at['label_7network'].tolist()
    theirs = hansen_labels()
    assert theirs == ours_labels, 'Hansen Schaefer-400 order does not match S456 rows 0-399'

    mats = {'FC': sd.load_hcp('FC', 'cortex'), 'SC': sd.load_hcp('SC', 'cortex')}
    meta = {k: dict(origin='ours', **v) for k, v in OURS.items()}
    for form, (key, kw, how) in CGE_FORMS.items():
        mats[key] = sd.load_cge('cortex', **kw)
        meta[key] = dict(origin='ours', units='Pearson r', source=_AHBA, how=how)
    key = CGE_FORMS[cge][0]
    mats['CGE'] = mats[key]
    meta['CGE'] = dict(meta[key], alias_of=key)
    for name, (stem, units, how) in HANSEN.items():
        mats[name] = np.load(HANSEN_DIR / f'Schaefer400/{stem}.npy')
        meta[name] = dict(origin='hansen', units=units, source=f'{HANSEN_REF}/{stem}.npy', how=how)

    for name, M in mats.items():
        assert M.shape == (400, 400), (name, M.shape)
        assert np.allclose(M, M.T, equal_nan=True), f'{name} not symmetric'
        off = M[~np.eye(400, dtype=bool)]
        meta[name].update(n_nan=int(np.isnan(M).sum()), frac_zero_offdiag=round(float(np.mean(off == 0)), 4),
                          offdiag_range=[round(float(np.nanmin(off)), 4), round(float(np.nanmax(off)), 4)])

    np.savez_compressed(CH / 'cache/modalities_S400.npz', **mats)
    sha = subprocess.run(['git', '-C', str(paths.REPO_ROOT), 'rev-parse', '--short', 'HEAD'],
                         capture_output=True, text=True).stdout.strip()
    sidecar = dict(script='scripts/build_cache.py', date=str(date.today()), git=sha,
                   parcellation='Schaefer-400 7-Networks = S456 rows 0-399 (label order asserted vs Hansen)',
                   labels=ours_labels, networks=at['network_label'].tolist(),
                   hemisphere=at['hemisphere'].tolist(), cge_form=cge, matrices=meta)
    (CH / 'cache/modalities_S400.json').write_text(json.dumps(sidecar, indent=2))
    for name, m in meta.items():
        print(f"{name:14s} {m['origin']:7s} range {m['offdiag_range']}  zeros {m['frac_zero_offdiag']:.3f}  nan {m['n_nan']}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cge', default='pca', choices=list(CGE_FORMS), help='which CGE form is cached as `CGE` (default: pca)')
    main(ap.parse_args().cge)
