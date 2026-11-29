"""Ch7 homology, step 1: mouse Oh 213 (right hemisphere) <-> human S456 right hemisphere, by homolog group.

Groups are the Common Hierarchical Atlas Level-2 regions for rodents (CHA; Nat Commun 2026, doi
10.1038/s41467-026-75837-5, Tables 1-2: mouse Allen acronyms <-> human FreeSurfer gyri / Brodmann areas), plus a few
subcortical extensions where S456 has a named nucleus with an exact Allen counterpart (tier 'ext'), and the cerebellum
as a division-level match only (tier 'division': S456 cerebellar parcels are data-driven, not lobules).

Mouse side: each Oh region gets at most one group (CHA acronyms; Oh's older names mapped: VISam = VISm; PTLp = today's
VISa + VISrl, which CHA puts in OCC_Lateral; VISpl -> OCC_Lateral). Unlisted regions stay unmatched (e.g. FRP, TEa,
CLA, EP, LS, OT, pons, medulla, most midbrain, cerebellar nuclei). Mouse regions are never merged (D6.1).

Human side (right hemisphere only, D7.8): Schaefer cortex parcels by voxel overlap with the Brodmann overlay
(overlay_brodmann_2mm_MNI.nii, same 2 mm grid; right hemisphere labels = 100 + BA), Brodmann areas pooled into groups,
majority group kept if it holds >= MIN_PURITY of the parcel's labelled voxels. Approximations (Brodmann cannot split
these): occipital BA17/18 -> medial, BA19 -> lateral; insula (BA13) split anterior / posterior at MNI y = 0; BA38 and
unlabelled parcels unmatched. Subcortex by CIT168 / HCP thalamus / hippocampus / amygdala names. Cerebellar parcels
(hemisphere 'B') all go to the division-level group. Each parcel is flagged for real AHBA samples (non-NaN in the
cerebellum-corrected per-donor tables, xspecies_inputs.ahba_donor_counts); the X fills the rest by mirror +
interpolation.

Outputs (homology/tables/): homology_mouse.csv (213 rows), homology_human.csv (S456 right hemisphere + cerebellum),
homology_groups.csv (group counts). Run from anywhere (main_env):
  python notebooks/NI_talk/07_cross_species/homology/scripts/build_homology.py
"""
import sys
from pathlib import Path

HOM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOM.parents[1]))  # NI_talk
sys.path.insert(0, str(HOM.parents[1] / '06_mouse_prediction/scripts'))
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import mouse_data as md  # noqa: E402
from _shared import paths  # noqa: E402

MIN_PURITY = 0.5
ATL = paths.DATA_ROOT / 'atlas_info'

# group -> (tier, mouse Oh acronyms, human Brodmann areas, human subcortical labels without the 'RH-' / 'RH_' prefix)
GROUPS = {
    'FRO_Prefrontal':   ('CHA', ['PL', 'ILA', 'ORBl', 'ORBm', 'ORBvl'], [8, 9, 10, 11, 25, 44, 45, 46, 47], []),
    'FRO_Premotor':     ('CHA', ['MOs'], [6], []),
    'FRO_Precentral':   ('CHA', ['MOp'], [4], []),
    'PAR':              ('CHA', ['SSp-bfd', 'SSp-ll', 'SSp-m', 'SSp-n', 'SSp-tr', 'SSp-ul', 'SSs'],
                         [1, 2, 3, 5, 7, 39, 40, 43], []),
    'TEM_Superior':     ('CHA', ['AUDp', 'AUDd', 'AUDv'], [21, 22, 41, 42], []),
    'TEM_Inferior':     ('CHA', ['ECT'], [20, 37], []),
    'TEM_Medial':       ('CHA', ['ENTl', 'ENTm', 'PERI', 'POST'], [28, 34, 35, 36], []),
    'OCC_Lateral':      ('CHA', ['VISl', 'VISal', 'PTLp', 'VISpl'], [19], []),
    'OCC_Medial':       ('CHA', ['VISp', 'VISam', 'VISpm'], [17, 18], []),
    'INS_Anterior':     ('CHA', ['AId', 'AIv', 'AIp'], ['13a'], []),
    'INS_Posterior':    ('CHA', ['GU', 'VISC'], ['13p'], []),
    'CIN_Anterior':     ('CHA', ['ACAd', 'ACAv'], [24, 32, 33], []),
    'CIN_Posterior':    ('CHA', ['RSPagl', 'RSPd', 'RSPv'], [23, 29, 30, 31], []),
    'OLF_Anterior':     ('CHA', ['MOB', 'AOB', 'AON'], [], []),
    'OLF_Piriform':     ('CHA', ['PIR'], [], []),
    'TEM_Hippocampus':  ('CHA', ['CA1', 'CA2', 'CA3', 'DG', 'SUBd', 'SUBv', 'PAR', 'PRE'], [], ['Hippocampus']),
    'TEM_Amygdala':     ('CHA', ['LA', 'BLA', 'BMA', 'PA', 'CEA', 'MEA', 'IA', 'AAA', 'COAa', 'COAp', 'PAA'], [],
                         ['Amygdala']),
    'BG_CaudoPutamen':  ('CHA', ['CP'], [], ['Pu', 'Ca']),
    'BG_Accumbens':     ('CHA', ['ACB'], [], ['NAC']),
    'BG_Pallidum':      ('CHA', ['GPe', 'GPi', 'SI', 'MA', 'BST', 'MS', 'NDB', 'TRS'], [], ['GPe', 'GPi', 'VeP', 'EXA']),
    'THL_Thalamus':     ('CHA', None, [], ['Pulvinar', 'Anterior', 'Medio_Dorsal', 'Ventral_Latero_Dorsal',
                                           'Central_Lateral-Lateral_Posterior-Medial_Pulvinar', 'Ventral_Anterior',
                                           'Ventral_Latero_Ventral', 'HN']),
    'THL_Hypothalamus': ('CHA', None, [], ['HTH', 'MN']),
    'HY_Subthalamic':   ('ext', ['STN'], [], ['STH']),
    'MB_SNc_VTA':       ('ext', ['SNc', 'VTA'], [], ['SNc_PBP_VTA']),
    'MB_SNr':           ('ext', ['SNr'], [], ['SNr']),
    'MB_RedNucleus':    ('ext', ['RN'], [], ['RN']),
    'CB_Cortex':        ('division', None, [], []),
}
DIVISION_GROUP = {'THL_Thalamus': 'Thalamus', 'THL_Hypothalamus': 'Hypothalamus', 'CB_Cortex': 'Cerebellar Cortex'}
DIVISION_EXCLUDE = {'THL_Hypothalamus': {'STN'}}


def mouse_table():
    reg = md.load(verbose=False)['regions']
    grp = {}
    for g, (_, acr, _, _) in GROUPS.items():
        if acr is None:
            members = reg.acronym[reg.major_region == DIVISION_GROUP[g]]
            acr = [a for a in members if a not in DIVISION_EXCLUDE.get(g, set())]
        for a in acr:
            assert a in set(reg.acronym), f'{a} is not an Oh region'
            assert a not in grp, f'{a} assigned twice'
            grp[a] = g
    t = reg[['oh213_index', 'acronym', 'allen_id', 'name', 'major_region']].copy()
    t['group'] = t.acronym.map(grp).fillna('none')
    t['tier'] = [GROUPS[g][0] if g != 'none' else 'none' for g in t.group]
    return t


def human_table():
    lab = pd.read_csv(ATL / 'atlas-4S456Parcels_dseg_reformatted_cbfix.csv')
    s0 = nib.load(ATL / 'atlas-4S456Parcels_space-MNI152NLin6Asym_dseg.nii.gz')
    br = nib.load(ATL / 'overlay_brodmann_2mm_MNI.nii')
    from nibabel.processing import resample_from_to
    s3 = nib.Nifti1Image(np.asarray(s0.dataobj).reshape(s0.shape[:3]), s0.affine)
    S = np.rint(resample_from_to(s3, br, order=0).get_fdata()).astype(int)  # nearest neighbour onto the BA grid
    B = np.asarray(br.dataobj).astype(int)
    ba2g = {}
    for g, (_, _, bas, _) in GROUPS.items():
        for b in bas:
            ba2g[b] = g
    sub2g = {s: g for g, (_, _, _, subs) in GROUPS.items() for s in subs}
    # real AHBA samples: donors with wells in the parcel (cerebellum-corrected per-donor tables, xspecies_inputs)
    import xspecies_inputs as xi
    n_donors = xi.ahba_donor_counts()
    sampled = n_donors > 0
    rows = []
    for i, r in lab.iterrows():
        if r.hemisphere not in ('R', 'B'):
            continue
        out = dict(s456_index=i, label=r.label, structure=r.structure, mni_x=r.mni_x, mni_y=r.mni_y, mni_z=r.mni_z,
                   ahba_sampled=bool(sampled[i]), n_donors=int(n_donors[i]), top_ba=np.nan, purity=np.nan, group='none')
        if r.structure == 'cortex':
            b = B[(S == r.id) & (B > 0)]
            b = b - 100 * (b > 100)  # right-hemisphere labels are 100 + BA
            if b.size:
                v, c = np.unique(b, return_counts=True)
                out['top_ba'] = int(v[c.argmax()])
                keys = [('13a' if r.mni_y >= 0 else '13p') if x == 13 else x for x in b]
                gs = pd.Series([ba2g.get(k, 'none') for k in keys]).value_counts(normalize=True)
                if gs.index[0] != 'none' and gs.iloc[0] >= MIN_PURITY:
                    out['group'], out['purity'] = gs.index[0], float(gs.iloc[0])
                else:
                    out['purity'] = float(gs.get(gs.index[0], np.nan))
        elif r.structure == 'cerebellum':
            out['group'] = 'CB_Cortex'
        else:
            out['group'] = sub2g.get(r.label[3:], 'none')
        rows.append(out)
    t = pd.DataFrame(rows)
    t['tier'] = [GROUPS[g][0] if g != 'none' else 'none' for g in t.group]
    return t


def main():
    m, h = mouse_table(), human_table()
    order = list(GROUPS)
    g = pd.DataFrame(dict(group=order, tier=[GROUPS[k][0] for k in order],
                          n_mouse=[int((m.group == k).sum()) for k in order],
                          n_human=[int((h.group == k).sum()) for k in order],
                          n_human_sampled=[int(((h.group == k) & h.ahba_sampled).sum()) for k in order]))
    g['matched'] = (g.n_mouse > 0) & (g.n_human > 0)
    ok = set(g.group[g.matched])
    m['matched'], h['matched'] = m.group.isin(ok), h.group.isin(ok)
    out = HOM / 'tables'
    m.to_csv(out / 'homology_mouse.csv', index=False)
    h.to_csv(out / 'homology_human.csv', index=False)
    g.to_csv(out / 'homology_groups.csv', index=False)
    print(g.to_string(index=False))
    print(f'\nmatched: mouse {m.matched.sum()}/213, human {h.matched.sum()}/{len(h)} '
          f'({(h.matched & h.ahba_sampled).sum()} with real AHBA samples); groups {len(ok)}')
    print('mouse matched by division:\n' + m[m.matched].major_region.value_counts().to_string())
    hc = h[h.structure == 'cortex']
    print(f'human RH cortex: {hc.matched.sum()}/200 matched; median group purity {hc.purity.median():.2f}; '
          f'unmatched top BA: {hc[~hc.matched].top_ba.value_counts().head(8).to_dict()}')


if __name__ == '__main__':
    main()
