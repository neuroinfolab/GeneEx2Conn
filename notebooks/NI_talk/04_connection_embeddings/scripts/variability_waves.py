"""Ch4 H1: population "waves" over the most variable edges, as an interactive viewer (CPU, ~1 min per target).

The full, symmetric population connectome of overview panel B (network order, FC RdBu_r / SC viridis) is always the base:
the ~80% of edges we predict well. The top-q most variable edges (default 20%) are overlaid in native units, population
value + SD x (blended subject deviation z), so they flicker around their population value while the rest stays still.
Flipped view: the bottom 50% (most stable edges, what we predict well) overlaid the same way; they barely move.
All-edges view: every edge moves with its subject (the middle 30% is stored only for this view).
Alternate colouring: deviation from the population (x - population, target units, RdBu_r) over a muted base, on one
scale for both edge sets. Subjects are put on a smooth closed
path (angle on the first two PCs of their deviations; the PCs only order subjects, values are never reconstructed) and
the browser blends neighbours along it with a circular Gaussian (width = slider), so shared fluctuations sweep through as
waves; width 0 steps through single subjects. A visual device, not a trajectory: "population modes of deviation".

  python notebooks/NI_talk/04_connection_embeddings/scripts/variability_waves.py [--targets FC SC] [--top 0.20]
  -> figures/viewer/ch4_variability_waves_<T>.html   (one per target; ~90 MB, self-contained: variable edges int8, the rest 4-bit)
"""
import argparse
import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import paths  # noqa: E402
import runs  # noqa: E402
import h1_smt_figures as hf  # noqa: E402  (population, region_info, network_order, NET_COLORS)

import matplotlib as mpl  # noqa: E402
import numpy as np  # noqa: E402
from data.data_load import qsirecon_sc_dir  # noqa: E402

CH4 = paths.chapter_dir(4)
OUT = CH4 / 'figures' / 'viewer'
Q = 40  # int8 quantisation: z * Q, clipped to +-3.15


def individual(target):
    measure = runs.TARGETS[target]
    base = hf.IND_FC if target == 'FC' else qsirecon_sc_dir('S456', measure)
    tri = np.load(f'{base}/upper_triangle_index_map.npy', allow_pickle=True).item()
    return np.load(f'{base}/connectomes_upper.npy', mmap_mode='r'), tri


def load_cols(ind, cols):
    order = np.argsort(cols)  # read the memmap in column order
    X = np.asarray(ind[:, cols[order]], dtype=np.float32)
    return X[:, np.argsort(order)]


def pack4(Z):
    """z -> 4-bit codes (step 0.5, clipped to +-3.5; code 7 = 0), two per byte (stable edges barely move, so this is
    invisible in native units and halves the file)."""
    c = (np.clip(np.round(Z * 2), -7, 7) + 7).astype(np.uint8).ravel()
    if len(c) % 2:
        c = np.append(c, 7)
    return (c[0::2] | (c[1::2] << 4)).astype(np.uint8)


GRID = {'sag': ((-118, 82), (-84, 88)), 'axi': ((-80, 80), (-118, 82))}  # (horizontal, vertical) mm ranges: sagittal y/z, axial x/y
N_BRAIN = 1500  # lines on the glass brain: the most variable edges (variable / all views) or the strongest stable edges


def silhouettes(C):
    """Glass-brain outlines (sagittal y-z, axial x-y) at 1 mm from fsaverage5 pial vertices plus 12 mm disks around every
    parcel centre (adds subcortex and cerebellum); 0 outside, 1 inside, 2 outline."""
    from nilearn import datasets, surface
    from scipy import ndimage
    fs = datasets.fetch_surf_fsaverage('fsaverage5')
    V = np.vstack([surface.load_surf_mesh(fs[f'pial_{h}'])[0] for h in ('left', 'right')])
    out = {}
    for view, (hr, vr), (ih, iv) in (('sag', GRID['sag'], (1, 2)), ('axi', GRID['axi'], (0, 1))):
        W, H = hr[1] - hr[0], vr[1] - vr[0]
        m = np.zeros((H, W), bool)
        for P, rad in ((V, 0), (C, 12)):
            u = np.clip(np.round(P[:, ih] - hr[0]).astype(int), 0, W - 1)
            v = np.clip(np.round(vr[1] - P[:, iv]).astype(int), 0, H - 1)
            if rad == 0:
                m[v, u] = True
            else:
                yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
                disk = xx ** 2 + yy ** 2 <= rad ** 2
                for a, b in zip(v, u):
                    y0, x0 = max(a - rad, 0), max(b - rad, 0)
                    m[y0:a + rad + 1, x0:b + rad + 1] |= disk[y0 - a + rad:min(a + rad + 1, H) - a + rad, x0 - b + rad:min(b + rad + 1, W) - b + rad]
        m = np.pad(m, 8)
        m = ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=4))[8:-8, 8:-8]  # pad so closing keeps edge-touching parts
        edge = m & ~ndimage.binary_erosion(m, iterations=1)
        out[view] = dict(w=W, h=H, h0=hr[0], v1=vr[1], mask=(m.astype(np.uint8) + edge.astype(np.uint8)))
    return out


def build(target, top, stable):
    Y, SD = hf.population(target)
    L, N, C = hf.region_info()
    ind, tri = individual(target)
    o = hf.network_order(N)
    pos = np.empty(len(o), int)
    pos[o] = np.arange(len(o))  # parcel -> display index
    pairs = np.array(list(tri.keys()))
    cols = np.array(list(tri.values()))
    sd = SD[pairs[:, 0], pairs[:, 1]]
    ok = np.isfinite(sd) & (sd > 0)
    hi_thr, lo_thr = np.quantile(sd[ok], [1 - top, stable])
    sets = {'variable': np.flatnonzero(ok & (sd >= hi_thr)), 'stable': np.flatnonzero(ok & (sd <= lo_thr)),
            'middle': np.flatnonzero(ok & (sd > lo_thr) & (sd < hi_thr))}  # middle: only drawn in the 'all edges' view
    X = {k: load_cols(ind, cols[v]) for k, v in sets.items()}
    keep = np.logical_and.reduce([np.isfinite(x).all(1) for x in X.values()])
    Z = {k: (X[k][keep] - X[k][keep].mean(0)) / sd[sets[k]] for k in sets}
    # subject path from the variable edges' deviations (PCs order subjects only)
    Zc = Z['variable'] - Z['variable'].mean(0)
    U, S, _ = np.linalg.svd(Zc, full_matrices=False)
    pc = U[:, :2] * S[:2]
    path = np.argsort(np.arctan2(pc[:, 1], pc[:, 0]))
    ev = (S ** 2 / (S ** 2).sum())[:2]
    b64 = lambda x: base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()  # noqa: E731
    edge_sets = {}
    for k, idx in sets.items():
        a, b = pos[pairs[idx, 0]], pos[pairs[idx, 1]]
        z = Z[k][path]
        edge_sets[k] = dict(n_edge=int(len(idx)), a=b64(a.astype(np.uint16)), b=b64(b.astype(np.uint16)),
                            y=b64(Y[pairs[idx, 0], pairs[idx, 1]].astype(np.float32)), sd=b64(sd[idx].astype(np.float32)),
                            sd_med=float(np.median(sd[idx])), sd_thr=float(hi_thr if k == 'variable' else lo_thr),
                            **({'z': b64(np.clip(np.round(z * Q), -127, 127).astype(np.int8)), 'enc': 'int8', 'q': Q} if k == 'variable'
                               else {'z': b64(pack4(z)), 'enc': 'pack4', 'q': 2}))
    Yo = Y[np.ix_(o, o)].astype(np.float32)
    np.fill_diagonal(Yo, 0)
    cmap, lo, hi = ('RdBu_r', -0.8, 0.8) if target == 'FC' else ('viridis', 0.0, float(np.nanquantile(Yo[np.triu_indices(len(o), 1)], 0.99)))
    pop_idx = np.clip(np.round((np.nan_to_num(Yo) - lo) / (hi - lo) * 255), 0, 255).astype(np.uint8)
    lut = lambda name: (mpl.colormaps[name](np.linspace(0, 1, 256))[:, :3] * 255).round().astype(np.uint8)  # noqa: E731
    No = N[o]
    bars = [[n, int(np.flatnonzero(No == n)[0]), int((No == n).sum())] for n in hf.NET_ORDER if (No == n).any()]
    # glass brain: parcel centres in display order, outlines, line subsets (indices into each edge set)
    Co = np.asarray(C, float)[o]
    sil = silhouettes(Co)
    br_var = np.argsort(sd[sets['variable']])[::-1][:N_BRAIN]
    br_stab = np.argsort(Y[pairs[sets['stable'], 0], pairs[sets['stable'], 1]])[::-1][:N_BRAIN]  # strongest stable edges = backbone
    brain = dict(xyz=b64(Co.astype(np.float32)), net=[str(x) for x in No],
                 sil={k: dict(w=v['w'], h=v['h'], h0=v['h0'], v1=v['v1'], mask=b64(v['mask'])) for k, v in sil.items()},
                 var=b64(br_var.astype(np.uint16)), stab=b64(br_stab.astype(np.uint16)))
    meta = dict(target=target, top=top, stable=stable, n_sub=int(len(path)), n_reg=int(len(o)), n_all=int(ok.sum()),
                lo=lo, hi=hi, cmap=cmap, ev=[float(e) for e in ev], bars=bars, colors=hf.NET_COLORS,
                dev_lim=float(round(4 * hi_thr, 2)))
    return dict(meta=meta, sets=edge_sets, brain=brain, pop=b64(pop_idx), lut_native=b64(lut(cmap)), lut_dev=b64(lut('RdBu_r')),
                pc=b64((pc[path] / np.abs(pc).max()).astype(np.float32)))


def main(a):
    OUT.mkdir(parents=True, exist_ok=True)
    tpl = (Path(__file__).resolve().parent / 'variability_waves.html').read_text()
    for t in a.targets:
        d = build(t, a.top, a.stable)
        out = OUT / f'ch4_variability_waves_{t}.html'
        out.write_text(tpl.replace('/*__DATA__*/null', json.dumps(d)))
        m = d['meta']
        v, st = d['sets']['variable'], d['sets']['stable']
        print(f"{t}: {m['n_sub']} subjects; variable {v['n_edge']} edges (top {a.top:.0%}, SD >= {v['sd_thr']:.3g}), "
              f"stable {st['n_edge']} (bottom {a.stable:.0%}, SD <= {st['sd_thr']:.3g}); "
              f"PC1/PC2 {m['ev'][0]:.1%}/{m['ev'][1]:.1%}; {out.stat().st_size / 1e6:.1f} MB -> {out}", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--targets', nargs='+', default=['FC', 'SC'])
    p.add_argument('--top', type=float, default=0.20, help='most variable fraction (overlay)')
    p.add_argument('--stable', type=float, default=0.50, help='most stable fraction (flipped view)')
    main(p.parse_args())
