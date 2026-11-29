"""Ch4 viewer: one self-contained HTML (data inline, filtering / colouring in the browser; Plotly from a CDN).

  figures/viewer/ch4_edge_viewer.html
Controls: target x split (FC / SC; random r42f0 / spatial s42f3), method (UMAP / PHATE), regions (all / cortex),
colour by (target, distance, focal-decay part / residual (FC), hierarchy G1 mean / |dG1|, AHBA PC1 mean, population
variability (across-subject SD), SC consensus, interhemispheric, kNN error per space, SMT / bilinear / decay / SMT-null
error (recalibrated, as H1), SMT gain over its spin null), subnetwork filter, edge class (short < 30 mm, long > 80 mm,
intra / interhemispheric, decay-explained, residual-dominated, worst 10% SMT error), training edges on / off.
Six panels: raw expression, PCA, bilinear, SMT embedding, SMT IG, SMT decoder (last layer). Errors only exist for held-out (test) edges.
Inputs: cache/edge_attrs_<TAG>.npz, cache/embed/<TAG>_<regions>_<space>_<method>.npz, tables/ch4_knn_readout_<TAG>.csv.

  python notebooks/NI_talk/04_connection_embeddings/scripts/export_viewer.py
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _shared import paths  # noqa: E402

CH4 = paths.chapter_dir(4)
SPLITS = {f'{t}_{sp}': f'{t}, {lab}' for t in ('FC', 'SC') for sp, lab in (('r42f0', 'random split (seed 42 fold 0)'), ('s42f3', 'spatial split (seed 42 fold 3)'))}
SPACES = ['raw', 'pca', 'bilinear', 'smt_emb', 'smt_ig', 'smt_head']
NAMES = {'raw': 'Gene expression (raw)', 'pca': 'Gene expression (PCA)', 'bilinear': 'Bilinear low-rank',
         'smt_emb': 'SMT embedding', 'smt_ig': 'SMT integrated gradients',
         'smt_head': 'SMT decoder (last layer)'}
METHODS, REGION_SETS = ['umap', 'phate'], ['all', 'cortex']
N_TRAIN = 4000
NETS = ['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'Default', 'Subcortical', 'Cerebellum']


def r3(a):
    a = np.asarray(a, dtype=np.float64)
    return [None if not np.isfinite(v) else round(float(v), 3) for v in a]


def split_payload(tag, rng):
    A = dict(np.load(CH4 / 'cache' / f'edge_attrs_{tag}.npz', allow_pickle=True))
    T = pd.read_csv(CH4 / 'tables' / f'ch4_knn_readout_{tag}.csv')
    test = A['split'] == 'test'
    views, used = {}, set()
    for method in METHODS:
        for rs in REGION_SETS:
            files = [CH4 / 'cache' / 'embed' / f'{tag}_{rs}_{s}_{method}.npz' for s in SPACES]
            if not all(f.exists() for f in files):
                continue
            sel = np.load(files[0])['sel']
            keep = test[sel] | np.isin(np.arange(len(sel)), rng.choice(np.flatnonzero(~test[sel]), min(N_TRAIN, (~test[sel]).sum()), replace=False))
            views[f'{method}|{rs}'] = {'sel': sel[keep], 'xy': {s: np.load(f)['xy'][keep] for s, f in zip(SPACES, files)}}
            used |= set(sel[keep].tolist())
    U = np.array(sorted(used))
    pos = {e: k for k, e in enumerate(U)}
    fc = A['y'].astype(np.float64)
    nan = np.full(len(fc), np.nan)

    def err(key):  # |error| after a 2-parameter recalibration on the held-out edges (as h1_variability.py)
        p = A[key].astype(np.float64)
        b, a0 = np.polyfit(p[test], fc[test], 1)
        return np.where(test, np.abs(fc - (a0 + b * p)), np.nan)
    e_smt = err('pred_smt_true')
    worst = np.zeros(len(fc))
    worst[test] = e_smt[test] >= np.quantile(e_smt[test], 0.9)
    attrs = {'fc': fc, 'distance': A['distance'], 'focal_decay': A.get('focal_decay', nan), 'focal_res': A.get('focal_res', nan),
             'g1_mean': A['g1_mean'], 'g1_diff': A['g1_diff'], 'pc1_mean': A['pc1_mean'], 'var_sd': A['var_sd'],
             'consensus': A.get('consensus', nan), 'inter': A['interhemispheric'].astype(float), 'err_smt': e_smt,
             'err_bil': err('pred_blr_true'), 'err_decay': err('pred_decay'), 'err_smt_null': err('pred_smt_null'),
             'gain_smt': err('pred_smt_null') - e_smt, 'worst': worst}
    for rs in REGION_SETS:
        for s in SPACES:
            key = f'knn_{rs}_{s}'
            if key in A:
                attrs[f'errknn_{rs}_{s}'] = np.abs(A[key].astype(np.float64) - fc)
    abs_res = np.abs(np.asarray(attrs['focal_res'], dtype=np.float64))
    if np.isfinite(abs_res).any():
        lo, hi = np.nanquantile(abs_res, [0.25, 0.75])
        attrs['decay_explained'], attrs['residual_dominated'] = (abs_res <= lo).astype(float), (abs_res >= hi).astype(float)
    else:
        attrs['decay_explained'] = attrs['residual_dominated'] = np.zeros(len(fc))
    pairs = A['pairs'][U]
    net_code = {n: k for k, n in enumerate(NETS)}
    nets = A['net_i'], A['net_j']
    out = {'label': SPLITS[tag], 'target': tag.split('_')[0], 'pairs': pairs.tolist(), 'test': test[U].astype(int).tolist(),
           'net_i': [net_code.get(n, -1) for n in nets[0][U]], 'net_j': [net_code.get(n, -1) for n in nets[1][U]],
           'attrs': {k: r3(np.asarray(v)[U]) for k, v in attrs.items()},
           'knn_r': {rs: {s: round(float(T[(T.edges == 'all') & (T.regions == rs) & (T.space == s)].knn_r.iloc[0]), 3)
                          for s in SPACES} for rs in REGION_SETS},
           'views': {k: {'idx': [pos[e] for e in v['sel']], 'xy': {s: r3(v['xy'][s].ravel()) for s in SPACES}}
                     for k, v in views.items()}}
    return out


HTML = r"""<!doctype html><html><head><meta charset="utf-8"><title>Ch4 Edge Viewer</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>body{font-family:Helvetica,Arial,sans-serif;margin:12px}label{margin-right:14px;font-size:14px}
select{font-size:14px;margin-left:4px}#plot{width:100%;height:560px}.note{color:#555;font-size:13px;margin:6px 0}</style>
</head><body><h3 style="margin:4px 0">Ch4 edge spaces: HCP FC and SC, held-out edges outlined</h3>
<div><label>Target · split<select id="split"></select></label><label>Method<select id="method"></select></label>
<label>Regions<select id="regions"><option value="all">all regions</option><option value="cortex">cortex only</option></select></label>
<label>Colour<select id="color"></select></label><label>Subnetwork<select id="net"></select></label>
<label>Edges<select id="cls"></select></label><label><input type="checkbox" id="train" checked> training edges</label></div>
<div class="note" id="note"></div><div id="plot"></div>
<script>
const D = __DATA__;
const SPACES = __SPACES__, NAMES = __NAMES__, NETS = __NETS__;
const COLORS = [['fc','Target (FC or SC)','div'],['distance','Distance (mm)','seq'],['focal_decay','Focal-decay part of FC','div'],
 ['focal_res','Focal-decay residual','div'],['g1_mean','Hierarchy: FC G1, mean of ends','div'],['g1_diff','Hierarchy: |ΔG1|','seq'],
 ['pc1_mean','AHBA PC1, mean of ends','div'],['var_sd','Population variability (across-subject SD)','seq'],['consensus','SC consensus fraction','seq'],
 ['inter','Interhemispheric','seq'],['errknn','Error: kNN in this space','err'],['err_smt','Error: SMT (recalibrated)','err'],
 ['err_bil','Error: bilinear (recalibrated)','err'],['err_decay','Error: distance decay (recalibrated)','err'],
 ['err_smt_null','Error: SMT spin null (recalibrated)','err'],['gain_smt','SMT gain over spin null','div']];
const CLASSES = [['all','all edges'],['short','short range (< 30 mm)'],['long','long range (> 80 mm)'],['intra','intrahemispheric'],
 ['inter','interhemispheric'],['decay_explained','decay-explained (|focal residual| low)'],['residual_dominated','residual-dominated (|focal residual| high)'],
 ['worst','worst 10% SMT error']];
const sel = id => document.getElementById(id);
function fill(id, opts){ sel(id).innerHTML = opts.map(([v,t]) => `<option value="${v}">${t}</option>`).join(''); }
fill('split', Object.keys(D).map(k => [k, D[k].label])); fill('color', COLORS.map(c => [c[0], c[1]]));
fill('cls', CLASSES); fill('net', [['all','all networks']].concat(NETS.flatMap((n,k) => [[`w${k}`,`within ${n}`],[`t${k}`,`touching ${n}`]])));
function methods(){ const ks = Object.keys(D[sel('split').value].views); return [...new Set(ks.map(k => k.split('|')[0]))]; }
function refreshMethods(){ const m = sel('method').value; fill('method', methods().map(x => [x, x.toUpperCase()]));
  if (methods().includes(m)) sel('method').value = m; }
function scale(kind){ if (kind==='div') return 'RdBu'; if (kind==='err') return [[0,'#1a9641'],[0.5,'#f7f7f7'],[1,'#2166ac']]; return 'Viridis'; }
function draw(){
  const S = D[sel('split').value], rs = sel('regions').value, view = S.views[sel('method').value + '|' + rs];
  if (!view){ sel('note').textContent = 'No embedding cached for this combination.'; Plotly.purge('plot'); return; }
  const cdef = COLORS.find(c => c[0] === sel('color').value), net = sel('net').value, cls = sel('cls').value, showTrain = sel('train').checked;
  const A = S.attrs, idx = view.idx, n = idx.length, keep = new Array(n), traces = [];
  for (let p = 0; p < n; p++){ const e = idx[p], ni = S.net_i[e], nj = S.net_j[e];
    let ok = true;
    if (net !== 'all'){ const k = +net.slice(1); ok = net[0]==='w' ? (ni===k && nj===k) : (ni===k || nj===k); }
    if (ok && cls !== 'all'){ const d = A.distance[e];
      ok = cls==='short' ? d < 30 : cls==='long' ? d > 80 : cls==='intra' ? A.inter[e]===0 : cls==='inter' ? A.inter[e]===1 : A[cls][e]===1; }
    keep[p] = ok; }
  SPACES.forEach((s, c) => {
    const ckey = cdef[0]==='errknn' ? `errknn_${rs}_${s}` : cdef[0];
    const vals = A[ckey] || [];
    let vmax = 0; for (let p = 0; p < n; p++){ const v = vals[idx[p]]; if (v !== null && v !== undefined && keep[p]) vmax = Math.max(vmax, Math.abs(v)); }
    [0, 1].forEach(isTest => {
      if (!isTest && !showTrain) return;
      const x = [], y = [], col = [], txt = [], gx = [], gy = [], gt = [];
      for (let p = 0; p < n; p++){ const e = idx[p]; if (!keep[p] || S.test[e] !== isTest) continue;
        const v = vals[e], t = `edge ${S.pairs[e][0]}–${S.pairs[e][1]}<br>${S.target} ${A.fc[e]}<br>${cdef[1]}: ${v}`;
        if (v === null || v === undefined){ gx.push(view.xy[s][2*p]); gy.push(view.xy[s][2*p+1]); gt.push(t); continue; }
        x.push(view.xy[s][2*p]); y.push(view.xy[s][2*p+1]); col.push(v); txt.push(t); }
      const axes = {xaxis:'x'+(c+1), yaxis:'y'+(c+1)};
      if (gx.length) traces.push({type:'scattergl', mode:'markers', x:gx, y:gy, text:gt, hoverinfo:'text', ...axes, showlegend:false,
        marker:{color:'#d0d0d0', size:isTest?5:3, opacity:isTest?0.6:0.3}});  // no value for this colour (e.g. errors on training edges)
      const sym = cdef[2]==='div' && !(cdef[0]==='fc' && S.target==='SC');
      const unit = sym ? {cmin:-vmax, cmax:vmax} : {cmin:0, cmax:vmax || 1};
      traces.push({type:'scattergl', mode:'markers', x, y, text:txt, hoverinfo:'text', ...axes, showlegend:false,
        marker:{color:col, colorscale:sym ? 'RdBu' : scale(cdef[2]==='div' ? 'seq' : cdef[2]), reversescale:sym, ...unit, size:isTest?6:3, opacity:isTest?0.95:0.35,
        line:{width:isTest?0.5:0, color:'black'}, showscale:(c===SPACES.length-1 && isTest===1), colorbar:{title:cdef[1].split(':')[0], len:0.8}}});
    }); });
  const layout = {grid:{rows:1, columns:SPACES.length, pattern:'independent'}, height:540, margin:{t:60,l:10,r:10,b:10},
    annotations: SPACES.map((s, c) => ({text:`${NAMES[s]}<br>kNN r ${S.knn_r[rs][s]}`, showarrow:false, x:(c+0.5)/SPACES.length, y:1.12, xref:'paper', yref:'paper', font:{size:13}}))};
  SPACES.forEach((s, c) => { layout['xaxis'+(c+1)] = {visible:false}; layout['yaxis'+(c+1)] = {visible:false}; });
  sel('note').textContent = `${S.label}; ${keep.filter(Boolean).length} of ${n} edges shown; colour: ${cdef[1]}` + (cdef[2]==='err' ? ' (green = correct, blue = wrong; held-out edges only)' : '');
  Plotly.react('plot', traces, layout);
}
['split','method','regions','color','net','cls','train'].forEach(id => sel(id).addEventListener('change', () => { if (id==='split') refreshMethods(); draw(); }));
refreshMethods(); draw();
</script></body></html>"""


def main(a):
    rng = np.random.default_rng(0)
    data = {tag: split_payload(tag, rng) for tag in SPLITS if (CH4 / 'cache' / f'edge_attrs_{tag}.npz').exists()}
    html = (HTML.replace('__DATA__', json.dumps(data, separators=(',', ':')))
            .replace('__SPACES__', json.dumps(SPACES)).replace('__NAMES__', json.dumps(NAMES)).replace('__NETS__', json.dumps(NETS)))
    out = CH4 / 'figures' / 'viewer' / 'ch4_edge_viewer.html'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    print(f'wrote {out} ({out.stat().st_size / 1e6:.1f} MB; splits: {", ".join(data)})')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    main(p.parse_args())
