"""Ch6 step 1: inspect every raw mouse file and write what is actually inside to tables/raw_inventory.md.

Checks the data, not the papers: variable names, shapes, dtypes, NaN / zero fractions, and the first few labels.
MATLAB files are read with scipy.io (v5-v7.2) or h5py (v7.3). MATLAB `table` objects (structInfo, geneInfo in the
GCEA files) are opaque MCOS objects to both readers; they are reported as such, and the builder falls back to
the label arrays and the Oh 2014 supplement.

Run from anywhere in main_env (CPU, < 1 min):
  python notebooks/NI_talk/06_mouse_prediction/scripts/inspect_raw.py
"""
import gzip
import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np  # noqa: E402

from _shared import paths  # noqa: E402

RAW = paths.DATA_ROOT / 'mouse/raw'
OUT = paths.chapter_dir(6) / 'tables/raw_inventory.md'


def describe_array(a):
    a = np.asarray(a)
    s = f'{a.dtype} {a.shape}'
    if a.dtype.kind in 'fiu' and a.size:
        f = a.astype(float)
        fin = np.isfinite(f)
        s += f' · NaN {1 - fin.mean():.3f}'
        if fin.any():
            v = f[fin]
            s += f' · zero {np.mean(v == 0):.3f} · min {v.min():.4g} · median {np.median(v):.4g} · max {v.max():.4g}'
            if a.ndim == 2 and a.shape[0] == a.shape[1]:
                s += f' · symmetric {np.allclose(np.nan_to_num(f), np.nan_to_num(f.T))}'
    elif a.dtype.kind in 'UO' and a.size:
        flat = [str(x) for x in a.ravel()[:6]]
        s += f' · first {flat}'
    return s


def walk_scipy(obj, name, lines, depth=0):
    pad = '  ' * depth
    if isinstance(obj, np.ndarray) and obj.dtype.names:  # MATLAB struct
        lines.append(f'{pad}- `{name}`: struct {obj.shape}, fields {list(obj.dtype.names)}')
        if obj.size:
            for fld in obj.dtype.names:
                walk_scipy(obj.ravel()[0][fld], f'{name}.{fld}', lines, depth + 1)
    elif isinstance(obj, np.ndarray) and obj.dtype == object:  # cell array
        lines.append(f'{pad}- `{name}`: cell {obj.shape}')
        if obj.size and all(isinstance(x, np.ndarray) for x in obj.ravel()):
            if all(x.dtype.kind in 'U' for x in obj.ravel()):
                lines.append(f'{pad}  strings, first {[str(x.ravel()[0]) if x.size else "" for x in obj.ravel()[:6]]}')
            else:
                for idx in np.ndindex(obj.shape):
                    if len(lines) > 400:
                        break
                    walk_scipy(obj[idx], f'{name}{{{",".join(str(i + 1) for i in idx)}}}', lines, depth + 1)
    elif type(obj).__name__ == 'MatlabOpaque':
        lines.append(f'{pad}- `{name}`: MATLAB opaque object (e.g. `table`); not readable with scipy')
    else:
        lines.append(f'{pad}- `{name}`: {describe_array(obj)}')


def inspect_mat(p):
    lines = []
    try:
        from scipy.io import loadmat, whosmat
        lines.append('format: MATLAB v5-v7.2 (scipy.io)')
        try:
            lines.append('whos: ' + ', '.join(f'{n} {s} {c}' for n, s, c in whosmat(p)))
        except TypeError:  # whosmat cannot size MATLAB objects (tables); loadmat still reads the arrays
            lines.append('whos: unavailable (file holds MATLAB objects, e.g. tables in __function_workspace__)')
        m = loadmat(p, squeeze_me=False)
        for k, v in m.items():
            if not k.startswith('__'):
                walk_scipy(v, k, lines)
    except NotImplementedError:
        import h5py
        lines.append('format: MATLAB v7.3 / HDF5 (h5py)')
        with h5py.File(p, 'r') as h:
            def visit(name, obj):
                if isinstance(obj, h5py.Dataset) and not name.startswith('#'):
                    cls = obj.attrs.get('MATLAB_class', b'').decode() if 'MATLAB_class' in obj.attrs else ''
                    lines.append(f'- `{name}`: {cls} {obj.dtype} {obj.shape}')
            h.visititems(visit)
    return lines


def inspect_xlsx(p):
    """Sheet names and dimensions without openpyxl (not in main_env): read the workbook XML directly."""
    import re
    lines = []
    with zipfile.ZipFile(p) as z:
        wb = z.read('xl/workbook.xml').decode()
        names = re.findall(r'<sheet [^>]*name="([^"]+)"', wb)
        for i, nm in enumerate(names, 1):
            try:
                x = z.read(f'xl/worksheets/sheet{i}.xml')[:4000].decode(errors='ignore')
                dim = re.search(r'<dimension ref="([^"]+)"', x)
                lines.append(f'- sheet `{nm}`: range {dim.group(1) if dim else "?"}')
            except KeyError:
                lines.append(f'- sheet `{nm}`')
    return lines


def inspect_text(p, n=3):
    opener = gzip.open if p.suffix == '.gz' else open
    with opener(p, 'rt', errors='ignore') as fh:
        head = [next(fh, '').rstrip('\n')[:300] for _ in range(n)]
    return ['```'] + head + ['```']


def main():
    if not RAW.exists():
        sys.exit(f'{RAW} not found; run scripts/fetch_mouse_data.sh first')
    out = ['# Raw mouse files: inventory', '', f'Generated by `scripts/inspect_raw.py` from `{RAW}`.', '']
    for p in sorted(x for x in RAW.rglob('*') if x.is_file()):
        out += [f'## `{p.relative_to(RAW)}` ({p.stat().st_size / 1e6:.1f} MB)', '']
        try:
            if p.suffix == '.mat':
                out += inspect_mat(p)
            elif p.suffix == '.xlsx':
                out += inspect_xlsx(p)
            elif p.suffix == '.zip':
                out += [f'- `{n}`' for n in zipfile.ZipFile(p).namelist()]
            elif p.suffix == '.json':
                j = json.loads(p.read_text())
                out += [f'keys: {list(j)[:10]}']
            else:
                out += inspect_text(p)
        except Exception as e:  # report and keep going; the inventory is a diagnostic
            out.append(f'**could not read:** {type(e).__name__}: {e}')
        out.append('')
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text('\n'.join(out))
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
