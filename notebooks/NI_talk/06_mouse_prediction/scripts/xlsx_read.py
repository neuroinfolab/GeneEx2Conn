"""Minimal .xlsx -> DataFrame reader (stdlib zip/xml) for main_env, which has no openpyxl.

Handles shared strings, inline strings, numbers and booleans; ignores styles and formulas (uses cached values).
read_xlsx(src, sheet=None) -> DataFrame with the first row as header; src is a path or bytes.
sheet_names(src) -> list of sheet names.
"""
import io
import re
import zipfile
import xml.etree.ElementTree as ET

import pandas as pd

NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
      'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
REL = '{http://schemas.openxmlformats.org/package/2006/relationships}'


def _zip(src):
    return zipfile.ZipFile(io.BytesIO(src) if isinstance(src, bytes) else src)


def _sheets(z):
    wb = ET.fromstring(z.read('xl/workbook.xml'))
    rels = {r.get('Id'): r.get('Target') for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels')).iter(REL + 'Relationship')}
    out = {}
    for s in wb.iter('{%s}sheet' % NS['m']):
        target = rels[s.get('{%s}id' % NS['r'])].lstrip('/')
        out[s.get('name')] = target if target.startswith('xl/') else 'xl/' + target
    return out


def sheet_names(src):
    return list(_sheets(_zip(src)))


def _col(ref):
    letters = re.match(r'[A-Z]+', ref).group(0)
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(src, sheet=None, header=True):
    z = _zip(src)
    sheets = _sheets(z)
    path = sheets[sheet] if sheet is not None else next(iter(sheets.values()))
    shared = []
    if 'xl/sharedStrings.xml' in z.namelist():
        for si in ET.fromstring(z.read('xl/sharedStrings.xml')).iter('{%s}si' % NS['m']):
            shared.append(''.join(t.text or '' for t in si.iter('{%s}t' % NS['m'])))
    rows = []
    for row in ET.fromstring(z.read(path)).iter('{%s}row' % NS['m']):
        vals = {}
        for c in row.iter('{%s}c' % NS['m']):
            t, v = c.get('t'), c.find('m:v', NS)
            if t == 'inlineStr':
                val = ''.join(x.text or '' for x in c.iter('{%s}t' % NS['m']))
            elif v is None:
                continue
            elif t == 's':
                val = shared[int(v.text)]
            elif t == 'b':
                val = v.text == '1'
            elif t == 'str':
                val = v.text
            else:
                val = float(v.text)
            vals[_col(c.get('r'))] = val
        rows.append(vals)
    ncol = max((max(r) + 1 for r in rows if r), default=0)
    grid = [[r.get(i) for i in range(ncol)] for r in rows]
    if header and grid:
        return pd.DataFrame(grid[1:], columns=[str(h) if h is not None else f'col{i}' for i, h in enumerate(grid[0])])
    return pd.DataFrame(grid)
