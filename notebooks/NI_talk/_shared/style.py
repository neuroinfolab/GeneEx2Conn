"""NI talk house style: rcParams, modality palette and save_fig (300-dpi PNG for Slides; SVG for BioRender on request).

Base preset follows Conn2Conn FIG_RC (scripts/experiments/model_benchmark/run.py) and the
scientific-figure-making skill palette.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

from _shared import paths

FONT_SIZES = {'slides': 22, 'print': 8}  # slides: large, readable from the back of the room
FORMATS = ('png',)  # default output; pass formats=('png', 'svg') to save_fig for BioRender edits

# One color per modality, used by every chapter (Ch2 adds the Hansen modalities).
MODALITY_COLORS = {
    'FC': '#B64342',
    'SC': '#0F4D92',
    'CGE': '#2E7D6B',
    'receptor': '#9A4D8E',
    'laminar': '#C77B30',
    'metabolic': '#6B6B6B',
    'MEG': '#3775BA',
    'distance': '#444444',
}
MODALITY_LABELS = {
    'FC': 'FC (Pearson r)',
    'SC': 'SC (log(1+count), scaled)',
    'CGE': 'CGE (Pearson r)',
    'receptor': 'Receptor similarity (Pearson r)',
    'laminar': 'Laminar similarity (partial r)',
    'metabolic': 'Metabolic connectivity (r)',
    'MEG': 'MEG connectivity (AEC PC1)',
}
NEUTRAL = '#CFCECE'


def use_style(target='slides'):
    """Apply the house rcParams. target: 'slides' (default) or 'print'."""
    lw = 2.0 if target == 'slides' else 0.8
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'Nimbus Sans', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': FONT_SIZES[target],
        'axes.titlesize': FONT_SIZES[target],
        'axes.labelsize': FONT_SIZES[target],
        'xtick.labelsize': FONT_SIZES[target] - 2,
        'ytick.labelsize': FONT_SIZES[target] - 2,
        'legend.fontsize': FONT_SIZES[target] - 2,
        'figure.titlesize': FONT_SIZES[target] + 2,
        'lines.linewidth': 2.5 if target == 'slides' else 1.2,
        'axes.spines.right': False,
        'axes.spines.top': False,
        'axes.linewidth': lw,
        'xtick.major.width': lw,
        'ytick.major.width': lw,
        'legend.frameon': False,
        'svg.fonttype': 'none',  # keep text editable in BioRender
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
    })


def save_fig(fig, name, chapter, close=True, formats=None):
    """Write figures/<name>.<fmt> for each format (default FORMATS = PNG at 300 dpi) in the chapter folder; return paths."""
    out_dir = paths.chapter_dir(chapter) / 'figures'
    out_dir.mkdir(exist_ok=True)
    out = [out_dir / f'{name}.{fmt}' for fmt in (formats or FORMATS)]
    out[0].parent.mkdir(parents=True, exist_ok=True)  # name may carry a subfolder ('bars/...')
    for o in out:
        fig.savefig(o, dpi=300)
    if close:
        plt.close(fig)
    return out
