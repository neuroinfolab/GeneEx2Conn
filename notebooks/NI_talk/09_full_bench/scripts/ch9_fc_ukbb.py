"""Ch9 final checkpoint: NeurIPS UKBB FC results drawn in the same format as the HCP SC benchmark (ch9_report.py).

--fetch (once, needs W&B access; imports the repo): the NeurIPS final_eval runs from W&B project gx2conn via
sim/wandb_scrape.fetch_and_summarize_wandb_runs (return_history=True; 40 runs = 10 seeds x 4 folds per cell), with the
dataset filter and time windows of notebooks/NeurIPS/NeurIPS_Table1&2_Fig5B_main_results.ipynb, for the Ch9 model set
-> tables/ch9_ukbb_fc_runs.csv. Without --fetch: render from that table only (cache only, seconds).
Outputs: figures/bars/fc_ukbb/ch9_bars_fc_ukbb_{random,spatial}.png (Pearson r, true vs spin), bars/fc_ukbb/ch9_gain_fc_ukbb.png.

  python notebooks/NI_talk/09_full_bench/scripts/ch9_fc_ukbb.py [--fetch]
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd  # noqa: E402

from _shared import paths, style  # noqa: E402
import ch9_report as rep  # noqa: E402

CH = paths.chapter_dir(9)
TABLE = CH / 'tables/ch9_ukbb_fc_runs.csv'
# Ch9 model key -> (NeurIPS W&B model, feature type)
NEURIPS = {'smt': ('shared_transformer', 'transcriptome'), 'mlp': ('dynamic_mlp', 'transcriptome'),
           'cm': ('bilinear_CM', 'transcriptome'), 'lowrank': ('bilinear_lowrank', 'transcriptome'),
           'cge': ('cge', 'transcriptome_PCA'), 'decay': ('exponential_decay', 'euclidean')}
# NeurIPS notebook time windows (YYYY-MM-DD start, end or None), true and spin runs
WINDOWS = {
    'none': {'default': ('2025-06-15', None), 'bilinear_lowrank': ('2025-07-10', '2025-10-13'),
             'dynamic_mlp': ('2025-10-08', '2025-10-17'), 'shared_transformer': ('2025-10-11', '2025-10-16')},
    'spin': {'default': ('2025-06-15', None), 'bilinear_lowrank': ('2025-07-10', None),
             'shared_transformer': ('2025-10-13', None)},
}
# Pearson r only, as the NeurIPS figure: R² is not meaningful across these models (CGE predicts unscaled gene
# correlations, R² ≈ −3.7; CM spatial R² SD 2.7). R² stays in the runs table.
METRICS_FC = [('pearson', 'Pearson r', (0.0, 1.0))]


def fetch():
    paths.enter_repo()
    from sim.wandb_scrape import days_ago_from_date, fetch_and_summarize_wandb_runs
    rows = []
    for key, (model, feat) in NEURIPS.items():
        for null in ('none', 'spin'):
            start, end = WINDOWS[null].get(model, WINDOWS[null]['default'])
            for cv in ('random', 'spatial'):
                _, hist = fetch_and_summarize_wandb_runs(
                    model, cv, null, feature_type=feat, target='FC', gene_list='0.2',
                    within_last=days_ago_from_date(start), before_last=days_ago_from_date(end) if end else 0,
                    exclude='HCP', only_include='', return_history=True)
                for _, r in hist.iterrows():
                    m = re.search(rf'{cv}(\d+)_fold(\d+)', r['run_name'])
                    rows.append(dict(model=key, cv=cv, null=null, seed=int(m[1]) if m else -1,
                                     fold=int(m[2]) if m else -1, pearson=r.get('test_pearson_r'),
                                     r2=r.get('test_r2'), run_id=r['run_id']))
    TABLE.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(TABLE, index=False, float_format='%.4f')
    print(f'{len(rows)} runs -> {TABLE}')


def render():
    style.use_style('slides')
    df = pd.read_csv(TABLE)
    colors = rep.group_colors()
    out = []
    for cv in ('random', 'spatial'):
        title = f'FC prediction (NeurIPS), UKBB S456, {cv} split: true vs spin null (10 seeds × 4 folds)'
        out += style.save_fig(rep.fig_bars(df, cv, colors, METRICS_FC, title, grid=True), f'bars/fc_ukbb/ch9_bars_fc_ukbb_{cv}', 9)
    out += style.save_fig(rep.fig_gain(df, colors, METRICS_FC, 'UKBB FC: true − spin null per model', grid=True),
                          'bars/fc_ukbb/ch9_gain_fc_ukbb', 9)
    print('\n'.join(map(str, out)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fetch', action='store_true')
    a = ap.parse_args()
    if a.fetch:
        fetch()
    render()
