# Rebuild notebook state (data, folds, baselines, pipeline helpers) by executing the notebook's own cells, so Step 16 uses identical code.
# Cells are located by their first line (not by index), so inserting notes into the notebook does not break this.
import json, os, io, contextlib
NB = json.load(open('notebooks/CME796_Final_Project.ipynb'))
PREFIXES = ['# Imports and library versions', '# Paths and constants (run from repo root or notebooks/)', '# Load raw data', '# Keep countries only (iso_code not null, not OWID_)', '# Feature sets', '# Completeness by year among rows with a target (1965+)', '# Target-complete data 1990-2022 (q_all feeds Q2 labels; Q1 is capped at 2018 below)', '# Cap Q1 at 2018 (last year gdp and energy_per_gdp exist)', '# Shares by country-year (calendar join, not positional shift)', '# Median and terciles across ALL countries with a share in each label year', '# Pair feature year t with label year t+5', '# Binary label (strictly above median) and tercile label (top=1, bottom=0, middle dropped)', '# Fold definitions: (train_start, train_end, test_start, test_end)', '# Fold row selectors (Q1: no gap rule; Q2: t + 5 < test_start, test t <= 2017)', '# Metric helpers', '# Q1 baselines per fold: last known training share per country, and training mean', '# Q2 persistence baseline: predict 1 if share at t is above the median share in year t', '# Q2 persistence per fold (test sets)', '# Run settings (FAST_MODE: 2 seeds, 8 search iterations)', '# Pipelines: median imputer (+ missing indicator), scaler for Ridge only', '# Search spaces', '# Load all saved Q1 runs', '# Q2 setup: same pipeline pieces, classifiers, F1 scoring', '# Load saved Q2 test predictions (main pipeline) and compute extra metrics per run']
def _find(first):
    hits = [c for c in NB['cells'] if c['cell_type'] == 'code' and ''.join(c['source']).split('\n')[0] == first]
    assert len(hits) == 1, first
    return ''.join(hits[0]['source'])
def prep(g):
    for first in PREFIXES:
        src = _find(first)
        if first.startswith('# Load saved Q2 test predictions'):  # only the helper definitions, not the loading
            src = src.split('q2_preds_main')[0]
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(src, first[:30], 'exec'), g)
