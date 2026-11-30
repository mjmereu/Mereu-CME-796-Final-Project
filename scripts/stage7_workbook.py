import sys; sys.path.insert(0, 'scripts')
import pandas as pd, numpy as np
from stage7_common import *
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
F = load_frames()
OUTX = 'results/CME796_all_results.xlsx'
def clean(d):
    d = d.copy()
    for c in d.columns:
        if d[c].map(lambda v: isinstance(v, (list, dict))).any(): d[c] = d[c].map(lambda v: str(v) if isinstance(v, (list, dict)) else v)
    return d
readme = []
with pd.ExcelWriter(OUTX, engine='openpyxl') as xw:
    for csv, sheet, label, desc, kind in T:
        assert len(sheet) <= 31 and sheet == sheet.replace(' ', '_'), sheet
        d = clean(F[sheet]); cols = list(d.columns)
        d.insert(0, 'row_label', [row_label(r, label, cols) for r in d.to_dict('records')])
        d.to_excel(xw, sheet_name=sheet, index=False)
        readme.append(dict(sheet=sheet, label=label, rows=len(d), source=(csv or 'run JSON files (see description)'), description=desc))
    notes = [
     ['CME 796 final project: all results tables (Stage 7)'], [''],
     ['Labels (sheet-name prefix, README column, and a row_label column on every sheet):'],
     ['MAIN = log1p pipeline, wide linear search ranges, country-grouped tuning, Set B unless a Set column says otherwise (the headline results).'],
     ['VARIANT = labeled alternative preprocessing: raw features, or narrow Ridge/Logit search range.'],
     ['SENSITIVITY = robustness checks that change one thing: unseen-country rows dropped, forward-chaining tuning, and the Step 15 variants (tercile labels, complete-case rows).'],
     ['SUPPLEMENTARY (TabPFN) = pretrained model outside the class methods, not tuned on this data; never part of the headline comparison.'],
     ['SUPPLEMENTARY (hybrid lagged-share) = Set B plus a leak-free lagged share (Q1: share at t-1; Q2: share_t and share_t minus the year-t median), with a lag-only control and a matching baseline; sheets HYB_*. Not part of the headline comparison; read together with the notes on the accounting relation in limitations_notes.md.'],
     ['LEAKY (Set A) = Set A contains fossil_fuel_consumption and so leaks the target; rows with Set A carry row_label "LEAKY (Set A), no claims". No claim in the summary rests on Set A.'],
     ['DESIGN = settings, folds and data checks (no model results).'], [''],
     ['Notes:'],
     ['Tables whose CSV had two or three header rows (q2_summary_extended_metrics, sensitivity_*_summary, step15_setA_vs_setB_*) are flattened to one header row (metric_statistic).'],
     ['Not included as sheets: q2_labeled.csv (the labeled input data, 1,860 rows x many columns), and the per-run prediction / importance files in results/*_runs*, results/q1_importance, results/q2_importance (raw outputs; their aggregates are in the sheets).'],
     ['Q1 residuals by test year (Step 17) are the Bias columns of MAIN_q1_per_year (Set B primary).'],
     ['Every number in results/final_summary.md comes from a sheet here; its Appendix A names the sheet and filter.'], ['']]
    pd.DataFrame(notes + [['']]).to_excel(xw, sheet_name='README', index=False, header=False)
    R_ = pd.DataFrame(readme); R_.to_excel(xw, sheet_name='README', index=False, startrow=len(notes) + 1)
    ws_all = xw.book
    ws_all.move_sheet('README', offset=-len(ws_all.sheetnames) + 1)
    for ws in ws_all.worksheets:
        hdr_row = (len(notes) + 2) if ws.title == 'README' else 1
        for cell in ws[hdr_row]: cell.font = Font(bold=True); cell.fill = PatternFill('solid', fgColor='DDE6F0')
        if ws.title == 'README': ws['A1'].font = Font(bold=True, size=13)
        ws.freeze_panes = ws.cell(row=hdr_row + 1, column=1)
        for i, col in enumerate(ws.columns, 1):
            w = max((len(str(c.value)) if c.value is not None else 0) for c in list(col)[:200])
            ws.column_dimensions[get_column_letter(i)].width = min(max(10, w + 2), 60 if ws.title != 'README' else 110)
print('written', OUTX, len(T), 'sheets + README')
