# Stage 7 shared definitions: which saved table becomes which workbook sheet, with label and one-line description.
import os, re, json
import numpy as np, pandas as pd
R = 'results'
M, V_, S_, SUPP, LK = 'MAIN', 'VARIANT', 'SENSITIVITY', 'SUPPLEMENTARY (TabPFN)', 'LEAKY (Set A)'
HYB = 'SUPPLEMENTARY (hybrid lagged-share)'
def read_multi(path):
    raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    k = int((raw.iloc[0] == '').cumprod().sum())           # leading index columns have an empty first header row
    names = list(raw.iloc[2, :k]) + [f'{a}_{b}' for a, b in zip(raw.iloc[0, k:], raw.iloc[1, k:])]
    d = raw.iloc[3:].copy(); d.columns = names; d = d.reset_index(drop=True)
    for c in d.columns:
        x = pd.to_numeric(d[c], errors='coerce')
        if x.notna().sum() == (d[c] != '').sum(): d[c] = x
    return d
def runs_json(d, flat_params=True):
    rows = []
    for f in sorted(os.listdir(d)):
        if f.endswith('.json'):
            j = json.load(open(f'{d}/{f}')); bp = j.pop('best_params', {}) or {}
            for k, v in bp.items(): j['param_' + k.replace('est__', '')] = v
            rows.append(j)
    return pd.DataFrame(rows)
# (csv or None, sheet, label, description, kind)
T = [
 ('design_settings.csv', 'DESIGN_settings', 'DESIGN', 'Constants used by every run (seeds, search iterations, inner CV, horizon, feature counts, search spaces), read from the notebook code.', 'plain'),
 ('fold_registry.csv', 'DESIGN_fold_registry', 'DESIGN', 'Walk-forward folds: train/test years and row counts for Q1 and Q2, expanding and rolling, checked against expected counts.', 'plain'),
 ('step3_completeness_by_year.csv', 'DATA_completeness_by_year', 'DESIGN', 'Share of features present by year (rows with a target, 1965+); supports the 1990 start.', 'plain'),
 ('missingness_by_year.csv', 'DATA_missingness_by_year', 'DESIGN', 'Percent missing for gdp, energy_per_gdp, nuclear_cons_change_pct by year (1990-2022); supports the 2018 cap for Q1.', 'plain'),
 ('q2_label_balance_by_year.csv', 'DATA_q2_label_balance', 'DESIGN', 'Q2 label balance by label year (rows, percent above the cross-country median, tercile rows).', 'plain'),
 ('baselines_q1_per_fold.csv', 'MAIN_q1_baselines_per_fold', M, 'Q1 baselines per fold (last known share, training mean) with fallback-row counts and clipping.', 'plain'),
 ('eval_q1_per_fold_baselines.csv', 'MAIN_q1_baselines_pf_eval', M, 'Q1 baselines per fold in the evaluation-table format (RMSE, MAE, R2).', 'plain'),
 ('eval_q1_summary_baselines.csv', 'MAIN_q1_baselines_summary', M, 'Q1 baselines: mean and SD across folds.', 'plain'),
 ('baselines_q2_per_fold.csv', 'MAIN_q2_persistence_per_fold', M, 'Q2 persistence baseline per fold with confusion counts.', 'plain'),
 ('baselines_q1_predictions.csv', 'MAIN_q1_baseline_preds', M, 'Row-level Q1 baseline predictions (country, year, actual, predicted).', 'plain'),
 ('baselines_q2_predictions.csv', 'MAIN_q2_persist_preds', M, 'Row-level Q2 persistence predictions.', 'plain'),
 ('eval_q1_per_fold_all_pipelines.csv', 'MAIN_q1_per_fold_pipelines', M, 'Q1 per-fold RMSE/MAE/R2 (seed mean) for the MAIN pipeline and the labeled VARIANT pipelines; Set A rows are leaky.', 'plain'),
 ('eval_q1_summary_all_pipelines.csv', 'MAIN_q1_summary_pipelines', M, 'Q1 mean and SD across folds (and SD across seeds) for MAIN and VARIANT pipelines; Set A rows are leaky.', 'plain'),
 ('eval_q1_per_country.csv', 'MAIN_q1_per_country', M, 'Q1 per-country MAE/RMSE/bias pooled over test folds (MAIN predictions plus baselines).', 'plain'),
 ('eval_q1_per_year.csv', 'MAIN_q1_per_year', M, 'Q1 per-test-year MAE/RMSE and signed bias (Step 17 residuals by year); Set A rows are leaky.', 'plain'),
 ('q2_per_fold_extended_metrics.csv', 'MAIN_q2_per_fold_ext', M, 'Q2 per-fold accuracy, F1, balanced accuracy, AUC, predicted class-1 rate, always-predict-1 reference; Set A rows are leaky.', 'plain'),
 ('q2_summary_extended_metrics.csv', 'MAIN_q2_summary_ext', M, 'Q2 mean and SD across folds of the extended metrics (header rows flattened).', 'multi'),
 ('q2_per_fold_models_log1p.csv', 'MAIN_q2_per_fold_models', M, 'Q2 per-fold accuracy, precision, recall, F1 and confusion counts (log1p pipeline); Set A rows are leaky.', 'plain'),
 ('q2_summary_models_log1p.csv', 'MAIN_q2_summary_models', M, 'Q2 mean and SD across folds of accuracy and F1 (log1p pipeline); Set A rows are leaky.', 'plain'),
 ('eval_q2_per_country.csv', 'MAIN_q2_per_country', M, 'Q2 per-country accuracy pooled over test folds (MAIN predictions plus persistence).', 'plain'),
 ('eval_q2_per_year.csv', 'MAIN_q2_per_year', M, 'Q2 per-feature-year accuracy.', 'plain'),
 (None, 'MAIN_best_params_runs', M, 'Every MAIN run (Q1 and Q2, both designs, 5 seeds for trees): metrics, best hyperparameters and run time; Set A rows are leaky.', 'json_main'),
 ('q1_per_fold_models.csv', 'VAR_q1_per_fold_raw', V_, 'Q1 per-fold results on RAW features (narrow Ridge range): early pipeline kept as a variant; Set A rows are leaky.', 'plain'),
 ('q1_summary_models.csv', 'VAR_q1_summary_raw', V_, 'Q1 mean and SD across folds on RAW features (narrow Ridge range); Set A rows are leaky.', 'plain'),
 ('compare_q1_ridge_narrow_vs_wide.csv', 'VAR_q1_ridge_narrow_vs_wide', V_, 'Q1 Ridge, log1p: narrow (1e-3..1e3) vs wide (1e-5..1e5) alpha range per fold, with best alpha and edge flags (wide = MAIN).', 'plain'),
 ('compare_q1_ridge_raw_vs_log1p.csv', 'VAR_q1_ridge_raw_vs_log1p', V_, 'Q1 Ridge: raw vs log1p features per fold (narrow range).', 'plain'),
 ('compare_q2_fold1_raw_vs_log1p.csv', 'VAR_q2_f1_raw_vs_log1p', V_, 'Q2 fold 1: raw vs log1p features (narrow linear range) next to persistence.', 'plain'),
 ('step12b_q1_window_table.csv', 'MAIN_q1_window_table', M, 'Step 12b: Q1 results by test block and training-window length (3, 5, 10, 15 years, all history); Set A rows are leaky.', 'plain'),
 ('step12b_q2_window_table.csv', 'MAIN_q2_window_table', M, 'Step 12b: Q2 results by test block and training-window length; Set A rows are leaky.', 'plain'),
 ('step13_paired_tests.csv', 'MAIN_step13_paired_tests', M, 'Step 13: per-country Wilcoxon paired tests with Holm correction within family; PRIMARY = Set B, SECONDARY rows are Set A (leaky).', 'plain'),
 ('step14_permutation_importance_summary.csv', 'MAIN_step14_perm_summary', M, 'Step 14: permutation importance, mean and SD across folds per model and feature; Set A rows are leaky.', 'plain'),
 ('step14_permutation_importance_all_runs.csv', 'MAIN_step14_perm_all_runs', M, 'Step 14: permutation importance for every run (design, fold, seed, model, feature); Set A rows are leaky.', 'plain'),
 ('step14_rank_agreement.csv', 'MAIN_step14_rank_agreement', M, 'Step 14: rank agreement (Spearman, top-5 overlap) between models; Set A rows are leaky.', 'plain'),
 ('step14_standardized_coefficients.csv', 'MAIN_step14_std_coefs', M, 'Step 14: standardized Ridge/Logit coefficients, mean and SD across folds, sign consistency; Set A rows are leaky.', 'plain'),
 ('step17_q2_residuals_by_target_year.csv', 'MAIN_step17_q2_resid_target', M, 'Step 17: Q2 signed bias and error rate by target year t+5; Set A rows are leaky.', 'plain'),
 ('step17_q2_residuals_by_feature_year.csv', 'MAIN_step17_q2_resid_feature', M, 'Step 17: Q2 signed bias and error rate by feature year t; Set A rows are leaky.', 'plain'),
 ('step17_extrapolation_residuals_by_group.csv', 'MAIN_step17_extrap_groups', M, 'Step 17b: Q1 signed residual by group (share above training max, level feature out of range, high-share control, inside range); Set A rows are leaky.', 'plain'),
 ('step17_residual_by_true_share_bins.csv', 'MAIN_step17_resid_by_share_bin', M, 'Step 17b: Q1 signed residual (predicted minus actual) by bin of the true renewables share, Set B trees (RF, XGB), pooled over folds; shows shrinkage toward the middle at high shares.', 'plain'),
 ('step17_max_prediction_vs_train_max.csv', 'MAIN_step17_maxpred_vs_train', M, 'Step 17b: maximum prediction per fold vs the training maximum share and the test maximum; Set A rows are leaky.', 'plain'),
 ('step15_seed_variation_q1.csv', 'MAIN_s15_seed_var_q1', M, 'Step 15c: Q1 SD across the 5 seeds of the across-fold mean (no re-run); Set A rows are leaky.', 'plain'),
 ('step15_seed_variation_q2.csv', 'MAIN_s15_seed_var_q2', M, 'Step 15c: Q2 SD across seeds of the across-fold mean; Set A rows are leaky.', 'plain'),
 ('step15_complete_case_q1_per_fold.csv', 'SENS_s15_complete_case_q1', S_, 'Step 15b SENSITIVITY (complete-case rows): Q1 per fold, main models and complete-case-trained models, same test rows.', 'plain'),
 ('step15_complete_case_q2_per_fold.csv', 'SENS_s15_complete_case_q2', S_, 'Step 15b SENSITIVITY (complete-case rows): Q2 per fold.', 'plain'),
 ('step15_row_counts_per_fold.csv', 'SENS_s15_row_counts', S_, 'Step 15: train/test row counts per fold for full, complete-case, strict complete-case and tercile variants.', 'plain'),
 ('step15_tercile_q2_per_fold.csv', 'SENS_s15_tercile_q2', S_, 'Step 15a SENSITIVITY (tercile labels, Q2): per fold metrics with persistence on the same rows.', 'plain'),
 ('step15_setA_vs_setB_q1.csv', 'LEAKY_s15_A_vs_B_q1', LK, 'Step 15d: Q1 Set A (leaky) vs Set B summary (header rows flattened). Set A is leaky: no claims from it.', 'multi'),
 ('step15_setA_vs_setB_q2.csv', 'LEAKY_s15_A_vs_B_q2', LK, 'Step 15d: Q2 Set A (leaky) vs Set B summary (header rows flattened). Set A is leaky: no claims from it.', 'multi'),
 ('sensitivity_q1_per_fold.csv', 'SENS_unseen_q1_per_fold', S_, 'SENSITIVITY (unseen countries dropped): Q1 per fold, all rows vs seen countries only; Set A rows are leaky.', 'plain'),
 ('sensitivity_q1_summary.csv', 'SENS_unseen_q1_summary', S_, 'SENSITIVITY (unseen countries dropped): Q1 mean and SD across folds (header rows flattened); Set A rows are leaky.', 'multi'),
 ('sensitivity_q2_per_fold.csv', 'SENS_unseen_q2_per_fold', S_, 'SENSITIVITY (unseen countries dropped): Q2 per fold; Set A rows are leaky.', 'plain'),
 ('sensitivity_q2_summary.csv', 'SENS_unseen_q2_summary', S_, 'SENSITIVITY (unseen countries dropped): Q2 mean and SD across folds (header rows flattened); Set A rows are leaky.', 'multi'),
 ('sensitivity_dropped_rows_per_fold.csv', 'SENS_unseen_dropped_rows', S_, 'SENSITIVITY (unseen countries dropped): test rows and countries dropped per fold.', 'plain'),
 ('step16_paired_tests.csv', 'SUPP_paired_tests', SUPP, 'Step 16: separate Holm family for TabPFN (Set B) vs Ridge/Logit, RF, XGB and the baseline.', 'plain'),
 ('step16_q1_per_fold.csv', 'SUPP_q1_per_fold', SUPP, 'Step 16: Q1 per fold, TabPFN next to Ridge, RF, XGB (MAIN, Set B) and baselines.', 'plain'),
 ('step16_q1_summary.csv', 'SUPP_q1_summary', SUPP, 'Step 16: Q1 mean and SD across folds incl. SD over seeds for TabPFN.', 'plain'),
 ('step16_q2_per_fold.csv', 'SUPP_q2_per_fold', SUPP, 'Step 16: Q2 per fold (accuracy, F1, balanced accuracy, AUC, predicted class-1 rate), TabPFN next to MAIN models and persistence.', 'plain'),
 ('step16_q2_summary.csv', 'SUPP_q2_summary', SUPP, 'Step 16: Q2 mean and SD across folds incl. SD over seeds for TabPFN.', 'plain'),
 ('step16_q1_residuals_by_year.csv', 'SUPP_q1_resid_by_year', SUPP, 'Step 17 with TabPFN: Q1 signed bias, RMSE and MAE by test year (Set B).', 'plain'),
 ('step16_q2_residuals_by_target_year.csv', 'SUPP_q2_resid_target_year', SUPP, 'Step 17 with TabPFN: Q2 signed bias and error rate by target year (Set B).', 'plain'),
 ('step16_q2_residuals_by_feature_year.csv', 'SUPP_q2_resid_feature_year', SUPP, 'Step 17 with TabPFN: Q2 signed bias and error rate by feature year (Set B).', 'plain'),
 (None, 'SUPP_tabpfn_runs', SUPP, 'Every TabPFN run (85): fold sizes, metrics, run time, version.', 'json_tabpfn'),
 ('step16_tabpfn_status.txt', 'SUPP_tabpfn_status', SUPP, 'Availability check for TabPFN (available=True after the license and token were set).', 'txt'),
 ('forward_chaining_q1_per_fold.csv', 'SENS_fc_q1_per_fold', S_, 'SENSITIVITY (forward-chaining tuning): Q1 per fold, forward-chaining vs MAIN tuning, baselines and TabPFN (Set B, expanding).', 'plain'),
 ('forward_chaining_q1_summary.csv', 'SENS_fc_q1_summary', S_, 'SENSITIVITY (forward-chaining tuning): Q1 mean and SD across the 4 folds.', 'plain'),
 ('forward_chaining_q2_per_fold.csv', 'SENS_fc_q2_per_fold', S_, 'SENSITIVITY (forward-chaining tuning): Q2 per fold (folds 2-4 for forward-chaining; MAIN folds 1-4).', 'plain'),
 ('forward_chaining_q2_summary.csv', 'SENS_fc_q2_summary', S_, 'SENSITIVITY (forward-chaining tuning): Q2 mean and SD, matched folds 2-4, plus 4-fold MAIN/baseline/TabPFN means.', 'plain'),
 ('forward_chaining_best_params.csv', 'SENS_fc_best_params', S_, 'SENSITIVITY (forward-chaining tuning): best hyperparameters and Ridge/Logit edge flags, forward-chaining and MAIN, per seed.', 'plain'),
 ('forward_chaining_q1_per_country_mae.csv', 'SENS_fc_q1_country_mae', S_, 'SENSITIVITY (forward-chaining tuning): Q1 per-country MAE, one column per model (FC / MAIN / baseline / TabPFN).', 'plain'),
 ('forward_chaining_q1_per_country_summary.csv', 'SENS_fc_q1_country_summ', S_, 'SENSITIVITY (forward-chaining tuning): Q1 per-country MAE next to last-known share (medians, counts better, Wilcoxon, Holm over the 3 FC tests; descriptive).', 'plain'),
 ('forward_chaining_change_vs_main.csv', 'SENS_fc_change_vs_main', S_, 'SENSITIVITY (forward-chaining tuning): change forward-chaining minus MAIN per fold.', 'plain'),
 ('forward_chaining_q1_distance_to_last_known.csv', 'SENS_fc_q1_dist_lastknown', S_, 'SENSITIVITY (forward-chaining tuning): mean |prediction - last-known prediction| per fold (hypothesis diagnostic).', 'plain'),
 ('forward_chaining_q2_disagreement_with_persistence.csv', 'SENS_fc_q2_disagree_pers', S_, 'SENSITIVITY (forward-chaining tuning): share of Q2 test rows where the prediction differs from persistence (hypothesis diagnostic).', 'plain'),
 (None, 'SENS_fc_runs', S_, 'Every forward-chaining run (77): inner-split counts and sizes, metrics, best hyperparameters, edge flags, run time.', 'json_fc'),
 ('hybrid_q1_per_fold.csv', 'HYB_q1_per_fold', HYB, 'Hybrid Q1 per fold (expanding, kept rows): hybrid, lag-only control, MAIN on the same rows, previous-year baseline and reference baselines; level and change-target variants.', 'plain'),
 ('hybrid_q1_summary.csv', 'HYB_q1_summary', HYB, 'Hybrid Q1 mean and SD across folds (and SD over seeds) per variant, group and model.', 'plain'),
 ('hybrid_q1_energy_metric_gain.csv', 'HYB_q1_energy_gain', HYB, 'Hybrid Q1: RMSE/MAE of lag-only minus hybrid per fold (positive = the energy metrics help).', 'plain'),
 ('hybrid_q2_per_fold.csv', 'HYB_q2_per_fold', HYB, 'Hybrid Q2 per fold: accuracy, F1, balanced accuracy, AUC, predicted class-1 rate for hybrid, lag-only control, MAIN and persistence.', 'plain'),
 ('hybrid_q2_summary.csv', 'HYB_q2_summary', HYB, 'Hybrid Q2 mean and SD across folds (and SD over seeds).', 'plain'),
 ('hybrid_q2_energy_metric_gain.csv', 'HYB_q2_energy_gain', HYB, 'Hybrid Q2: hybrid minus lag-only accuracy, AUC and balanced accuracy per fold (positive = the energy metrics help).', 'plain'),
 ('hybrid_row_counts.csv', 'HYB_row_counts', HYB, 'Hybrid: train/test rows before and after dropping rows without a t-1 lag (Q2: none dropped).', 'plain'),
 ('hybrid_best_params.csv', 'HYB_best_params', HYB, 'Hybrid: best hyperparameters and Ridge/Logit edge flags per run.', 'plain'),
 ('hybrid_paired_tests.csv', 'HYB_paired_tests', HYB, 'Hybrid paired tests: three separate Holm families (Q1 level target, Q1 change target, Q2), each hybrid model vs the matching baseline and vs its lag-only counterpart.', 'plain'),
 ('hybrid_q1_per_country_mae.csv', 'HYB_q1_per_country_mae', HYB, 'Hybrid Q1 per-country MAE (seed-averaged) for every variant, group and model.', 'plain'),
 ('hybrid_q2_per_country_acc.csv', 'HYB_q2_per_country_acc', HYB, 'Hybrid Q2 per-country accuracy (seed-averaged).', 'plain'),
 ('hybrid_q1_residuals_by_year.csv', 'HYB_q1_resid_by_year', HYB, 'Hybrid Q1 signed bias, RMSE and MAE by test year (Step 17 style).', 'plain'),
 ('hybrid_q2_residuals_by_target_year.csv', 'HYB_q2_resid_target_year', HYB, 'Hybrid Q2 signed bias and error rate by target year.', 'plain'),
 ('hybrid_q2_residuals_by_feature_year.csv', 'HYB_q2_resid_feature_year', HYB, 'Hybrid Q2 signed bias and error rate by feature year.', 'plain'),
 ('hybrid_ridge_feature_ablation.csv', 'HYB_ridge_ablation', HYB, 'Hybrid diagnostic (Q1, Ridge, same tuning): RMSE per fold for the lag plus one feature group; shows which Set B features carry the gain.', 'plain'),
 (None, 'HYB_runs', HYB, 'Every hybrid run (264): kept row counts, metrics, best hyperparameters, edge flags, run time.', 'json_hyb'),
]
def load_frames():
    F = {}
    for csv, sheet, label, desc, kind in T:
        if kind == 'plain': d = pd.read_csv(f'{R}/{csv}')
        elif kind == 'multi': d = read_multi(f'{R}/{csv}')
        elif kind == 'txt': d = pd.DataFrame({'line': open(f'{R}/{csv}').read().splitlines()})
        elif kind == 'json_main':
            q1, q2 = runs_json(f'{R}/q1_runs_log1p').assign(Q='Q1'), runs_json(f'{R}/q2_runs_log1p').assign(Q='Q2'); d = pd.concat([q1, q2], ignore_index=True)
            d = d[['Q'] + [c for c in d.columns if c != 'Q']]
        elif kind == 'json_tabpfn': d = runs_json(f'{R}/step16_runs')
        elif kind == 'json_fc': d = runs_json(f'{R}/forward_chaining_runs')
        elif kind == 'json_hyb': d = runs_json(f'{R}/hybrid_runs')
        F[sheet] = d
    return F
def row_label(row, default, cols):
    lab = default
    if 'pipeline' in cols: lab = 'MAIN' if str(row['pipeline']).startswith('MAIN') else 'VARIANT (' + str(row['pipeline']).split(': ', 1)[-1] + ')'
    if 'tuning' in cols: lab = {'FC': 'SENSITIVITY (forward-chaining tuning)', 'MAIN': 'MAIN', 'baseline': 'MAIN (baseline)', 'SUPPLEMENTARY': 'SUPPLEMENTARY (TabPFN)'}.get(str(row['tuning']), lab)
    elif 'label' in cols and isinstance(row['label'], str):
        s = row['label']; lab = 'SENSITIVITY (forward-chaining tuning)' if '(FC)' in s else ('MAIN' if '(MAIN)' in s else ('SUPPLEMENTARY (TabPFN)' if 'TabPFN' in s else ('MAIN (baseline)' if default.startswith('SENS') else lab)))
    if 'model' in cols and 'TabPFN' in str(row['model']): lab = 'SUPPLEMENTARY (TabPFN)'
    if 'subset' in cols: lab = f"{default} [{row['subset']}]"
    if default == HYB:
        if 'group' in cols: lab = {'hybrid': HYB, 'lag-only': HYB + ': lag-only control', 'matching baseline': 'matching baseline (previous-year share / persistence)', 'MAIN (same rows)': 'MAIN (same rows, descriptive only)', 'reference baseline': 'MAIN baseline (same rows)'}.get(row['group'], HYB)
        if 'variant' in cols and row['variant'] == 'change': lab += ' [change-target variant]'
    s = row['Set'] if 'Set' in cols else (row['featset'] if 'featset' in cols else None)
    if s in ('A', 'A (leaky)'): lab = 'LEAKY (Set A), no claims; ' + lab
    return lab

def pfmt(x):
    return '<0.0001' if x < 1e-4 else (f'{x:.4f}' if x < 0.01 else f'{x:.3f}')
FMT = {'p': pfmt}
from decimal import Decimal, ROUND_HALF_UP
def fmt_val(fmt, x):
    if fmt in FMT: return FMT[fmt](x)
    m = re.match(r'^\{:(,?)\.(\d)f\}$', fmt)
    if m:  # round half up on the stored value (conventional rounding), optional thousands separator
        nd = int(m.group(2)); q = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
        return f'{q:,.{nd}f}' if m.group(1) else f'{q:.{nd}f}'
    return fmt.format(x)
