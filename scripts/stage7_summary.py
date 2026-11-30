# Builds results/final_summary.md. Every number is pulled from a saved table via V() (a lookup) or C() (a short expression on one table);
# each call is recorded so Appendix A names the table, filter and column, and stage7_check.py can replay it against the workbook.
import sys, json; sys.path.insert(0, 'scripts')
import numpy as np, pandas as pd
from stage7_common import *
F = load_frames(); REG = []; TAGS = []; cur = [None]
def tg(): TAGS.append(f'S{len(TAGS) + 1}'); cur[0] = TAGS[-1]; return cur[0]
def V(sheet, col, fmt='{:.2f}', **flt):
    d = F[sheet]
    for k, v in flt.items(): d = d[d[k] == v]
    assert len(d) == 1, (sheet, flt, len(d)); x = d[col].iloc[0]; s = fmt_val(fmt, x)
    REG.append(dict(tag=cur[0], kind='lookup', sheet=sheet, flt=flt, col=col, fmt=fmt, text=s)); return '\u27e6' + s + '\u27e7'
def C(sheet, expr, fmt='{:.2f}'):
    d = F[sheet]; x = eval(expr, {'d': d, 'np': np, 'pd': pd}); s = fmt_val(fmt, x)
    REG.append(dict(tag=cur[0], kind='calc', sheet=sheet, flt={}, col=expr, fmt=fmt, text=s)); return '\u27e6' + s + '\u27e7'
def MS(sheet, mcol, scol, fmt='{:.2f}', **flt):
    return f"{V(sheet, mcol, fmt, **flt)} ± {V(sheet, scol, fmt, **flt)}"
Q1P, Q1M = 'MAIN_q1_summary_pipelines', 'MAIN: log1p, wide linear range'
Q1NAR, Q1RAW = 'VARIANT: log1p, narrow Ridge range', 'VARIANT: raw features, narrow Ridge range'
TPF = 'TabPFN (SUPPLEMENTARY)'
L = []; A = L.append
def q1(model, design, col='RMSE_mean', fmt='{:.2f}', pipe=Q1M): return V(Q1P, col, fmt, pipeline=pipe, design=design, Set='B', model=model)
def q1ms(model, design, pipe=Q1M): return f"{q1(model, design, 'RMSE_mean', pipe=pipe)} ± {q1(model, design, 'RMSE_sd_folds', pipe=pipe)}"
def q1b(model, design, col='RMSE_mean'): return V('MAIN_q1_baselines_summary', col, '{:.2f}', Design=design, Model=model)
def q2(model, design, m, sd=False, Set='B'):
    a = V('MAIN_q2_summary_ext', f'{m}_mean', '{:.3f}', design=design, Set=Set, model=model)
    return f"{a} ± {V('MAIN_q2_summary_ext', f'{m}_std', '{:.3f}', design=design, Set=Set, model=model)}" if sd else a
def p13(Q, design, a, b, col='p_holm'): return V('MAIN_step13_paired_tests', col, 'p', Q=Q, design=design, Set='B', A=a, B=b)

A('# CME 796 final project: summary of results')
A('')
t = tg()
A('Plain-language summary of the analysis of the World Energy Consumption data. Every number below comes from a saved table in `results/` (the same tables are sheets in `results/CME796_all_results.xlsx`). '
  'The tag at the end of each statement, such as [S3], points to Appendix A at the bottom, which lists the table, filter and column behind each number in that statement.')
A('')
A('**Reading guide.** MAIN = the headline pipeline. VARIANT = labeled alternative preprocessing. SENSITIVITY = a robustness check that changes one thing. SUPPLEMENTARY = TabPFN, a pretrained model that is not a class method. '
  'Feature Set A is leaky (it contains `fossil_fuel_consumption`, which together with energy per capita and population reconstructs the target), so **no finding below rests on Set A**; Set B is the main feature set.')
A('')
A('## Short version')
t = tg()
A(f"- **Q1 (regression, share of primary energy from renewables, same year):** with Set B, Ridge is no better than predicting the training mean (RMSE {q1('Ridge','Expanding')} vs {q1b('Training mean','Expanding')}). Random forest and XGBoost are modestly better ({q1('RF','Expanding')} and {q1('XGB','Expanding')}), "
  f"but all of them are far worse than simply carrying forward each country's last known share ({q1b('Last known share','Expanding')}). [{t}]")
t = tg()
A(f"- **Q2 (classification, is a country's share {V('DESIGN_settings','value','{}',setting='horizon_years_q2')} years ahead above that year's cross-country median):** Logit is close to chance (accuracy {q2('Logit','Expanding','Acc')}, AUC {q2('Logit','Expanding','AUC')}), the trees reach about {q2('RF','Expanding','Acc')} and {q2('XGB','Expanding','Acc')}, "
  f"and persistence (predict the same side of the median as today) reaches {q2('Persistence','Expanding','Acc',Set='-')}. No model beats persistence. [{t}]")
t = tg()
A(f"- **TabPFN (supplementary)** is much better than the class models and comes close to last-known-share on Q1 (RMSE {V('SUPP_q1_summary','RMSE_mean','{:.2f}',design='Expanding',model=TPF)} vs {V('SUPP_q1_summary','RMSE_mean','{:.2f}',design='Expanding',model='Last known share')}), but it still does not beat persistence on Q2 (accuracy {V('SUPP_q2_summary','Acc_mean','{:.3f}',design='Expanding',model=TPF)}). [{t}]")
t = tg()
A(f"- **Forward-chaining tuning (sensitivity)** moves the tuned trees part of the way toward last-known-share on Q1 (RF RMSE {V('SENS_fc_q1_summary','RMSE_mean','{:.2f}',label='RF (MAIN)')} to {V('SENS_fc_q1_summary','RMSE_mean','{:.2f}',label='RF (FC)')}) but not on Q2. [{t}]")
A('- The most likely reading is that, with these features, the models act partly as country look-ups. This is an interpretation, not something the tables prove (see Limitations).')
A('')
A('## 1. Design')
t = tg()
A(f"- **Data.** Country rows only (regional aggregates removed). Q1 uses {C('DATA_missingness_by_year', 'd[d.year<=2018].n_rows.sum()', '{:,.0f}')} country-years from {C('DESIGN_fold_registry',"d[(d.Question=='Q1')&(d.Design=='Expanding')&(d.Fold==1)].Train_years.iloc[0][:4]",'{}')} to {V('DESIGN_settings','value','{}',setting='q1_last_year')} "
  f"(up to {V('MAIN_step13_paired_tests','n_countries','{:.0f}',Q='Q1',design='Rolling',Set='B',A='Ridge',B='RF')} countries). It stops at {V('DESIGN_settings','value','{}',setting='q1_last_year')} because gdp and energy_per_gdp are {C('DATA_missingness_by_year','d[d.gdp==100].gdp.iloc[0]','{:.0f}')}% missing from {C('DATA_missingness_by_year','d[d.gdp==100].year.min()','{:.0f}')} to {C('DATA_missingness_by_year','d[d.gdp==100].year.max()','{:.0f}')} "
  f"({C('DATA_missingness_by_year','d[d.gdp==100].n_rows.sum()','{:,.0f}')} rows). Q2 has {C('DATA_q2_label_balance','d.n.sum()','{:,.0f}')} rows (feature year t, label at t+{V('DESIGN_settings','value','{}',setting='horizon_years_q2')}). [{t}]")
t = tg()
A(f"- **Features.** Set B has {V('DESIGN_settings','value','{}',setting='n_features_set_B')} features (Set A has {V('DESIGN_settings','value','{}',setting='n_features_set_A')} and is leaky). Level features (gdp, population, energy per capita, energy per GDP; {V('DESIGN_settings','value','{}',setting='n_log1p_columns_set_B')} columns) are log1p-transformed, "
  f"missing values are median-imputed with missing-value indicators, and the linear models are scaled. [{t}]")
t = tg()
A(f"- **Validation.** Walk-forward, never shuffled across time. Expanding window: {C('DESIGN_fold_registry',"((d.Question=='Q1')&(d.Design=='Expanding')).sum()",'{:.0f}')} folds for Q1 and {C('DESIGN_fold_registry',"((d.Question=='Q2')&(d.Design=='Expanding')).sum()",'{:.0f}')} for Q2; rolling window: "
  f"{C('DESIGN_fold_registry',"((d.Question=='Q1')&(d.Design=='Rolling')).sum()",'{:.0f}')} and {C('DESIGN_fold_registry',"((d.Question=='Q2')&(d.Design=='Rolling')).sum()",'{:.0f}')}. "
  f"Example: Q1 expanding fold 1 trains on {V('DESIGN_fold_registry','Train_years','{}',Question='Q1',Design='Expanding',Fold=1)} ({V('DESIGN_fold_registry','Train_rows','{:.0f}',Question='Q1',Design='Expanding',Fold=1)} rows) and tests on {V('DESIGN_fold_registry','Test_years','{}',Question='Q1',Design='Expanding',Fold=1)} ({V('DESIGN_fold_registry','Test_rows','{:.0f}',Question='Q1',Design='Expanding',Fold=1)} rows). "
  f"For Q2 a {V('DESIGN_settings','value','{}',setting='horizon_years_q2')}-year gap rule keeps every training label earlier than the first test year, so Q2 expanding fold 1 trains only on {V('DESIGN_fold_registry','Train_years','{}',Question='Q2',Design='Expanding',Fold=1)} ({V('DESIGN_fold_registry','Train_rows','{:.0f}',Question='Q2',Design='Expanding',Fold=1)} rows). [{t}]")
t = tg()
A(f"- **Models and tuning.** Ridge (Q1) / Logit (Q2), random forest and XGBoost. Hyperparameters are tuned inside each training window only, with {V('DESIGN_settings','value','{}',setting='search_iterations')} random-search iterations and {V('DESIGN_settings','value','{}',setting='inner_cv_splits_country_grouped')}-fold country-grouped inner cross-validation; "
  f"trees are run with {V('DESIGN_settings','value','{}',setting='seeds_per_tree_model')} seeds and averaged. Baselines: last known share and training mean (Q1), persistence (Q2). Results are reported as mean ± SD across folds. [{t}]")
A('')
A('## 2. Q1 main findings (Set B, MAIN pipeline)')
A('')
A('| RMSE, mean ± SD across folds | Expanding | Rolling |'); A('|---|---|---|')
for mdl in ['Ridge', 'RF', 'XGB']:
    t = tg(); A(f"| {mdl} | {q1ms(mdl,'Expanding')} | {q1ms(mdl,'Rolling')} | [{t}]")
for mdl in ['Last known share', 'Training mean']:
    t = tg(); A(f"| baseline: {mdl} | {q1b(mdl,'Expanding','RMSE_mean')} ± {q1b(mdl,'Expanding','RMSE_sd_folds')} | {q1b(mdl,'Rolling','RMSE_mean')} ± {q1b(mdl,'Rolling','RMSE_sd_folds')} | [{t}]")
A('')
t = tg()
A(f"- **Ridge has almost no signal.** Its RMSE ({q1('Ridge','Expanding')} expanding, {q1('Ridge','Rolling')} rolling) is about the same as the training-mean baseline ({q1b('Training mean','Expanding')}, {q1b('Training mean','Rolling')}); R² is {q1('Ridge','Expanding','R2_mean','{:.3f}')} and {q1('Ridge','Rolling','R2_mean','{:.3f}')}. [{t}]")
t = tg()
A(f"- **Trees help a little.** RF and XGB explain some variance (R² {q1('RF','Expanding','R2_mean')} and {q1('XGB','Expanding','R2_mean')} expanding). Per-country tests (Wilcoxon on MAE, Holm-corrected) say both trees beat Ridge (Holm p {p13('Q1','Expanding','Ridge','RF')} and {p13('Q1','Expanding','Ridge','XGB')}) and XGB beats RF (p {p13('Q1','Expanding','RF','XGB')}). "
  f"The seed-to-seed SD of the mean RMSE is {q1('RF','Expanding','RMSE_sd_seeds')} (RF) and {q1('XGB','Expanding','RMSE_sd_seeds')} (XGB), so RF versus XGB is a small difference. [{t}]")
t = tg()
A(f"- **Training-window length shows no clear effect (Step 12b).** Across window lengths from {C('MAIN_q1_window_table',"pd.to_numeric(d.L,errors='coerce').min()",'{:.0f}')} years to all history, XGB's mean RMSE stays between {C('MAIN_q1_window_table',"d[(d.Set=='B')&(d.model=='XGB')].groupby('L')['RMSE'].mean().min()")} and {C('MAIN_q1_window_table',"d[(d.Set=='B')&(d.model=='XGB')].groupby('L')['RMSE'].mean().max()")}; "
  f"Ridge stays between {C('MAIN_q1_window_table',"d[(d.Set=='B')&(d.model=='Ridge')].groupby('L')['RMSE'].mean().min()")} and {C('MAIN_q1_window_table',"d[(d.Set=='B')&(d.model=='Ridge')].groupby('L')['RMSE'].mean().max()")}. The differences are of the same size as the seed noise. [{t}]")
A('')
A('## 3. Q2 main findings (Set B, MAIN pipeline)')
A('')
A('| Expanding, mean ± SD across folds | Accuracy | Balanced acc. | AUC | Predicted class-1 rate |'); A('|---|---|---|---|---|')
for mdl, st in [('Logit', 'B'), ('RF', 'B'), ('XGB', 'B'), ('Persistence', '-')]:
    t = tg(); A(f"| {'baseline: ' if mdl=='Persistence' else ''}{mdl} | {q2(mdl,'Expanding','Acc',True,st)} | {q2(mdl,'Expanding','BalAcc',True,st)} | {q2(mdl,'Expanding','AUC',True,st)} | {q2(mdl,'Expanding','pct_pred1',True,st)} | [{t}]")
A('')
t = tg()
A(f"- **Logit is close to chance and over-predicts class 1.** Balanced accuracy {q2('Logit','Expanding','BalAcc')}, and it predicts class 1 for {q2('Logit','Expanding','pct_pred1')} of rows while the true share is {C('MAIN_q2_per_fold_ext',"d[(d.design=='Expanding')&(d.Set=='B')&(d.model=='RF')].pct_true1.mean()",'{:.2f}')}. Because tuning used F1 on the positive class, which rewards over-predicting class 1, F1 looks better than it is: "
  f"Logit's F1 of {q2('Logit','Expanding','F1')} is below the {C('MAIN_q2_per_fold_ext',"d[(d.design=='Expanding')&(d.Set=='B')&(d.model=='RF')].always1_F1.mean()",'{:.3f}')} that always predicting class 1 would score (balanced accuracy and AUC are the fairer metrics here). [{t}]")
t = tg()
A(f"- **Trees are better than Logit but modest.** RF and XGB reach AUC {q2('RF','Expanding','AUC')} and {q2('XGB','Expanding','AUC')}. Per-country accuracy tests favor the trees over Logit (Holm p {p13('Q2','Expanding','Logit','RF')} for RF, {p13('Q2','Expanding','Logit','XGB')} for XGB) and show no difference between RF and XGB (p {p13('Q2','Expanding','RF','XGB')}). [{t}]")
t = tg()
A(f"- **Rolling windows give the same picture:** accuracy Logit {q2('Logit','Rolling','Acc')}, RF {q2('RF','Rolling','Acc')}, XGB {q2('XGB','Rolling','Acc')}, persistence {q2('Persistence','Rolling','Acc',Set='-')}. [{t}]")
A('')
A('## 4. Comparison with the baselines')
t = tg()
A(f"- **Q1:** every model is worse than last-known-share on per-country MAE. Median per-country MAE difference (model minus last-known, expanding): Ridge {V('MAIN_step13_paired_tests','median_diff_A_minus_B','{:.2f}',Q='Q1',design='Expanding',Set='B',A='Ridge',B='Last known share')}, "
  f"RF {V('MAIN_step13_paired_tests','median_diff_A_minus_B','{:.2f}',Q='Q1',design='Expanding',Set='B',A='RF',B='Last known share')}, XGB {V('MAIN_step13_paired_tests','median_diff_A_minus_B','{:.2f}',Q='Q1',design='Expanding',Set='B',A='XGB',B='Last known share')} (Holm p {p13('Q1','Expanding','XGB','Last known share')} for XGB, {C('MAIN_step13_paired_tests',"d[(d.Q=='Q1')&(d.design=='Expanding')&(d.Set=='B')&(d.A=='XGB')&(d.B=='Last known share')].n_countries.iloc[0]",'{:.0f}')} countries). [{t}]")
t = tg()
A(f"- **Q2:** every model is worse than persistence. Mean per-country accuracy difference (expanding): Logit {V('MAIN_step13_paired_tests','mean_diff_A_minus_B','{:.3f}',Q='Q2',design='Expanding',Set='B',A='Logit',B='Persistence')}, RF {V('MAIN_step13_paired_tests','mean_diff_A_minus_B','{:.3f}',Q='Q2',design='Expanding',Set='B',A='RF',B='Persistence')}, "
  f"XGB {V('MAIN_step13_paired_tests','mean_diff_A_minus_B','{:.3f}',Q='Q2',design='Expanding',Set='B',A='XGB',B='Persistence')} (Holm p {p13('Q2','Expanding','XGB','Persistence')}). Persistence is hard to beat because {C('MAIN_q2_per_country',"(d[(d.design=='Expanding')&(d.model=='Persistence')].Acc==1).mean()*100",'{:.0f}')}% of countries have a persistence accuracy of exactly {C('MAIN_q2_per_country',"d[(d.design=='Expanding')&(d.model=='Persistence')].Acc.max()",'{:.3f}')} "
  f"(their share stays on the same side of the cross-country median in every test row). [{t}]")
t = tg()
A(f"- **Caveat on the tests.** Countries are not independent (shared global trends and shocks), so the p-values are indicative, not exact. Q2 per-country accuracy rests on a median of {V('MAIN_step13_paired_tests','median_rows_per_country','{:.0f}',Q='Q2',design='Expanding',Set='B',A='RF',B='Persistence')} test rows per country, so many countries have all-correct or all-wrong test rows and ties are common. [{t}]")
A('')
A('## 5. What the models rely on (Steps 14 and 17)')
t = tg()
A(f"- **Permutation importance (Set B).** In Q1 the largest drops come from the slow-moving level features: for XGB, shuffling energy_per_capita raises test RMSE by {MS('MAIN_step14_perm_summary','mean','sd','{:.2f}',Q='Q1',design='Expanding',Set='B',model='XGB',feature='energy_per_capita')} and population by {MS('MAIN_step14_perm_summary','mean','sd','{:.2f}',Q='Q1',design='Expanding',Set='B',model='XGB',feature='population')}. "
  f"In Q2 the top features are energy_per_gdp ({MS('MAIN_step14_perm_summary','mean','sd','{:.3f}',Q='Q2',design='Expanding',Set='B',model='XGB',feature='energy_per_gdp')}) and population. "
  f"Interpretation, not proven: features that identify a country dominate, so the models act partly as country look-ups rather than learning an energy-transition mechanism. [{t}]")
t = tg()
A(f"- **Bias over time (Q1, expanding, Set B, signed residual = predicted minus actual).** By {V('MAIN_q1_per_year','year','{:.0f}',design='Expanding',Set='B',model='Ridge',year=2018)} the Ridge bias is {V('MAIN_q1_per_year','Bias','{:.2f}',design='Expanding',Set='B',model='Ridge',year=2018)}, RF {V('MAIN_q1_per_year','Bias','{:.2f}',design='Expanding',Set='B',model='RF',year=2018)}, "
  f"XGB {V('MAIN_q1_per_year','Bias','{:.2f}',design='Expanding',Set='B',model='XGB',year=2018)} and last-known-share {V('MAIN_q1_per_year','Bias','{:.2f}',design='Expanding',Set='-',model='Last known share',year=2018)}: renewable shares rise while the training window gets older, so models trained on the past likely under-predict. [{t}]")
t = tg()
A(f"- **Trees top out well below high shares, but this is not simple extrapolation.** The highest tree prediction in the last expanding fold is {V('MAIN_step17_maxpred_vs_train','max_pred','{:.1f}',design='Expanding',fold=4,Set='B',model='RF')} (RF) and {V('MAIN_step17_maxpred_vs_train','max_pred','{:.1f}',design='Expanding',fold=4,Set='B',model='XGB')} (XGB), while the training maximum is {V('MAIN_step17_maxpred_vs_train','train_max','{:.1f}',design='Expanding',fold=4,Set='B',model='RF')}. "
  f"Only {V('MAIN_step17_extrap_groups','n','{:.0f}',design='Expanding',Set='B',model='RF',group='1. true share above training max')} test row exceeds the training maximum. A control group of high true shares that lie inside the training range is under-predicted by about as much "
  f"(mean residual RF {V('MAIN_step17_extrap_groups','mean','{:.1f}',design='Expanding',Set='B',model='RF',group='3. CONTROL: high true share (>= 75% of train max), all inside range')}, XGB {V('MAIN_step17_extrap_groups','mean','{:.1f}',design='Expanding',Set='B',model='XGB',group='3. CONTROL: high true share (>= 75% of train max), all inside range')}), "
  f"so the pattern is shrinkage toward the middle at high shares, not a failure to extrapolate. [{t}]")
t = tg()
A(f"- **Q2 bias.** The models over-predict class 1 in later target years (signed bias for RF {V('MAIN_step17_q2_resid_target','Bias','{:.2f}',design='Expanding',Set='B',model='RF',label_year=2020)} in {V('MAIN_step17_q2_resid_target','label_year','{:.0f}',design='Expanding',Set='B',model='RF',label_year=2020)} and {V('MAIN_step17_q2_resid_target','Bias','{:.2f}',design='Expanding',Set='B',model='RF',label_year=2022)} in {V('MAIN_step17_q2_resid_target','label_year','{:.0f}',design='Expanding',Set='B',model='RF',label_year=2022)}), persistence has none ({V('MAIN_step17_q2_resid_target','Bias','{:.2f}',design='Expanding',Set='-',model='Persistence',label_year=2020)}). [{t}]")
A('')
A('## 6. Robustness and sensitivity')
t = tg()
A(f"- **VARIANT, preprocessing.** With a narrow Ridge search range the Ridge RMSE is {q1('Ridge','Expanding',pipe=Q1NAR)} expanding and {q1('Ridge','Rolling',pipe=Q1NAR)} rolling, versus {q1('Ridge','Expanding')} and {q1('Ridge','Rolling')} with the wider MAIN range; the wide search shrinks to a near-constant prediction, "
  f"so both stay close to the training-mean baseline ({q1b('Training mean','Expanding')}). On raw (not log1p) features RF is {q1('RF','Expanding',pipe=Q1RAW)} and XGB {q1('XGB','Expanding',pipe=Q1RAW)} (MAIN {q1('RF','Expanding')} and {q1('XGB','Expanding')}). The conclusions do not change. [{t}]")
t = tg()
A(f"- **SENSITIVITY, drop test rows from countries unseen in the training window.** This removes {C('SENS_unseen_dropped_rows',"d[(d.Q=='Q1')&(d.design=='Expanding')].n_dropped.sum()",'{:.0f}')} of {C('SENS_unseen_dropped_rows',"d[(d.Q=='Q1')&(d.design=='Expanding')].n_test.sum()",'{:,.0f}')} Q1 expanding test rows. RMSE with and without them: "
  f"last-known-share {V('SENS_unseen_q1_summary','RMSE_mean','{:.2f}',design='Expanding',Set='-',model='Last known share',subset='all rows')} to {V('SENS_unseen_q1_summary','RMSE_mean','{:.2f}',design='Expanding',Set='-',model='Last known share',subset='seen countries only')}, "
  f"RF {V('SENS_unseen_q1_summary','RMSE_mean','{:.2f}',design='Expanding',Set='B',model='RF',subset='all rows')} to {V('SENS_unseen_q1_summary','RMSE_mean','{:.2f}',design='Expanding',Set='B',model='RF',subset='seen countries only')}, "
  f"XGB {V('SENS_unseen_q1_summary','RMSE_mean','{:.2f}',design='Expanding',Set='B',model='XGB',subset='all rows')} to {V('SENS_unseen_q1_summary','RMSE_mean','{:.2f}',design='Expanding',Set='B',model='XGB',subset='seen countries only')}; "
  f"Q2 accuracy for RF {V('SENS_unseen_q2_summary','Acc_mean','{:.3f}',design='Expanding',Set='B',model='RF',subset='all rows')} to {V('SENS_unseen_q2_summary','Acc_mean','{:.3f}',design='Expanding',Set='B',model='RF',subset='seen countries only')}. The ranking is unchanged. [{t}]")
t = tg()
A(f"- **SENSITIVITY, tercile labels (Q2: top third = 1, bottom third = 0, middle dropped).** Mean accuracy across folds: Logit {C('SENS_s15_tercile_q2',"d[d.model=='Logit'].Acc.mean()",'{:.3f}')}, RF {C('SENS_s15_tercile_q2',"d[d.model=='RF'].Acc.mean()",'{:.3f}')}, XGB {C('SENS_s15_tercile_q2',"d[d.model=='XGB'].Acc.mean()",'{:.3f}')}, "
  f"persistence {C('SENS_s15_tercile_q2',"d[d.model=='Persistence'].Acc.mean()",'{:.3f}')}. The models look better with clearer labels, but persistence is nearly perfect on those rows, so the conclusion holds. [{t}]")
t = tg()
A(f"- **SENSITIVITY, complete-case rows (Q1, drop rows with any missing Set B feature, same test rows).** Mean RMSE across folds: Ridge {C('SENS_s15_complete_case_q1',"d[d.model=='Ridge'].RMSE.mean()")}, RF {C('SENS_s15_complete_case_q1',"d[d.model=='RF'].RMSE.mean()")} "
  f"(trained on complete cases {C('SENS_s15_complete_case_q1',"d[d.model=='RF (CC-trained)'].RMSE.mean()")}), XGB {C('SENS_s15_complete_case_q1',"d[d.model=='XGB'].RMSE.mean()")} ({C('SENS_s15_complete_case_q1',"d[d.model=='XGB (CC-trained)'].RMSE.mean()")}), last-known-share {C('SENS_s15_complete_case_q1',"d[d.model=='Last known share'].RMSE.mean()")}. [{t}]")
t = tg()
A(f"- **Seed variation.** Q1 expanding SD across the {V('DESIGN_settings','value','{}',setting='seeds_per_tree_model')} seeds of the mean RMSE: RF {V('MAIN_s15_seed_var_q1','RMSE_sd_seeds','{:.2f}',design='Expanding',Set='B',model='RF')}, XGB {V('MAIN_s15_seed_var_q1','RMSE_sd_seeds','{:.2f}',design='Expanding',Set='B',model='XGB')}; Q2 accuracy SD: RF {V('MAIN_s15_seed_var_q2','Acc_sd_seeds','{:.3f}',design='Expanding',Set='B',model='RF')}, XGB {V('MAIN_s15_seed_var_q2','Acc_sd_seeds','{:.3f}',design='Expanding',Set='B',model='XGB')}. "
  f"Gaps between models and baselines are much larger than this noise. [{t}]")
A('')
A('## 7. TabPFN (SUPPLEMENTARY, not a class method, not tuned)')
t = tg()
A(f"TabPFN is a pretrained model that conditions on each fold's training window; it was run with default settings and no tuning on Set B, with the same folds, the same gap rule and the same preprocessing as the other models, and {V('DESIGN_settings','value','{}',setting='seeds_per_tree_model')} seeds. [{t}]")
A('')
A('| | Q1 RMSE exp. | Q1 RMSE roll. | Q2 acc. exp. | Q2 AUC exp. | Q2 predicted class-1 rate exp. |'); A('|---|---|---|---|---|---|')
t = tg()
A(f"| TabPFN (SUPPLEMENTARY) | {MS('SUPP_q1_summary','RMSE_mean','RMSE_sd','{:.2f}',design='Expanding',model=TPF)} | {MS('SUPP_q1_summary','RMSE_mean','RMSE_sd','{:.2f}',design='Rolling',model=TPF)} | {MS('SUPP_q2_summary','Acc_mean','Acc_std','{:.3f}',design='Expanding',model=TPF)} | {MS('SUPP_q2_summary','AUC_mean','AUC_std','{:.3f}',design='Expanding',model=TPF)} | {V('SUPP_q2_summary','pct_pred1_mean','{:.3f}',design='Expanding',model=TPF)} | [{t}]")
t = tg()
A(f"| last known share / persistence | {V('SUPP_q1_summary','RMSE_mean','{:.2f}',design='Expanding',model='Last known share')} | {V('SUPP_q1_summary','RMSE_mean','{:.2f}',design='Rolling',model='Last known share')} | {V('SUPP_q2_summary','Acc_mean','{:.3f}',design='Expanding',model='Persistence')} | {V('SUPP_q2_summary','AUC_mean','{:.3f}',design='Expanding',model='Persistence')} | {V('SUPP_q2_summary','pct_pred1_mean','{:.3f}',design='Expanding',model='Persistence')} | [{t}]")
A('')
t = tg()
A(f"- **Q1:** far better than Ridge, RF and XGB (RMSE {V('SUPP_q1_summary','RMSE_mean','{:.2f}',design='Expanding',model=TPF)} vs {V('SUPP_q1_summary','RMSE_mean','{:.2f}',design='Expanding',model='Ridge')}, {V('SUPP_q1_summary','RMSE_mean','{:.2f}',design='Expanding',model='RF')} and {V('SUPP_q1_summary','RMSE_mean','{:.2f}',design='Expanding',model='XGB')}; "
  f"Holm p {V('SUPP_paired_tests','p_holm','p',Q='Q1',design='Expanding',B='XGB')} against XGB). Against last-known-share it is indistinguishable in the expanding design (median per-country MAE difference {V('SUPP_paired_tests','median_diff_A_minus_B','{:.3f}',Q='Q1',design='Expanding',B='Last known share')}, Holm p {V('SUPP_paired_tests','p_holm','p',Q='Q1',design='Expanding',B='Last known share')}) "
  f"and worse in the rolling design (Holm p {V('SUPP_paired_tests','p_holm','p',Q='Q1',design='Rolling',B='Last known share')}), where the short rolling training windows hurt it (RMSE {V('SUPP_q1_per_fold','RMSE','{:.2f}',design='Rolling',fold=1,model=TPF)} in fold 1 and {V('SUPP_q1_per_fold','RMSE','{:.2f}',design='Rolling',fold=4,model=TPF)} in fold 4). [{t}]")
t = tg()
A(f"- **Q2:** better than Logit, RF and XGB (accuracy {V('SUPP_q2_summary','Acc_mean','{:.3f}',design='Expanding',model=TPF)} vs {V('SUPP_q2_summary','Acc_mean','{:.3f}',design='Expanding',model='Logit')}, {V('SUPP_q2_summary','Acc_mean','{:.3f}',design='Expanding',model='RF')} and {V('SUPP_q2_summary','Acc_mean','{:.3f}',design='Expanding',model='XGB')}; Holm p {V('SUPP_paired_tests','p_holm','p',Q='Q2',design='Expanding',B='XGB')} against XGB), "
  f"but worse than persistence ({V('SUPP_q2_summary','Acc_mean','{:.3f}',design='Expanding',model='Persistence')}; Holm p {V('SUPP_paired_tests','p_holm','p',Q='Q2',design='Expanding',B='Persistence')}). Its accuracy rises across folds ({V('SUPP_q2_per_fold','Acc','{:.2f}',design='Expanding',fold=1,model=TPF)} in fold 1 to {V('SUPP_q2_per_fold','Acc','{:.2f}',design='Expanding',fold=4,model=TPF)} in fold 4). [{t}]")
t = tg()
A(f"- **Reading.** TabPFN coming close to last-known-share on Q1 is consistent with the look-up interpretation above: it can recognize a country from its slow-moving features and reproduce its level. The seed SD of its mean RMSE is only {V('SUPP_q1_summary','RMSE_sd_over_seeds_of_mean','{:.2f}',design='Expanding',model=TPF)}. This is an interpretation, not a tested mechanism. [{t}]")
A('')
A('## 8. Forward-chaining tuning (SENSITIVITY)')
t = tg()
A(f"The inner cross-validation was changed from country-grouped shuffled folds to splits that go forward in time inside each training window (Set B, expanding only; Q1 folds 1-4, Q2 folds 2-4; Q2 fold 1 has no valid split under the gap rule and rolling windows are too short). Everything else is unchanged. "
  f"Q2 fold 2 has only {C('SENS_fc_runs',"d[(d.Q=='Q2')&(d.fold==2)].n_inner_splits.iloc[0]",'{:.0f}')} inner split, so its tuning is noisy. [{t}]")
A('')
A('| | Q1 RMSE (all folds) | Q2 accuracy (folds 2-4) | Q2 AUC (folds 2-4) |'); A('|---|---|---|---|')
for mdl in ['RF', 'XGB']:
    t = tg()
    A(f"| {mdl}, MAIN tuning | {MS('SENS_fc_q1_summary','RMSE_mean','RMSE_sd','{:.2f}',label=f'{mdl} (MAIN)')} | {V('SENS_fc_q2_summary','Acc_mean','{:.3f}',label=f'{mdl} (MAIN)',folds='2-4 (matched)')} | {V('SENS_fc_q2_summary','AUC_mean','{:.3f}',label=f'{mdl} (MAIN)',folds='2-4 (matched)')} | [{t}]")
    t = tg()
    A(f"| {mdl}, forward-chaining | {MS('SENS_fc_q1_summary','RMSE_mean','RMSE_sd','{:.2f}',label=f'{mdl} (FC)')} | {V('SENS_fc_q2_summary','Acc_mean','{:.3f}',label=f'{mdl} (FC)',folds='2-4 (matched)')} | {V('SENS_fc_q2_summary','AUC_mean','{:.3f}',label=f'{mdl} (FC)',folds='2-4 (matched)')} | [{t}]")
t = tg()
A(f"| reference: last-known share / persistence / TabPFN | {V('SENS_fc_q1_summary','RMSE_mean','{:.2f}',label='Last known share')} / {V('SENS_fc_q1_summary','RMSE_mean','{:.2f}',label=TPF)} (TabPFN) | {V('SENS_fc_q2_summary','Acc_mean','{:.3f}',label='Persistence',folds='2-4 (matched)')} / {V('SENS_fc_q2_summary','Acc_mean','{:.3f}',label=TPF,folds='2-4 (matched)')} (TabPFN) | {V('SENS_fc_q2_summary','AUC_mean','{:.3f}',label='Persistence',folds='2-4 (matched)')} / {V('SENS_fc_q2_summary','AUC_mean','{:.3f}',label=TPF,folds='2-4 (matched)')} (TabPFN) | [{t}]")
A('')
A('**Hypothesis checked, not assumed:** the inner country-grouped CV penalizes models that memorize which country a row belongs to, while the outer test (same countries, future years) rewards it.')
t = tg()
A(f"- **Q1: supported in direction, not proven.** Forward-chaining picks higher-capacity settings: RF uses unlimited depth in {C('SENS_fc_best_params',"d[(d.Q=='Q1')&(d.model=='RF')&(d.tuning=='FC')].max_depth.isna().sum()",'{:.0f}')} of {C('SENS_fc_best_params',"((d.Q=='Q1')&(d.model=='RF')&(d.tuning=='FC')).sum()",'{:.0f}')} runs "
  f"(MAIN tuning: {C('SENS_fc_best_params',"d[(d.Q=='Q1')&(d.model=='RF')&(d.tuning=='MAIN')].max_depth.isna().sum()",'{:.0f}')}), and XGB uses deeper trees (median depth {C('SENS_fc_best_params',"d[(d.Q=='Q1')&(d.model=='XGB')&(d.tuning=='FC')].max_depth.median()",'{:.0f}')} vs {C('SENS_fc_best_params',"d[(d.Q=='Q1')&(d.model=='XGB')&(d.tuning=='MAIN')].max_depth.median()",'{:.0f}')}) with a much higher learning rate "
  f"(median {C('SENS_fc_best_params',"d[(d.Q=='Q1')&(d.model=='XGB')&(d.tuning=='FC')].learning_rate.median()",'{:.2f}')} vs {C('SENS_fc_best_params',"d[(d.Q=='Q1')&(d.model=='XGB')&(d.tuning=='MAIN')].learning_rate.median()",'{:.3f}')}). "
  f"Predictions move toward last-known-share: the mean distance to the last-known prediction falls from {V('SENS_fc_q1_dist_lastknown','mean','{:.1f}',label='RF (MAIN)')} to {V('SENS_fc_q1_dist_lastknown','mean','{:.1f}',label='RF (FC)')} (RF) and from {V('SENS_fc_q1_dist_lastknown','mean','{:.1f}',label='XGB (MAIN)')} to {V('SENS_fc_q1_dist_lastknown','mean','{:.1f}',label='XGB (FC)')} (XGB); TabPFN's is {V('SENS_fc_q1_dist_lastknown','mean','{:.1f}',label=TPF)}. [{t}]")
t = tg()
A(f"- **But the tuned trees do not reach TabPFN or the baseline.** RF's RMSE falls from {V('SENS_fc_q1_summary','RMSE_mean','{:.2f}',label='RF (MAIN)')} to {V('SENS_fc_q1_summary','RMSE_mean','{:.2f}',label='RF (FC)')} against {V('SENS_fc_q1_summary','RMSE_mean','{:.2f}',label='Last known share')} for last-known-share, and forward-chaining RF beats last-known-share in only "
  f"{V('SENS_fc_q1_country_summ','n_better_than_last_known','{:.0f}',model='RF (FC)')} of {V('SENS_fc_q1_country_summ','n_countries','{:.0f}',model='RF (FC)')} countries (XGB: {V('SENS_fc_q1_country_summ','n_better_than_last_known','{:.0f}',model='XGB (FC)')}). Part of the gap closes; most remains. The drop is far larger than the seed SD of the MAIN RF mean RMSE ({V('MAIN_s15_seed_var_q1','RMSE_sd_seeds','{:.2f}',design='Expanding',Set='B',model='RF')}). [{t}]")
t = tg()
A(f"- **Q2: not supported.** The share of test rows where a tree's prediction differs from persistence is about the same under both tunings (RF {V('SENS_fc_q2_disagree_pers','mean','{:.2f}',label='RF (MAIN)')} MAIN vs {V('SENS_fc_q2_disagree_pers','mean','{:.2f}',label='RF (FC)')} forward-chaining; XGB {V('SENS_fc_q2_disagree_pers','mean','{:.2f}',label='XGB (MAIN)')} vs {V('SENS_fc_q2_disagree_pers','mean','{:.2f}',label='XGB (FC)')}), "
  f"while TabPFN's is {V('SENS_fc_q2_disagree_pers','mean','{:.2f}',label=TPF)}. Only AUC rises modestly. [{t}]")
t = tg()
A(f"- **Ridge/Logit edge flags.** Q2 Logit under forward-chaining sits at the edge of the search range (C of about {V('SENS_fc_best_params','C','{:,.0f}',Q='Q2',tuning='FC',fold=2,model='Logit',seed=42)}, effectively unregularized) in {C('SENS_fc_best_params',"d[(d.Q=='Q2')&(d.model=='Logit')&(d.tuning=='FC')].edge.sum()",'{:.0f}')} of {C('SENS_fc_best_params',"((d.Q=='Q2')&(d.model=='Logit')&(d.tuning=='FC')).sum()",'{:.0f}')} folds; "
  f"Q1 Ridge under forward-chaining is at an edge in {C('SENS_fc_best_params',"d[(d.Q=='Q1')&(d.model=='Ridge')&(d.tuning=='FC')].edge.sum()",'{:.0f}')} of {C('SENS_fc_best_params',"((d.Q=='Q1')&(d.model=='Ridge')&(d.tuning=='FC')).sum()",'{:.0f}')} folds, while MAIN Ridge sits at the upper edge in {C('SENS_fc_best_params',"d[(d.Q=='Q1')&(d.model=='Ridge')&(d.tuning=='MAIN')].edge.sum()",'{:.0f}')} of {C('SENS_fc_best_params',"((d.Q=='Q1')&(d.model=='Ridge')&(d.tuning=='MAIN')).sum()",'{:.0f}')} (a near-constant model, so not informative). [{t}]")
A('- **Alternative explanations not separated:** smaller inner training sets, time-adjacent validation years that share regime and drift with the test years, and the single inner split in Q2 fold 2. Do not read this as a better pipeline: it is a sensitivity check.')
A('')
A('## 9. Limitations')
t = tg()
A(f"- **Q1 stops at {V('DESIGN_settings','value','{}',setting='q1_last_year')}**, so Q1 has no test years after the cap (Q2 target years run to {C('MAIN_step17_q2_resid_target','d.label_year.max()','{:.0f}')}). nuclear_cons_change_pct is missing in {C('DATA_missingness_by_year','d.nuclear_cons_change_pct.min()','{:.1f}')}% to {C('DATA_missingness_by_year','d.nuclear_cons_change_pct.max()','{:.1f}')}% of rows in every year (structural: many countries have no nuclear power); it is kept with a missing indicator. [{t}]")
A('- **Set A is leaky** and is reported only as a labeled secondary comparison in the workbook; no conclusion here uses it.')
A('- **Country identity.** Set B is dominated by slow-moving country-level features, so the models plausibly act as country look-ups (interpretation, supported by the importance results and by TabPFN coming close to last-known-share, but not tested directly).')
A('- **Dependence and power.** Countries share global trends and shocks, so the Wilcoxon p-values are indicative. With few folds, SDs across folds are rough, and each fold is one train/test split.')
A('- **Q2 tuning score.** Tuning used F1 on the positive class, which rewards over-predicting class 1; balanced accuracy, AUC and the predicted class-1 rate are reported next to it. Re-tuning on another score was not done.')
A('- **Q2 fold 1 for the expanding design** trains on only a few years because of the gap rule, and the longest Step 12b training window does not exist for the earliest Q2 block.')
A(f"- **TabPFN** is outside the class methods and is supplementary only. **Forward-chaining** is a sensitivity check with only {C('SENS_fc_runs','d.n_inner_splits.min()','{:.0f}')} to {C('SENS_fc_runs','d.n_inner_splits.max()','{:.0f}')} inner splits.")
A('- **Out of scope / not done:** a separate Q1 run on the years after the cap without gdp and energy_per_gdp, re-tuning Q2 on a different score, and a forward-in-time tuning that also holds out whole countries.')
A('')
body = '\n'.join(L)
# ---------- Appendix A: sources ----------
ap = ['', '## Appendix A. Where each number comes from', '',
      'Each tag lists the table (workbook sheet name, with the CSV in `results/`) and the filter and column for every number in that statement. Lookups: filter -> column. Expressions are computed on that one table.', '']
csv_of = {s: c for c, s, *_ in T}
by = {}
for r in REG: by.setdefault(r['tag'], []).append(r)
for tag in TAGS:
    items = by.get(tag, [])
    if not items: continue
    ap.append(f'**[{tag}]**'); 
    seen = set()
    for r in items:
        flt = ', '.join(f'{k}={v}' for k, v in r['flt'].items())
        line = f"- {r['text']}  <-  sheet `{r['sheet']}` ({csv_of[r['sheet']] or 'run JSON files'}): " + (f"[{flt}] -> `{r['col']}`" if r['kind'] == 'lookup' else f"expression `{r['col']}`")
        if line not in seen: ap.append(line); seen.add(line)
    ap.append('')
import re
MARK = '/tmp/claude-0/-home-user-Mereu-CME-796-Final-Project/db1b87d9-dc80-5a6e-b37e-47830224f927/scratchpad/stage7_marked_body.txt'
open(MARK, 'w').write(body)
body = re.sub('[\u27e6\u27e7]', '', body)
open('results/final_summary.md', 'w').write(body + '\n' + '\n'.join(ap) + '\n')
json.dump(REG, open('/tmp/claude-0/-home-user-Mereu-CME-796-Final-Project/db1b87d9-dc80-5a6e-b37e-47830224f927/scratchpad/stage7_reg.json', 'w'), default=str)
print('summary written;', len(REG), 'registered numbers;', len(TAGS), 'tags; body chars', len(body))
