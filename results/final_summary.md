# CME 796 final project: summary of results

Plain-language summary of the analysis of the World Energy Consumption data. Every number below comes from a saved table in `results/` (the same tables are sheets in `results/CME796_all_results.xlsx`). The tag at the end of each statement, such as [S3], points to Appendix A at the bottom, which lists the table, filter and column behind each number in that statement.

**Reading guide.** MAIN = the headline pipeline. VARIANT = labeled alternative preprocessing. SENSITIVITY = a robustness check that changes one thing. SUPPLEMENTARY = TabPFN (a pretrained model that is not a class method) and the hybrid lagged-share model; both stay out of the headline comparison. Feature Set A is leaky (it contains `fossil_fuel_consumption`, which together with energy per capita and population reconstructs the target), so **no finding below rests on Set A**; Set B is the main feature set.

## Short version
- **Q1 (regression, share of primary energy from renewables, same year):** with Set B, Ridge is no better than predicting the training mean (RMSE 12.96 vs 12.99). Random forest and XGBoost are modestly better (11.00 and 10.13), but all of them are far worse than simply carrying forward each country's last known share (2.88). [S2]
- **Q2 (classification, is a country's share 5 years ahead above that year's cross-country median):** Logit is close to chance (accuracy 0.553, AUC 0.625), the trees reach about 0.675 and 0.679, and persistence (predict the same side of the median as today) reaches 0.925. No model beats persistence. [S3]
- **TabPFN (supplementary)** is much better than the class models and comes close to last-known-share on Q1 (RMSE 3.26 vs 2.88), but it still does not beat persistence on Q2 (accuracy 0.812). [S4]
- **Forward-chaining tuning (sensitivity)** moves the tuned trees part of the way toward last-known-share on Q1 (RF RMSE 11.00 to 7.82) but not on Q2. [S5]
- **Hybrid lagged-share model (supplementary):** for Q2, adding the energy metrics to the country's own share gives no gain (hybrid accuracy 0.917 for RF vs 0.919 lag-only), and neither beats persistence (0.925). For Q1 the gain is a same-year accounting identity, not an energy-driver finding (see the hybrid section below). [S6]
- The most likely reading is that, with these features, the models act partly as country look-ups. This is an interpretation, not something the tables prove (see Limitations).

## 1. Design
- **Data.** Country rows only (regional aggregates removed). Q1 uses 1,957 country-years from 1990 to 2018 (up to 75 countries). It stops at 2018 because gdp and energy_per_gdp are 100% missing from 2019 to 2022 (273 rows). Q2 has 1,860 rows (feature year t, label at t+5). [S7]
- **Features.** Set B has 11 features (Set A has 15 and is leaky). Level features (gdp, population, energy per capita, energy per GDP; 4 columns) are log1p-transformed, missing values are median-imputed with missing-value indicators, and the linear models are scaled. [S8]
- **Validation.** Walk-forward, never shuffled across time. Expanding window: 4 folds for Q1 and 4 for Q2; rolling window: 5 and 4. Example: Q1 expanding fold 1 trains on 1990-2000 (745 rows) and tests on 2001-2005 (330 rows). For Q2 a 5-year gap rule keeps every training label earlier than the first test year, so Q2 expanding fold 1 trains only on 1990-1995 (391 rows). [S9]
- **Models and tuning.** Ridge (Q1) / Logit (Q2), random forest and XGBoost. Hyperparameters are tuned inside each training window only, with 20 random-search iterations and 5-fold country-grouped inner cross-validation; trees are run with 5 seeds and averaged. Baselines: last known share and training mean (Q1), persistence (Q2). Results are reported as mean ± SD across folds. [S10]

## 2. Q1 main findings (Set B, MAIN pipeline)

| RMSE, mean ± SD across folds | Expanding | Rolling |
|---|---|---|
| Ridge | 12.96 ± 0.30 | 12.86 ± 0.20 | [S11]
| RF | 11.00 ± 0.48 | 10.83 ± 0.23 | [S12]
| XGB | 10.13 ± 0.30 | 10.22 ± 0.79 | [S13]
| baseline: Last known share | 2.88 ± 1.18 | 2.84 ± 0.87 | [S14]
| baseline: Training mean | 12.99 ± 0.31 | 12.87 ± 0.20 | [S15]

- **Ridge has almost no signal.** Its RMSE (12.96 expanding, 12.86 rolling) is about the same as the training-mean baseline (12.99, 12.87); R² is -0.020 and -0.004. [S16]
- **Trees help a little.** RF and XGB explain some variance (R² 0.26 and 0.38 expanding). Per-country tests (Wilcoxon on MAE, Holm-corrected) say both trees beat Ridge (Holm p 0.0012 and 0.0023) and XGB beats RF (p 0.029). The seed-to-seed SD of the mean RMSE is 0.47 (RF) and 0.45 (XGB), so RF versus XGB is a small difference. [S17]
- **Training-window length shows no clear effect (Step 12b).** Across window lengths from 3 years to all history, XGB's mean RMSE stays between 9.81 and 10.25; Ridge stays between 12.93 and 13.09. The differences are of the same size as the seed noise. [S18]

## 3. Q2 main findings (Set B, MAIN pipeline)

| Expanding, mean ± SD across folds | Accuracy | Balanced acc. | AUC | Predicted class-1 rate |
|---|---|---|---|---|
| Logit | 0.553 ± 0.043 | 0.551 ± 0.041 | 0.625 ± 0.056 | 0.773 ± 0.132 | [S19]
| RF | 0.675 ± 0.021 | 0.674 ± 0.022 | 0.689 ± 0.027 | 0.596 ± 0.078 | [S20]
| XGB | 0.679 ± 0.013 | 0.678 ± 0.014 | 0.714 ± 0.030 | 0.603 ± 0.059 | [S21]
| baseline: Persistence | 0.925 ± 0.014 | 0.925 ± 0.014 | 0.925 ± 0.014 | 0.499 ± 0.003 | [S22]

- **Logit is close to chance and over-predicts class 1.** Balanced accuracy 0.551, and it predicts class 1 for 0.773 of rows while the true share is 0.50. Because tuning used F1 on the positive class, which rewards over-predicting class 1, F1 looks better than it is: Logit's F1 of 0.645 is below the 0.669 that always predicting class 1 would score (balanced accuracy and AUC are the fairer metrics here). [S23]
- **Trees are better than Logit but modest.** RF and XGB reach AUC 0.689 and 0.714. Per-country accuracy tests favor the trees over Logit (Holm p 0.030 for RF, 0.022 for XGB) and show no difference between RF and XGB (p 0.670). [S24]
- **Rolling windows give the same picture:** accuracy Logit 0.595, RF 0.690, XGB 0.698, persistence 0.929. [S25]

## 4. Comparison with the baselines
- **Q1:** every model is worse than last-known-share on per-country MAE. Median per-country MAE difference (model minus last-known, expanding): Ridge 5.77, RF 4.39, XGB 3.78 (Holm p <0.0001 for XGB, 71 countries). [S26]
- **Q2:** every model is worse than persistence. Mean per-country accuracy difference (expanding): Logit -0.368, RF -0.258, XGB -0.253 (Holm p <0.0001). Persistence is hard to beat because 66% of countries have a persistence accuracy of exactly 1.000 (their share stays on the same side of the cross-country median in every test row). [S27]
- **Caveat on the tests.** Countries are not independent (shared global trends and shocks), so the p-values are indicative, not exact. Q2 per-country accuracy rests on a median of 17 test rows per country, so many countries have all-correct or all-wrong test rows and ties are common. [S28]

## 5. What the models rely on (Steps 14 and 17)
- **Permutation importance (Set B).** In Q1 the largest drops come from the slow-moving level features: for XGB, shuffling energy_per_capita raises test RMSE by 2.80 ± 0.26 and population by 1.90 ± 0.34. In Q2 the top features are energy_per_gdp (0.117 ± 0.016) and population. Interpretation, not proven: features that identify a country dominate, so the models act partly as country look-ups rather than learning an energy-transition mechanism. [S29]
- **Bias over time (Q1, expanding, Set B, signed residual = predicted minus actual).** By 2018 the Ridge bias is -3.38, RF -2.72, XGB -2.08 and last-known-share -1.02: renewable shares rise while the training window gets older, so models trained on the past likely under-predict. [S30]
- **Trees top out well below high shares, but this is not simple extrapolation.** The highest tree prediction in the last expanding fold is 37.9 (RF) and 51.1 (XGB), while the training maximum is 74.3. Only 1 test row exceeds the training maximum. A control group of high true shares that lie inside the training range is under-predicted by about as much (mean residual RF -36.4, XGB -26.6), so the pattern is shrinkage toward the middle at high shares, not a failure to extrapolate. [S31]
- **Q2 bias.** The models over-predict class 1 in later target years (signed bias for RF 0.15 in 2020 and 0.18 in 2022), persistence has none (0.00). [S32]

## 6. Robustness and sensitivity
- **VARIANT, preprocessing.** With a narrow Ridge search range the Ridge RMSE is 12.45 expanding and 12.63 rolling, versus 12.96 and 12.86 with the wider MAIN range; the wide search shrinks to a near-constant prediction, so both stay close to the training-mean baseline (12.99). On raw (not log1p) features RF is 10.99 and XGB 10.13 (MAIN 11.00 and 10.13). The conclusions do not change. [S33]
- **SENSITIVITY, drop test rows from countries unseen in the training window.** This removes 5 of 1,212 Q1 expanding test rows. RMSE with and without them: last-known-share 2.88 to 2.34, RF 11.00 to 10.91, XGB 10.13 to 9.97; Q2 accuracy for RF 0.675 to 0.678. The ranking is unchanged. [S34]
- **SENSITIVITY, tercile labels (Q2: top third = 1, bottom third = 0, middle dropped).** Mean accuracy across folds: Logit 0.601, RF 0.727, XGB 0.728, persistence 0.997. The models look better with clearer labels, but persistence is nearly perfect on those rows, so the conclusion holds. [S35]
- **SENSITIVITY, complete-case rows (Q1, drop rows with any missing Set B feature, same test rows).** Mean RMSE across folds: Ridge 13.19, RF 11.09 (trained on complete cases 10.50), XGB 10.17 (9.74), last-known-share 2.39. [S36]
- **Seed variation.** Q1 expanding SD across the 5 seeds of the mean RMSE: RF 0.47, XGB 0.45; Q2 accuracy SD: RF 0.020, XGB 0.015. Gaps between models and baselines are much larger than this noise. [S37]

## 7. TabPFN (SUPPLEMENTARY, not a class method, not tuned)
TabPFN is a pretrained model that conditions on each fold's training window; it was run with default settings and no tuning on Set B, with the same folds, the same gap rule and the same preprocessing as the other models, and 5 seeds. [S38]

| | Q1 RMSE exp. | Q1 RMSE roll. | Q2 acc. exp. | Q2 AUC exp. | Q2 predicted class-1 rate exp. |
|---|---|---|---|---|---|
| TabPFN (SUPPLEMENTARY) | 3.26 ± 1.09 | 4.45 ± 1.66 | 0.812 ± 0.058 | 0.884 ± 0.045 | 0.550 | [S39]
| last known share / persistence | 2.88 | 2.84 | 0.925 | 0.925 | 0.498 | [S40]

- **Q1:** far better than Ridge, RF and XGB (RMSE 3.26 vs 12.96, 11.00 and 10.13; Holm p <0.0001 against XGB). Against last-known-share it is indistinguishable in the expanding design (median per-country MAE difference 0.000, Holm p 0.941) and worse in the rolling design (Holm p 0.0069), where the short rolling training windows hurt it (RMSE 5.49 in fold 1 and 6.43 in fold 4). [S41]
- **Q2:** better than Logit, RF and XGB (accuracy 0.812 vs 0.553, 0.675 and 0.679; Holm p 0.0002 against XGB), but worse than persistence (0.925; Holm p <0.0001). Its accuracy rises across folds (0.76 in fold 1 to 0.89 in fold 4). [S42]
- **Reading.** TabPFN coming close to last-known-share on Q1 is consistent with the look-up interpretation above: it can recognize a country from its slow-moving features and reproduce its level. The seed SD of its mean RMSE is only 0.07. This is an interpretation, not a tested mechanism. [S43]

## 8. Forward-chaining tuning (SENSITIVITY)
The inner cross-validation was changed from country-grouped shuffled folds to splits that go forward in time inside each training window (Set B, expanding only; Q1 folds 1-4, Q2 folds 2-4; Q2 fold 1 has no valid split under the gap rule and rolling windows are too short). Everything else is unchanged. Q2 fold 2 has only 1 inner split, so its tuning is noisy. [S44]

| | Q1 RMSE (all folds) | Q2 accuracy (folds 2-4) | Q2 AUC (folds 2-4) |
|---|---|---|---|
| RF, MAIN tuning | 11.00 ± 0.48 | 0.672 | 0.684 | [S45]
| RF, forward-chaining | 7.82 ± 0.85 | 0.686 | 0.748 | [S46]
| XGB, MAIN tuning | 10.13 ± 0.30 | 0.674 | 0.703 | [S47]
| XGB, forward-chaining | 8.56 ± 0.51 | 0.694 | 0.757 | [S48]
| reference: last-known share / persistence / TabPFN | 2.88 / 3.26 (TabPFN) | 0.928 / 0.829 (TabPFN) | 0.928 / 0.896 (TabPFN) | [S49]

**Hypothesis checked, not assumed:** the inner country-grouped CV penalizes models that memorize which country a row belongs to, while the outer test (same countries, future years) rewards it.
- **Q1: supported in direction, not proven.** Forward-chaining picks higher-capacity settings: RF uses unlimited depth in 16 of 20 runs (MAIN tuning: 0), and XGB uses deeper trees (median depth 3 vs 2) with a much higher learning rate (median 0.21 vs 0.013). Predictions move toward last-known-share: the mean distance to the last-known prediction falls from 8.1 to 4.9 (RF) and from 7.4 to 5.7 (XGB); TabPFN's is 1.6. [S50]
- **But the tuned trees do not reach TabPFN or the baseline.** RF's RMSE falls from 11.00 to 7.82 against 2.88 for last-known-share, and forward-chaining RF beats last-known-share in only 5 of 71 countries (XGB: 2). Part of the gap closes; most remains. The drop is far larger than the seed SD of the MAIN RF mean RMSE (0.47). [S51]
- **Q2: not supported.** The share of test rows where a tree's prediction differs from persistence is about the same under both tunings (RF 0.32 MAIN vs 0.31 forward-chaining; XGB 0.32 vs 0.31), while TabPFN's is 0.13. Only AUC rises modestly. [S52]
- **Ridge/Logit edge flags.** Q2 Logit under forward-chaining sits at the edge of the search range (C of about 32,147, effectively unregularized) in 2 of 3 folds; Q1 Ridge under forward-chaining is at an edge in 1 of 4 folds, while MAIN Ridge sits at the upper edge in 4 of 4 (a near-constant model, so not informative). [S53]
- **Alternative explanations not separated:** smaller inner training sets, time-adjacent validation years that share regime and drift with the test years, and the single inner split in Q2 fold 2. Do not read this as a better pipeline: it is a sensitivity check.

## 9. Hybrid lagged-share model (SUPPLEMENTARY, expanding design only)
This tests whether the energy metrics add anything beyond the country's own past share. It is run on Set B plus a leak-free lag, with the same models, log1p pipeline, folds and tuning as MAIN, and with a lag-only control (same models, lag features only) and a matching baseline. **Q1:** the lag is the country's share in the previous year (past years only); rows without a lag are dropped from train and test (44 training rows and 5 test rows over all folds), so every model and baseline is scored on the same rows; the matching baseline is the previous-year share, and Q1 is run with the share itself as the target (level) and with the change from the previous year as the target (change), each with its own Holm family. **Q2:** the added features are share_t and rel_t (share_t minus that year's cross-country median, computed from that year's cross-section only); the gap rule is unchanged, no rows are dropped (0 dropped), and the matching baseline is persistence. Hybrid versus MAIN is descriptive only. [S54]

### Q2: adding the energy metrics to the country's own share gives no gain

| Expanding, mean across folds | Accuracy: hybrid | lag-only | MAIN (same rows) | AUC: hybrid | lag-only | Predicted class-1 rate: hybrid |
|---|---|---|---|---|---|---|
| Logit | 0.910 ± 0.029 | 0.917 | 0.553 | 0.981 | 0.981 | 0.533 | [S55]
| RF | 0.917 ± 0.012 | 0.919 | 0.675 | 0.977 | 0.976 | 0.536 | [S56]
| XGB | 0.923 ± 0.008 | 0.906 | 0.679 | 0.980 | 0.975 | 0.527 | [S57]
| baseline: Persistence | 0.925 ± 0.014 | | | 0.925 | | 0.498 | [S58]

- **No gain from the energy metrics, on this data and these models.** Hybrid and lag-only accuracy are essentially the same: the hybrid minus lag-only difference in accuracy, averaged over folds, is -0.007 (Logit), -0.002 (RF) and 0.017 (XGB, which is driven by a single fold: 0.053 in the last fold); the AUC differences are 0.000, 0.002 and 0.005. None of the 6 paired tests in the Q2 family (each hybrid model against persistence and against its lag-only counterpart) is significant; the smallest Holm p is 0.132. [S59]
- **Neither beats persistence.** Persistence accuracy is 0.925; the hybrid models reach 0.910, 0.917 and 0.923, and the lag-only models 0.917, 0.919 and 0.906. All of the lift over MAIN (accuracy 0.553, 0.675, 0.679) comes from the country's own share, and the over-prediction of class 1 disappears (predicted class-1 rate 0.533 for the hybrid Logit versus 0.773 in MAIN). The hybrid AUC is higher than persistence's (0.977 for RF vs 0.925), but persistence gives hard class predictions, so its AUC equals its balanced accuracy and the two are not directly comparable; on accuracy the hybrid ties it. [S60]

### Q1: the gain is a same-year accounting identity, not an energy-driver finding

| RMSE, mean across folds | Level target: hybrid | lag-only | Change target: hybrid | lag-only |
|---|---|---|---|---|
| Ridge | 0.89 ± 0.08 | 1.77 | 0.91 ± 0.09 | 1.78 | [S61]
| RF | 1.63 ± 0.19 | 1.85 | 0.89 ± 0.12 | 1.78 | [S62]
| XGB | 1.23 ± 0.15 | 2.19 | 0.68 ± 0.12 | 1.79 | [S63]
| baseline: previous-year share | 1.79 ± 0.20 | | | | [S64]

- **The previous-year baseline is strong.** Its RMSE by fold is 1.60, 1.64, 1.99 and 1.92 (last-known-share on the same rows: 2.35; MAIN on the same rows: 12.86 for Ridge, 10.91 for RF, 9.97 for XGB). The lag-only models sit at about that level. With the level target, the lag-only trees are actually worse than the baseline (RF 1.85, XGB 2.19) because trees approximate 'target equals lag' with a staircase; this is why the change-target variant was added. [S65]
- **The hybrid roughly halves the error.** Ridge goes from 1.77 (lag only) to 0.89 with the energy metrics, and the change-target trees reach 0.89 (RF) and 0.68 (XGB). Every hybrid model beats its lag-only counterpart in the per-country tests (all 6 Q1 comparisons against lag-only have Holm p <0.0001), and the change-target models beat the previous-year baseline too (largest Holm p <0.0001); with the level target the margins over the baseline are thinner for the trees (RF Holm p 0.047, XGB 0.0022). [S66]
- **Where the gain comes from (Ridge ablation, same tuning).** RMSE with only the lag is 1.77; adding the level features (gdp, population, energy per capita, energy per GDP) changes nothing (1.77), nor does adding all the other non-consumption-change features (1.77). Adding just the same-year energy and fossil consumption changes brings it to 0.90, essentially the full hybrid's 0.89. [S67]
- **Caution.** These same-year features are observed in the same year as the target and are mechanically linked to it: last year's share together with this year's changes in total and in fossil energy consumption almost determine this year's share. So the Q1 gain is a same-year accounting identity (previous share plus this year's total and fossil consumption changes), a nowcast, not an energy-driver finding, and it does not carry over to a forecast, where this year's consumption changes are not yet known. It is in the same family as the Set A problem.
- **Ridge/Logit edge flags.** The lag-only Q1 Ridge sits at the lower edge of the search range in 4 of 4 folds (one feature needs almost no regularization) and the lag-only Q2 Logit at the upper edge in 2 folds; no hybrid Ridge or Logit run is at an edge (0 flagged). [S68]
- **Not run:** the rolling design and the Q2 momentum variant (adding the share one year earlier as a trend feature) were not run; only the expanding design is reported.

## 10. Limitations
- **Q1 stops at 2018**, so Q1 has no test years after the cap (Q2 target years run to 2022). nuclear_cons_change_pct is missing in 54.4% to 57.4% of rows in every year (structural: many countries have no nuclear power); it is kept with a missing indicator. [S69]
- **Set A is leaky** and is reported only as a labeled secondary comparison in the workbook; no conclusion here uses it.
- **Country identity.** Set B is dominated by slow-moving country-level features, so the models plausibly act as country look-ups (interpretation, supported by the importance results and by TabPFN coming close to last-known-share, but not tested directly).
- **Dependence and power.** Countries share global trends and shocks, so the Wilcoxon p-values are indicative. With few folds, SDs across folds are rough, and each fold is one train/test split.
- **Q2 tuning score.** Tuning used F1 on the positive class, which rewards over-predicting class 1; balanced accuracy, AUC and the predicted class-1 rate are reported next to it. Re-tuning on another score was not done.
- **Q2 fold 1 for the expanding design** trains on only a few years because of the gap rule, and the longest Step 12b training window does not exist for the earliest Q2 block.
- **TabPFN** is outside the class methods and is supplementary only. **Forward-chaining** is a sensitivity check with only 1 to 3 inner splits.
- **Out of scope / not done:** a separate Q1 run on the years after the cap without gdp and energy_per_gdp, re-tuning Q2 on a different score, a forward-in-time tuning that also holds out whole countries, and, for the hybrid model, the rolling design and the Q2 momentum variant.


## Appendix A. Where each number comes from

Each tag lists the table (workbook sheet name, with the CSV in `results/`) and the filter and column for every number in that statement. Lookups: filter -> column. Expressions are computed on that one table.

**[S2]**
- 12.96  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Expanding, Set=B, model=Ridge] -> `RMSE_mean`
- 12.99  <-  sheet `MAIN_q1_baselines_summary` (eval_q1_summary_baselines.csv): [Design=Expanding, Model=Training mean] -> `RMSE_mean`
- 11.00  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Expanding, Set=B, model=RF] -> `RMSE_mean`
- 10.13  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Expanding, Set=B, model=XGB] -> `RMSE_mean`
- 2.88  <-  sheet `MAIN_q1_baselines_summary` (eval_q1_summary_baselines.csv): [Design=Expanding, Model=Last known share] -> `RMSE_mean`

**[S3]**
- 5  <-  sheet `DESIGN_settings` (design_settings.csv): [setting=horizon_years_q2] -> `value`
- 0.553  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=Logit] -> `Acc_mean`
- 0.625  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=Logit] -> `AUC_mean`
- 0.675  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=RF] -> `Acc_mean`
- 0.679  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=XGB] -> `Acc_mean`
- 0.925  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=-, model=Persistence] -> `Acc_mean`

**[S4]**
- 3.26  <-  sheet `SUPP_q1_summary` (step16_q1_summary.csv): [design=Expanding, model=TabPFN (SUPPLEMENTARY)] -> `RMSE_mean`
- 2.88  <-  sheet `SUPP_q1_summary` (step16_q1_summary.csv): [design=Expanding, model=Last known share] -> `RMSE_mean`
- 0.812  <-  sheet `SUPP_q2_summary` (step16_q2_summary.csv): [design=Expanding, model=TabPFN (SUPPLEMENTARY)] -> `Acc_mean`

**[S5]**
- 11.00  <-  sheet `SENS_fc_q1_summary` (forward_chaining_q1_summary.csv): [label=RF (MAIN)] -> `RMSE_mean`
- 7.82  <-  sheet `SENS_fc_q1_summary` (forward_chaining_q1_summary.csv): [label=RF (FC)] -> `RMSE_mean`

**[S6]**
- 0.917  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=hybrid, model=RF] -> `Acc_mean`
- 0.919  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=lag-only, model=RF] -> `Acc_mean`
- 0.925  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=matching baseline, model=Persistence] -> `Acc_mean`

**[S7]**
- 1,957  <-  sheet `DATA_missingness_by_year` (missingness_by_year.csv): expression `d[d.year<=2018].n_rows.sum()`
- 1990  <-  sheet `DESIGN_fold_registry` (fold_registry.csv): expression `d[(d.Question=='Q1')&(d.Design=='Expanding')&(d.Fold==1)].Train_years.iloc[0][:4]`
- 2018  <-  sheet `DESIGN_settings` (design_settings.csv): [setting=q1_last_year] -> `value`
- 75  <-  sheet `MAIN_step13_paired_tests` (step13_paired_tests.csv): [Q=Q1, design=Rolling, Set=B, A=Ridge, B=RF] -> `n_countries`
- 100  <-  sheet `DATA_missingness_by_year` (missingness_by_year.csv): expression `d[d.gdp==100].gdp.iloc[0]`
- 2019  <-  sheet `DATA_missingness_by_year` (missingness_by_year.csv): expression `d[d.gdp==100].year.min()`
- 2022  <-  sheet `DATA_missingness_by_year` (missingness_by_year.csv): expression `d[d.gdp==100].year.max()`
- 273  <-  sheet `DATA_missingness_by_year` (missingness_by_year.csv): expression `d[d.gdp==100].n_rows.sum()`
- 1,860  <-  sheet `DATA_q2_label_balance` (q2_label_balance_by_year.csv): expression `d.n.sum()`
- 5  <-  sheet `DESIGN_settings` (design_settings.csv): [setting=horizon_years_q2] -> `value`

**[S8]**
- 11  <-  sheet `DESIGN_settings` (design_settings.csv): [setting=n_features_set_B] -> `value`
- 15  <-  sheet `DESIGN_settings` (design_settings.csv): [setting=n_features_set_A] -> `value`
- 4  <-  sheet `DESIGN_settings` (design_settings.csv): [setting=n_log1p_columns_set_B] -> `value`

**[S9]**
- 4  <-  sheet `DESIGN_fold_registry` (fold_registry.csv): expression `((d.Question=='Q1')&(d.Design=='Expanding')).sum()`
- 4  <-  sheet `DESIGN_fold_registry` (fold_registry.csv): expression `((d.Question=='Q2')&(d.Design=='Expanding')).sum()`
- 5  <-  sheet `DESIGN_fold_registry` (fold_registry.csv): expression `((d.Question=='Q1')&(d.Design=='Rolling')).sum()`
- 4  <-  sheet `DESIGN_fold_registry` (fold_registry.csv): expression `((d.Question=='Q2')&(d.Design=='Rolling')).sum()`
- 1990-2000  <-  sheet `DESIGN_fold_registry` (fold_registry.csv): [Question=Q1, Design=Expanding, Fold=1] -> `Train_years`
- 745  <-  sheet `DESIGN_fold_registry` (fold_registry.csv): [Question=Q1, Design=Expanding, Fold=1] -> `Train_rows`
- 2001-2005  <-  sheet `DESIGN_fold_registry` (fold_registry.csv): [Question=Q1, Design=Expanding, Fold=1] -> `Test_years`
- 330  <-  sheet `DESIGN_fold_registry` (fold_registry.csv): [Question=Q1, Design=Expanding, Fold=1] -> `Test_rows`
- 5  <-  sheet `DESIGN_settings` (design_settings.csv): [setting=horizon_years_q2] -> `value`
- 1990-1995  <-  sheet `DESIGN_fold_registry` (fold_registry.csv): [Question=Q2, Design=Expanding, Fold=1] -> `Train_years`
- 391  <-  sheet `DESIGN_fold_registry` (fold_registry.csv): [Question=Q2, Design=Expanding, Fold=1] -> `Train_rows`

**[S10]**
- 20  <-  sheet `DESIGN_settings` (design_settings.csv): [setting=search_iterations] -> `value`
- 5  <-  sheet `DESIGN_settings` (design_settings.csv): [setting=inner_cv_splits_country_grouped] -> `value`
- 5  <-  sheet `DESIGN_settings` (design_settings.csv): [setting=seeds_per_tree_model] -> `value`

**[S11]**
- 12.96  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Expanding, Set=B, model=Ridge] -> `RMSE_mean`
- 0.30  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Expanding, Set=B, model=Ridge] -> `RMSE_sd_folds`
- 12.86  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Rolling, Set=B, model=Ridge] -> `RMSE_mean`
- 0.20  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Rolling, Set=B, model=Ridge] -> `RMSE_sd_folds`

**[S12]**
- 11.00  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Expanding, Set=B, model=RF] -> `RMSE_mean`
- 0.48  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Expanding, Set=B, model=RF] -> `RMSE_sd_folds`
- 10.83  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Rolling, Set=B, model=RF] -> `RMSE_mean`
- 0.23  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Rolling, Set=B, model=RF] -> `RMSE_sd_folds`

**[S13]**
- 10.13  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Expanding, Set=B, model=XGB] -> `RMSE_mean`
- 0.30  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Expanding, Set=B, model=XGB] -> `RMSE_sd_folds`
- 10.22  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Rolling, Set=B, model=XGB] -> `RMSE_mean`
- 0.79  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Rolling, Set=B, model=XGB] -> `RMSE_sd_folds`

**[S14]**
- 2.88  <-  sheet `MAIN_q1_baselines_summary` (eval_q1_summary_baselines.csv): [Design=Expanding, Model=Last known share] -> `RMSE_mean`
- 1.18  <-  sheet `MAIN_q1_baselines_summary` (eval_q1_summary_baselines.csv): [Design=Expanding, Model=Last known share] -> `RMSE_sd_folds`
- 2.84  <-  sheet `MAIN_q1_baselines_summary` (eval_q1_summary_baselines.csv): [Design=Rolling, Model=Last known share] -> `RMSE_mean`
- 0.87  <-  sheet `MAIN_q1_baselines_summary` (eval_q1_summary_baselines.csv): [Design=Rolling, Model=Last known share] -> `RMSE_sd_folds`

**[S15]**
- 12.99  <-  sheet `MAIN_q1_baselines_summary` (eval_q1_summary_baselines.csv): [Design=Expanding, Model=Training mean] -> `RMSE_mean`
- 0.31  <-  sheet `MAIN_q1_baselines_summary` (eval_q1_summary_baselines.csv): [Design=Expanding, Model=Training mean] -> `RMSE_sd_folds`
- 12.87  <-  sheet `MAIN_q1_baselines_summary` (eval_q1_summary_baselines.csv): [Design=Rolling, Model=Training mean] -> `RMSE_mean`
- 0.20  <-  sheet `MAIN_q1_baselines_summary` (eval_q1_summary_baselines.csv): [Design=Rolling, Model=Training mean] -> `RMSE_sd_folds`

**[S16]**
- 12.96  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Expanding, Set=B, model=Ridge] -> `RMSE_mean`
- 12.86  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Rolling, Set=B, model=Ridge] -> `RMSE_mean`
- 12.99  <-  sheet `MAIN_q1_baselines_summary` (eval_q1_summary_baselines.csv): [Design=Expanding, Model=Training mean] -> `RMSE_mean`
- 12.87  <-  sheet `MAIN_q1_baselines_summary` (eval_q1_summary_baselines.csv): [Design=Rolling, Model=Training mean] -> `RMSE_mean`
- -0.020  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Expanding, Set=B, model=Ridge] -> `R2_mean`
- -0.004  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Rolling, Set=B, model=Ridge] -> `R2_mean`

**[S17]**
- 0.26  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Expanding, Set=B, model=RF] -> `R2_mean`
- 0.38  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Expanding, Set=B, model=XGB] -> `R2_mean`
- 0.0012  <-  sheet `MAIN_step13_paired_tests` (step13_paired_tests.csv): [Q=Q1, design=Expanding, Set=B, A=Ridge, B=RF] -> `p_holm`
- 0.0023  <-  sheet `MAIN_step13_paired_tests` (step13_paired_tests.csv): [Q=Q1, design=Expanding, Set=B, A=Ridge, B=XGB] -> `p_holm`
- 0.029  <-  sheet `MAIN_step13_paired_tests` (step13_paired_tests.csv): [Q=Q1, design=Expanding, Set=B, A=RF, B=XGB] -> `p_holm`
- 0.47  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Expanding, Set=B, model=RF] -> `RMSE_sd_seeds`
- 0.45  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Expanding, Set=B, model=XGB] -> `RMSE_sd_seeds`

**[S18]**
- 3  <-  sheet `MAIN_q1_window_table` (step12b_q1_window_table.csv): expression `pd.to_numeric(d.L,errors='coerce').min()`
- 9.81  <-  sheet `MAIN_q1_window_table` (step12b_q1_window_table.csv): expression `d[(d.Set=='B')&(d.model=='XGB')].groupby('L')['RMSE'].mean().min()`
- 10.25  <-  sheet `MAIN_q1_window_table` (step12b_q1_window_table.csv): expression `d[(d.Set=='B')&(d.model=='XGB')].groupby('L')['RMSE'].mean().max()`
- 12.93  <-  sheet `MAIN_q1_window_table` (step12b_q1_window_table.csv): expression `d[(d.Set=='B')&(d.model=='Ridge')].groupby('L')['RMSE'].mean().min()`
- 13.09  <-  sheet `MAIN_q1_window_table` (step12b_q1_window_table.csv): expression `d[(d.Set=='B')&(d.model=='Ridge')].groupby('L')['RMSE'].mean().max()`

**[S19]**
- 0.553  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=Logit] -> `Acc_mean`
- 0.043  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=Logit] -> `Acc_std`
- 0.551  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=Logit] -> `BalAcc_mean`
- 0.041  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=Logit] -> `BalAcc_std`
- 0.625  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=Logit] -> `AUC_mean`
- 0.056  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=Logit] -> `AUC_std`
- 0.773  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=Logit] -> `pct_pred1_mean`
- 0.132  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=Logit] -> `pct_pred1_std`

**[S20]**
- 0.675  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=RF] -> `Acc_mean`
- 0.021  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=RF] -> `Acc_std`
- 0.674  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=RF] -> `BalAcc_mean`
- 0.022  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=RF] -> `BalAcc_std`
- 0.689  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=RF] -> `AUC_mean`
- 0.027  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=RF] -> `AUC_std`
- 0.596  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=RF] -> `pct_pred1_mean`
- 0.078  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=RF] -> `pct_pred1_std`

**[S21]**
- 0.679  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=XGB] -> `Acc_mean`
- 0.013  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=XGB] -> `Acc_std`
- 0.678  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=XGB] -> `BalAcc_mean`
- 0.014  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=XGB] -> `BalAcc_std`
- 0.714  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=XGB] -> `AUC_mean`
- 0.030  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=XGB] -> `AUC_std`
- 0.603  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=XGB] -> `pct_pred1_mean`
- 0.059  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=XGB] -> `pct_pred1_std`

**[S22]**
- 0.925  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=-, model=Persistence] -> `Acc_mean`
- 0.014  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=-, model=Persistence] -> `Acc_std`
- 0.925  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=-, model=Persistence] -> `BalAcc_mean`
- 0.014  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=-, model=Persistence] -> `BalAcc_std`
- 0.925  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=-, model=Persistence] -> `AUC_mean`
- 0.014  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=-, model=Persistence] -> `AUC_std`
- 0.499  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=-, model=Persistence] -> `pct_pred1_mean`
- 0.003  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=-, model=Persistence] -> `pct_pred1_std`

**[S23]**
- 0.551  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=Logit] -> `BalAcc_mean`
- 0.773  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=Logit] -> `pct_pred1_mean`
- 0.50  <-  sheet `MAIN_q2_per_fold_ext` (q2_per_fold_extended_metrics.csv): expression `d[(d.design=='Expanding')&(d.Set=='B')&(d.model=='RF')].pct_true1.mean()`
- 0.645  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=Logit] -> `F1_mean`
- 0.669  <-  sheet `MAIN_q2_per_fold_ext` (q2_per_fold_extended_metrics.csv): expression `d[(d.design=='Expanding')&(d.Set=='B')&(d.model=='RF')].always1_F1.mean()`

**[S24]**
- 0.689  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=RF] -> `AUC_mean`
- 0.714  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Expanding, Set=B, model=XGB] -> `AUC_mean`
- 0.030  <-  sheet `MAIN_step13_paired_tests` (step13_paired_tests.csv): [Q=Q2, design=Expanding, Set=B, A=Logit, B=RF] -> `p_holm`
- 0.022  <-  sheet `MAIN_step13_paired_tests` (step13_paired_tests.csv): [Q=Q2, design=Expanding, Set=B, A=Logit, B=XGB] -> `p_holm`
- 0.670  <-  sheet `MAIN_step13_paired_tests` (step13_paired_tests.csv): [Q=Q2, design=Expanding, Set=B, A=RF, B=XGB] -> `p_holm`

**[S25]**
- 0.595  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Rolling, Set=B, model=Logit] -> `Acc_mean`
- 0.690  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Rolling, Set=B, model=RF] -> `Acc_mean`
- 0.698  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Rolling, Set=B, model=XGB] -> `Acc_mean`
- 0.929  <-  sheet `MAIN_q2_summary_ext` (q2_summary_extended_metrics.csv): [design=Rolling, Set=-, model=Persistence] -> `Acc_mean`

**[S26]**
- 5.77  <-  sheet `MAIN_step13_paired_tests` (step13_paired_tests.csv): [Q=Q1, design=Expanding, Set=B, A=Ridge, B=Last known share] -> `median_diff_A_minus_B`
- 4.39  <-  sheet `MAIN_step13_paired_tests` (step13_paired_tests.csv): [Q=Q1, design=Expanding, Set=B, A=RF, B=Last known share] -> `median_diff_A_minus_B`
- 3.78  <-  sheet `MAIN_step13_paired_tests` (step13_paired_tests.csv): [Q=Q1, design=Expanding, Set=B, A=XGB, B=Last known share] -> `median_diff_A_minus_B`
- <0.0001  <-  sheet `MAIN_step13_paired_tests` (step13_paired_tests.csv): [Q=Q1, design=Expanding, Set=B, A=XGB, B=Last known share] -> `p_holm`
- 71  <-  sheet `MAIN_step13_paired_tests` (step13_paired_tests.csv): expression `d[(d.Q=='Q1')&(d.design=='Expanding')&(d.Set=='B')&(d.A=='XGB')&(d.B=='Last known share')].n_countries.iloc[0]`

**[S27]**
- -0.368  <-  sheet `MAIN_step13_paired_tests` (step13_paired_tests.csv): [Q=Q2, design=Expanding, Set=B, A=Logit, B=Persistence] -> `mean_diff_A_minus_B`
- -0.258  <-  sheet `MAIN_step13_paired_tests` (step13_paired_tests.csv): [Q=Q2, design=Expanding, Set=B, A=RF, B=Persistence] -> `mean_diff_A_minus_B`
- -0.253  <-  sheet `MAIN_step13_paired_tests` (step13_paired_tests.csv): [Q=Q2, design=Expanding, Set=B, A=XGB, B=Persistence] -> `mean_diff_A_minus_B`
- <0.0001  <-  sheet `MAIN_step13_paired_tests` (step13_paired_tests.csv): [Q=Q2, design=Expanding, Set=B, A=XGB, B=Persistence] -> `p_holm`
- 66  <-  sheet `MAIN_q2_per_country` (eval_q2_per_country.csv): expression `(d[(d.design=='Expanding')&(d.model=='Persistence')].Acc==1).mean()*100`
- 1.000  <-  sheet `MAIN_q2_per_country` (eval_q2_per_country.csv): expression `d[(d.design=='Expanding')&(d.model=='Persistence')].Acc.max()`

**[S28]**
- 17  <-  sheet `MAIN_step13_paired_tests` (step13_paired_tests.csv): [Q=Q2, design=Expanding, Set=B, A=RF, B=Persistence] -> `median_rows_per_country`

**[S29]**
- 2.80  <-  sheet `MAIN_step14_perm_summary` (step14_permutation_importance_summary.csv): [Q=Q1, design=Expanding, Set=B, model=XGB, feature=energy_per_capita] -> `mean`
- 0.26  <-  sheet `MAIN_step14_perm_summary` (step14_permutation_importance_summary.csv): [Q=Q1, design=Expanding, Set=B, model=XGB, feature=energy_per_capita] -> `sd`
- 1.90  <-  sheet `MAIN_step14_perm_summary` (step14_permutation_importance_summary.csv): [Q=Q1, design=Expanding, Set=B, model=XGB, feature=population] -> `mean`
- 0.34  <-  sheet `MAIN_step14_perm_summary` (step14_permutation_importance_summary.csv): [Q=Q1, design=Expanding, Set=B, model=XGB, feature=population] -> `sd`
- 0.117  <-  sheet `MAIN_step14_perm_summary` (step14_permutation_importance_summary.csv): [Q=Q2, design=Expanding, Set=B, model=XGB, feature=energy_per_gdp] -> `mean`
- 0.016  <-  sheet `MAIN_step14_perm_summary` (step14_permutation_importance_summary.csv): [Q=Q2, design=Expanding, Set=B, model=XGB, feature=energy_per_gdp] -> `sd`

**[S30]**
- 2018  <-  sheet `MAIN_q1_per_year` (eval_q1_per_year.csv): [design=Expanding, Set=B, model=Ridge, year=2018] -> `year`
- -3.38  <-  sheet `MAIN_q1_per_year` (eval_q1_per_year.csv): [design=Expanding, Set=B, model=Ridge, year=2018] -> `Bias`
- -2.72  <-  sheet `MAIN_q1_per_year` (eval_q1_per_year.csv): [design=Expanding, Set=B, model=RF, year=2018] -> `Bias`
- -2.08  <-  sheet `MAIN_q1_per_year` (eval_q1_per_year.csv): [design=Expanding, Set=B, model=XGB, year=2018] -> `Bias`
- -1.02  <-  sheet `MAIN_q1_per_year` (eval_q1_per_year.csv): [design=Expanding, Set=-, model=Last known share, year=2018] -> `Bias`

**[S31]**
- 37.9  <-  sheet `MAIN_step17_maxpred_vs_train` (step17_max_prediction_vs_train_max.csv): [design=Expanding, fold=4, Set=B, model=RF] -> `max_pred`
- 51.1  <-  sheet `MAIN_step17_maxpred_vs_train` (step17_max_prediction_vs_train_max.csv): [design=Expanding, fold=4, Set=B, model=XGB] -> `max_pred`
- 74.3  <-  sheet `MAIN_step17_maxpred_vs_train` (step17_max_prediction_vs_train_max.csv): [design=Expanding, fold=4, Set=B, model=RF] -> `train_max`
- 1  <-  sheet `MAIN_step17_extrap_groups` (step17_extrapolation_residuals_by_group.csv): [design=Expanding, Set=B, model=RF, group=1. true share above training max] -> `n`
- -36.4  <-  sheet `MAIN_step17_extrap_groups` (step17_extrapolation_residuals_by_group.csv): [design=Expanding, Set=B, model=RF, group=3. CONTROL: high true share (>= 75% of train max), all inside range] -> `mean`
- -26.6  <-  sheet `MAIN_step17_extrap_groups` (step17_extrapolation_residuals_by_group.csv): [design=Expanding, Set=B, model=XGB, group=3. CONTROL: high true share (>= 75% of train max), all inside range] -> `mean`

**[S32]**
- 0.15  <-  sheet `MAIN_step17_q2_resid_target` (step17_q2_residuals_by_target_year.csv): [design=Expanding, Set=B, model=RF, label_year=2020] -> `Bias`
- 2020  <-  sheet `MAIN_step17_q2_resid_target` (step17_q2_residuals_by_target_year.csv): [design=Expanding, Set=B, model=RF, label_year=2020] -> `label_year`
- 0.18  <-  sheet `MAIN_step17_q2_resid_target` (step17_q2_residuals_by_target_year.csv): [design=Expanding, Set=B, model=RF, label_year=2022] -> `Bias`
- 2022  <-  sheet `MAIN_step17_q2_resid_target` (step17_q2_residuals_by_target_year.csv): [design=Expanding, Set=B, model=RF, label_year=2022] -> `label_year`
- 0.00  <-  sheet `MAIN_step17_q2_resid_target` (step17_q2_residuals_by_target_year.csv): [design=Expanding, Set=-, model=Persistence, label_year=2020] -> `Bias`

**[S33]**
- 12.45  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=VARIANT: log1p, narrow Ridge range, design=Expanding, Set=B, model=Ridge] -> `RMSE_mean`
- 12.63  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=VARIANT: log1p, narrow Ridge range, design=Rolling, Set=B, model=Ridge] -> `RMSE_mean`
- 12.96  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Expanding, Set=B, model=Ridge] -> `RMSE_mean`
- 12.86  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Rolling, Set=B, model=Ridge] -> `RMSE_mean`
- 12.99  <-  sheet `MAIN_q1_baselines_summary` (eval_q1_summary_baselines.csv): [Design=Expanding, Model=Training mean] -> `RMSE_mean`
- 10.99  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=VARIANT: raw features, narrow Ridge range, design=Expanding, Set=B, model=RF] -> `RMSE_mean`
- 10.13  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=VARIANT: raw features, narrow Ridge range, design=Expanding, Set=B, model=XGB] -> `RMSE_mean`
- 11.00  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Expanding, Set=B, model=RF] -> `RMSE_mean`
- 10.13  <-  sheet `MAIN_q1_summary_pipelines` (eval_q1_summary_all_pipelines.csv): [pipeline=MAIN: log1p, wide linear range, design=Expanding, Set=B, model=XGB] -> `RMSE_mean`

**[S34]**
- 5  <-  sheet `SENS_unseen_dropped_rows` (sensitivity_dropped_rows_per_fold.csv): expression `d[(d.Q=='Q1')&(d.design=='Expanding')].n_dropped.sum()`
- 1,212  <-  sheet `SENS_unseen_dropped_rows` (sensitivity_dropped_rows_per_fold.csv): expression `d[(d.Q=='Q1')&(d.design=='Expanding')].n_test.sum()`
- 2.88  <-  sheet `SENS_unseen_q1_summary` (sensitivity_q1_summary.csv): [design=Expanding, Set=-, model=Last known share, subset=all rows] -> `RMSE_mean`
- 2.34  <-  sheet `SENS_unseen_q1_summary` (sensitivity_q1_summary.csv): [design=Expanding, Set=-, model=Last known share, subset=seen countries only] -> `RMSE_mean`
- 11.00  <-  sheet `SENS_unseen_q1_summary` (sensitivity_q1_summary.csv): [design=Expanding, Set=B, model=RF, subset=all rows] -> `RMSE_mean`
- 10.91  <-  sheet `SENS_unseen_q1_summary` (sensitivity_q1_summary.csv): [design=Expanding, Set=B, model=RF, subset=seen countries only] -> `RMSE_mean`
- 10.13  <-  sheet `SENS_unseen_q1_summary` (sensitivity_q1_summary.csv): [design=Expanding, Set=B, model=XGB, subset=all rows] -> `RMSE_mean`
- 9.97  <-  sheet `SENS_unseen_q1_summary` (sensitivity_q1_summary.csv): [design=Expanding, Set=B, model=XGB, subset=seen countries only] -> `RMSE_mean`
- 0.675  <-  sheet `SENS_unseen_q2_summary` (sensitivity_q2_summary.csv): [design=Expanding, Set=B, model=RF, subset=all rows] -> `Acc_mean`
- 0.678  <-  sheet `SENS_unseen_q2_summary` (sensitivity_q2_summary.csv): [design=Expanding, Set=B, model=RF, subset=seen countries only] -> `Acc_mean`

**[S35]**
- 0.601  <-  sheet `SENS_s15_tercile_q2` (step15_tercile_q2_per_fold.csv): expression `d[d.model=='Logit'].Acc.mean()`
- 0.727  <-  sheet `SENS_s15_tercile_q2` (step15_tercile_q2_per_fold.csv): expression `d[d.model=='RF'].Acc.mean()`
- 0.728  <-  sheet `SENS_s15_tercile_q2` (step15_tercile_q2_per_fold.csv): expression `d[d.model=='XGB'].Acc.mean()`
- 0.997  <-  sheet `SENS_s15_tercile_q2` (step15_tercile_q2_per_fold.csv): expression `d[d.model=='Persistence'].Acc.mean()`

**[S36]**
- 13.19  <-  sheet `SENS_s15_complete_case_q1` (step15_complete_case_q1_per_fold.csv): expression `d[d.model=='Ridge'].RMSE.mean()`
- 11.09  <-  sheet `SENS_s15_complete_case_q1` (step15_complete_case_q1_per_fold.csv): expression `d[d.model=='RF'].RMSE.mean()`
- 10.50  <-  sheet `SENS_s15_complete_case_q1` (step15_complete_case_q1_per_fold.csv): expression `d[d.model=='RF (CC-trained)'].RMSE.mean()`
- 10.17  <-  sheet `SENS_s15_complete_case_q1` (step15_complete_case_q1_per_fold.csv): expression `d[d.model=='XGB'].RMSE.mean()`
- 9.74  <-  sheet `SENS_s15_complete_case_q1` (step15_complete_case_q1_per_fold.csv): expression `d[d.model=='XGB (CC-trained)'].RMSE.mean()`
- 2.39  <-  sheet `SENS_s15_complete_case_q1` (step15_complete_case_q1_per_fold.csv): expression `d[d.model=='Last known share'].RMSE.mean()`

**[S37]**
- 5  <-  sheet `DESIGN_settings` (design_settings.csv): [setting=seeds_per_tree_model] -> `value`
- 0.47  <-  sheet `MAIN_s15_seed_var_q1` (step15_seed_variation_q1.csv): [design=Expanding, Set=B, model=RF] -> `RMSE_sd_seeds`
- 0.45  <-  sheet `MAIN_s15_seed_var_q1` (step15_seed_variation_q1.csv): [design=Expanding, Set=B, model=XGB] -> `RMSE_sd_seeds`
- 0.020  <-  sheet `MAIN_s15_seed_var_q2` (step15_seed_variation_q2.csv): [design=Expanding, Set=B, model=RF] -> `Acc_sd_seeds`
- 0.015  <-  sheet `MAIN_s15_seed_var_q2` (step15_seed_variation_q2.csv): [design=Expanding, Set=B, model=XGB] -> `Acc_sd_seeds`

**[S38]**
- 5  <-  sheet `DESIGN_settings` (design_settings.csv): [setting=seeds_per_tree_model] -> `value`

**[S39]**
- 3.26  <-  sheet `SUPP_q1_summary` (step16_q1_summary.csv): [design=Expanding, model=TabPFN (SUPPLEMENTARY)] -> `RMSE_mean`
- 1.09  <-  sheet `SUPP_q1_summary` (step16_q1_summary.csv): [design=Expanding, model=TabPFN (SUPPLEMENTARY)] -> `RMSE_sd`
- 4.45  <-  sheet `SUPP_q1_summary` (step16_q1_summary.csv): [design=Rolling, model=TabPFN (SUPPLEMENTARY)] -> `RMSE_mean`
- 1.66  <-  sheet `SUPP_q1_summary` (step16_q1_summary.csv): [design=Rolling, model=TabPFN (SUPPLEMENTARY)] -> `RMSE_sd`
- 0.812  <-  sheet `SUPP_q2_summary` (step16_q2_summary.csv): [design=Expanding, model=TabPFN (SUPPLEMENTARY)] -> `Acc_mean`
- 0.058  <-  sheet `SUPP_q2_summary` (step16_q2_summary.csv): [design=Expanding, model=TabPFN (SUPPLEMENTARY)] -> `Acc_std`
- 0.884  <-  sheet `SUPP_q2_summary` (step16_q2_summary.csv): [design=Expanding, model=TabPFN (SUPPLEMENTARY)] -> `AUC_mean`
- 0.045  <-  sheet `SUPP_q2_summary` (step16_q2_summary.csv): [design=Expanding, model=TabPFN (SUPPLEMENTARY)] -> `AUC_std`
- 0.550  <-  sheet `SUPP_q2_summary` (step16_q2_summary.csv): [design=Expanding, model=TabPFN (SUPPLEMENTARY)] -> `pct_pred1_mean`

**[S40]**
- 2.88  <-  sheet `SUPP_q1_summary` (step16_q1_summary.csv): [design=Expanding, model=Last known share] -> `RMSE_mean`
- 2.84  <-  sheet `SUPP_q1_summary` (step16_q1_summary.csv): [design=Rolling, model=Last known share] -> `RMSE_mean`
- 0.925  <-  sheet `SUPP_q2_summary` (step16_q2_summary.csv): [design=Expanding, model=Persistence] -> `Acc_mean`
- 0.925  <-  sheet `SUPP_q2_summary` (step16_q2_summary.csv): [design=Expanding, model=Persistence] -> `AUC_mean`
- 0.498  <-  sheet `SUPP_q2_summary` (step16_q2_summary.csv): [design=Expanding, model=Persistence] -> `pct_pred1_mean`

**[S41]**
- 3.26  <-  sheet `SUPP_q1_summary` (step16_q1_summary.csv): [design=Expanding, model=TabPFN (SUPPLEMENTARY)] -> `RMSE_mean`
- 12.96  <-  sheet `SUPP_q1_summary` (step16_q1_summary.csv): [design=Expanding, model=Ridge] -> `RMSE_mean`
- 11.00  <-  sheet `SUPP_q1_summary` (step16_q1_summary.csv): [design=Expanding, model=RF] -> `RMSE_mean`
- 10.13  <-  sheet `SUPP_q1_summary` (step16_q1_summary.csv): [design=Expanding, model=XGB] -> `RMSE_mean`
- <0.0001  <-  sheet `SUPP_paired_tests` (step16_paired_tests.csv): [Q=Q1, design=Expanding, B=XGB] -> `p_holm`
- 0.000  <-  sheet `SUPP_paired_tests` (step16_paired_tests.csv): [Q=Q1, design=Expanding, B=Last known share] -> `median_diff_A_minus_B`
- 0.941  <-  sheet `SUPP_paired_tests` (step16_paired_tests.csv): [Q=Q1, design=Expanding, B=Last known share] -> `p_holm`
- 0.0069  <-  sheet `SUPP_paired_tests` (step16_paired_tests.csv): [Q=Q1, design=Rolling, B=Last known share] -> `p_holm`
- 5.49  <-  sheet `SUPP_q1_per_fold` (step16_q1_per_fold.csv): [design=Rolling, fold=1, model=TabPFN (SUPPLEMENTARY)] -> `RMSE`
- 6.43  <-  sheet `SUPP_q1_per_fold` (step16_q1_per_fold.csv): [design=Rolling, fold=4, model=TabPFN (SUPPLEMENTARY)] -> `RMSE`

**[S42]**
- 0.812  <-  sheet `SUPP_q2_summary` (step16_q2_summary.csv): [design=Expanding, model=TabPFN (SUPPLEMENTARY)] -> `Acc_mean`
- 0.553  <-  sheet `SUPP_q2_summary` (step16_q2_summary.csv): [design=Expanding, model=Logit] -> `Acc_mean`
- 0.675  <-  sheet `SUPP_q2_summary` (step16_q2_summary.csv): [design=Expanding, model=RF] -> `Acc_mean`
- 0.679  <-  sheet `SUPP_q2_summary` (step16_q2_summary.csv): [design=Expanding, model=XGB] -> `Acc_mean`
- 0.0002  <-  sheet `SUPP_paired_tests` (step16_paired_tests.csv): [Q=Q2, design=Expanding, B=XGB] -> `p_holm`
- 0.925  <-  sheet `SUPP_q2_summary` (step16_q2_summary.csv): [design=Expanding, model=Persistence] -> `Acc_mean`
- <0.0001  <-  sheet `SUPP_paired_tests` (step16_paired_tests.csv): [Q=Q2, design=Expanding, B=Persistence] -> `p_holm`
- 0.76  <-  sheet `SUPP_q2_per_fold` (step16_q2_per_fold.csv): [design=Expanding, fold=1, model=TabPFN (SUPPLEMENTARY)] -> `Acc`
- 0.89  <-  sheet `SUPP_q2_per_fold` (step16_q2_per_fold.csv): [design=Expanding, fold=4, model=TabPFN (SUPPLEMENTARY)] -> `Acc`

**[S43]**
- 0.07  <-  sheet `SUPP_q1_summary` (step16_q1_summary.csv): [design=Expanding, model=TabPFN (SUPPLEMENTARY)] -> `RMSE_sd_over_seeds_of_mean`

**[S44]**
- 1  <-  sheet `SENS_fc_runs` (run JSON files): expression `d[(d.Q=='Q2')&(d.fold==2)].n_inner_splits.iloc[0]`

**[S45]**
- 11.00  <-  sheet `SENS_fc_q1_summary` (forward_chaining_q1_summary.csv): [label=RF (MAIN)] -> `RMSE_mean`
- 0.48  <-  sheet `SENS_fc_q1_summary` (forward_chaining_q1_summary.csv): [label=RF (MAIN)] -> `RMSE_sd`
- 0.672  <-  sheet `SENS_fc_q2_summary` (forward_chaining_q2_summary.csv): [label=RF (MAIN), folds=2-4 (matched)] -> `Acc_mean`
- 0.684  <-  sheet `SENS_fc_q2_summary` (forward_chaining_q2_summary.csv): [label=RF (MAIN), folds=2-4 (matched)] -> `AUC_mean`

**[S46]**
- 7.82  <-  sheet `SENS_fc_q1_summary` (forward_chaining_q1_summary.csv): [label=RF (FC)] -> `RMSE_mean`
- 0.85  <-  sheet `SENS_fc_q1_summary` (forward_chaining_q1_summary.csv): [label=RF (FC)] -> `RMSE_sd`
- 0.686  <-  sheet `SENS_fc_q2_summary` (forward_chaining_q2_summary.csv): [label=RF (FC), folds=2-4 (matched)] -> `Acc_mean`
- 0.748  <-  sheet `SENS_fc_q2_summary` (forward_chaining_q2_summary.csv): [label=RF (FC), folds=2-4 (matched)] -> `AUC_mean`

**[S47]**
- 10.13  <-  sheet `SENS_fc_q1_summary` (forward_chaining_q1_summary.csv): [label=XGB (MAIN)] -> `RMSE_mean`
- 0.30  <-  sheet `SENS_fc_q1_summary` (forward_chaining_q1_summary.csv): [label=XGB (MAIN)] -> `RMSE_sd`
- 0.674  <-  sheet `SENS_fc_q2_summary` (forward_chaining_q2_summary.csv): [label=XGB (MAIN), folds=2-4 (matched)] -> `Acc_mean`
- 0.703  <-  sheet `SENS_fc_q2_summary` (forward_chaining_q2_summary.csv): [label=XGB (MAIN), folds=2-4 (matched)] -> `AUC_mean`

**[S48]**
- 8.56  <-  sheet `SENS_fc_q1_summary` (forward_chaining_q1_summary.csv): [label=XGB (FC)] -> `RMSE_mean`
- 0.51  <-  sheet `SENS_fc_q1_summary` (forward_chaining_q1_summary.csv): [label=XGB (FC)] -> `RMSE_sd`
- 0.694  <-  sheet `SENS_fc_q2_summary` (forward_chaining_q2_summary.csv): [label=XGB (FC), folds=2-4 (matched)] -> `Acc_mean`
- 0.757  <-  sheet `SENS_fc_q2_summary` (forward_chaining_q2_summary.csv): [label=XGB (FC), folds=2-4 (matched)] -> `AUC_mean`

**[S49]**
- 2.88  <-  sheet `SENS_fc_q1_summary` (forward_chaining_q1_summary.csv): [label=Last known share] -> `RMSE_mean`
- 3.26  <-  sheet `SENS_fc_q1_summary` (forward_chaining_q1_summary.csv): [label=TabPFN (SUPPLEMENTARY)] -> `RMSE_mean`
- 0.928  <-  sheet `SENS_fc_q2_summary` (forward_chaining_q2_summary.csv): [label=Persistence, folds=2-4 (matched)] -> `Acc_mean`
- 0.829  <-  sheet `SENS_fc_q2_summary` (forward_chaining_q2_summary.csv): [label=TabPFN (SUPPLEMENTARY), folds=2-4 (matched)] -> `Acc_mean`
- 0.928  <-  sheet `SENS_fc_q2_summary` (forward_chaining_q2_summary.csv): [label=Persistence, folds=2-4 (matched)] -> `AUC_mean`
- 0.896  <-  sheet `SENS_fc_q2_summary` (forward_chaining_q2_summary.csv): [label=TabPFN (SUPPLEMENTARY), folds=2-4 (matched)] -> `AUC_mean`

**[S50]**
- 16  <-  sheet `SENS_fc_best_params` (forward_chaining_best_params.csv): expression `d[(d.Q=='Q1')&(d.model=='RF')&(d.tuning=='FC')].max_depth.isna().sum()`
- 20  <-  sheet `SENS_fc_best_params` (forward_chaining_best_params.csv): expression `((d.Q=='Q1')&(d.model=='RF')&(d.tuning=='FC')).sum()`
- 0  <-  sheet `SENS_fc_best_params` (forward_chaining_best_params.csv): expression `d[(d.Q=='Q1')&(d.model=='RF')&(d.tuning=='MAIN')].max_depth.isna().sum()`
- 3  <-  sheet `SENS_fc_best_params` (forward_chaining_best_params.csv): expression `d[(d.Q=='Q1')&(d.model=='XGB')&(d.tuning=='FC')].max_depth.median()`
- 2  <-  sheet `SENS_fc_best_params` (forward_chaining_best_params.csv): expression `d[(d.Q=='Q1')&(d.model=='XGB')&(d.tuning=='MAIN')].max_depth.median()`
- 0.21  <-  sheet `SENS_fc_best_params` (forward_chaining_best_params.csv): expression `d[(d.Q=='Q1')&(d.model=='XGB')&(d.tuning=='FC')].learning_rate.median()`
- 0.013  <-  sheet `SENS_fc_best_params` (forward_chaining_best_params.csv): expression `d[(d.Q=='Q1')&(d.model=='XGB')&(d.tuning=='MAIN')].learning_rate.median()`
- 8.1  <-  sheet `SENS_fc_q1_dist_lastknown` (forward_chaining_q1_distance_to_last_known.csv): [label=RF (MAIN)] -> `mean`
- 4.9  <-  sheet `SENS_fc_q1_dist_lastknown` (forward_chaining_q1_distance_to_last_known.csv): [label=RF (FC)] -> `mean`
- 7.4  <-  sheet `SENS_fc_q1_dist_lastknown` (forward_chaining_q1_distance_to_last_known.csv): [label=XGB (MAIN)] -> `mean`
- 5.7  <-  sheet `SENS_fc_q1_dist_lastknown` (forward_chaining_q1_distance_to_last_known.csv): [label=XGB (FC)] -> `mean`
- 1.6  <-  sheet `SENS_fc_q1_dist_lastknown` (forward_chaining_q1_distance_to_last_known.csv): [label=TabPFN (SUPPLEMENTARY)] -> `mean`

**[S51]**
- 11.00  <-  sheet `SENS_fc_q1_summary` (forward_chaining_q1_summary.csv): [label=RF (MAIN)] -> `RMSE_mean`
- 7.82  <-  sheet `SENS_fc_q1_summary` (forward_chaining_q1_summary.csv): [label=RF (FC)] -> `RMSE_mean`
- 2.88  <-  sheet `SENS_fc_q1_summary` (forward_chaining_q1_summary.csv): [label=Last known share] -> `RMSE_mean`
- 5  <-  sheet `SENS_fc_q1_country_summ` (forward_chaining_q1_per_country_summary.csv): [model=RF (FC)] -> `n_better_than_last_known`
- 71  <-  sheet `SENS_fc_q1_country_summ` (forward_chaining_q1_per_country_summary.csv): [model=RF (FC)] -> `n_countries`
- 2  <-  sheet `SENS_fc_q1_country_summ` (forward_chaining_q1_per_country_summary.csv): [model=XGB (FC)] -> `n_better_than_last_known`
- 0.47  <-  sheet `MAIN_s15_seed_var_q1` (step15_seed_variation_q1.csv): [design=Expanding, Set=B, model=RF] -> `RMSE_sd_seeds`

**[S52]**
- 0.32  <-  sheet `SENS_fc_q2_disagree_pers` (forward_chaining_q2_disagreement_with_persistence.csv): [label=RF (MAIN)] -> `mean`
- 0.31  <-  sheet `SENS_fc_q2_disagree_pers` (forward_chaining_q2_disagreement_with_persistence.csv): [label=RF (FC)] -> `mean`
- 0.32  <-  sheet `SENS_fc_q2_disagree_pers` (forward_chaining_q2_disagreement_with_persistence.csv): [label=XGB (MAIN)] -> `mean`
- 0.31  <-  sheet `SENS_fc_q2_disagree_pers` (forward_chaining_q2_disagreement_with_persistence.csv): [label=XGB (FC)] -> `mean`
- 0.13  <-  sheet `SENS_fc_q2_disagree_pers` (forward_chaining_q2_disagreement_with_persistence.csv): [label=TabPFN (SUPPLEMENTARY)] -> `mean`

**[S53]**
- 32,147  <-  sheet `SENS_fc_best_params` (forward_chaining_best_params.csv): [Q=Q2, tuning=FC, fold=2, model=Logit, seed=42] -> `C`
- 2  <-  sheet `SENS_fc_best_params` (forward_chaining_best_params.csv): expression `d[(d.Q=='Q2')&(d.model=='Logit')&(d.tuning=='FC')].edge.sum()`
- 3  <-  sheet `SENS_fc_best_params` (forward_chaining_best_params.csv): expression `((d.Q=='Q2')&(d.model=='Logit')&(d.tuning=='FC')).sum()`
- 1  <-  sheet `SENS_fc_best_params` (forward_chaining_best_params.csv): expression `d[(d.Q=='Q1')&(d.model=='Ridge')&(d.tuning=='FC')].edge.sum()`
- 4  <-  sheet `SENS_fc_best_params` (forward_chaining_best_params.csv): expression `((d.Q=='Q1')&(d.model=='Ridge')&(d.tuning=='FC')).sum()`
- 4  <-  sheet `SENS_fc_best_params` (forward_chaining_best_params.csv): expression `d[(d.Q=='Q1')&(d.model=='Ridge')&(d.tuning=='MAIN')].edge.sum()`
- 4  <-  sheet `SENS_fc_best_params` (forward_chaining_best_params.csv): expression `((d.Q=='Q1')&(d.model=='Ridge')&(d.tuning=='MAIN')).sum()`

**[S54]**
- 44  <-  sheet `HYB_row_counts` (hybrid_row_counts.csv): expression `d[d.Q=='Q1'].train_dropped.sum()`
- 5  <-  sheet `HYB_row_counts` (hybrid_row_counts.csv): expression `d[d.Q=='Q1'].test_dropped.sum()`
- 0  <-  sheet `HYB_row_counts` (hybrid_row_counts.csv): expression `d[d.Q=='Q2'].train_dropped.sum()+d[d.Q=='Q2'].test_dropped.sum()`

**[S55]**
- 0.910  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=hybrid, model=Logit] -> `Acc_mean`
- 0.029  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=hybrid, model=Logit] -> `Acc_std`
- 0.917  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=lag-only, model=Logit] -> `Acc_mean`
- 0.553  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=MAIN (same rows), model=Logit] -> `Acc_mean`
- 0.981  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=hybrid, model=Logit] -> `AUC_mean`
- 0.981  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=lag-only, model=Logit] -> `AUC_mean`
- 0.533  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=hybrid, model=Logit] -> `pct_pred1_mean`

**[S56]**
- 0.917  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=hybrid, model=RF] -> `Acc_mean`
- 0.012  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=hybrid, model=RF] -> `Acc_std`
- 0.919  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=lag-only, model=RF] -> `Acc_mean`
- 0.675  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=MAIN (same rows), model=RF] -> `Acc_mean`
- 0.977  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=hybrid, model=RF] -> `AUC_mean`
- 0.976  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=lag-only, model=RF] -> `AUC_mean`
- 0.536  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=hybrid, model=RF] -> `pct_pred1_mean`

**[S57]**
- 0.923  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=hybrid, model=XGB] -> `Acc_mean`
- 0.008  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=hybrid, model=XGB] -> `Acc_std`
- 0.906  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=lag-only, model=XGB] -> `Acc_mean`
- 0.679  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=MAIN (same rows), model=XGB] -> `Acc_mean`
- 0.980  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=hybrid, model=XGB] -> `AUC_mean`
- 0.975  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=lag-only, model=XGB] -> `AUC_mean`
- 0.527  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=hybrid, model=XGB] -> `pct_pred1_mean`

**[S58]**
- 0.925  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=matching baseline, model=Persistence] -> `Acc_mean`
- 0.014  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=matching baseline, model=Persistence] -> `Acc_std`
- 0.925  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=matching baseline, model=Persistence] -> `AUC_mean`
- 0.498  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=matching baseline, model=Persistence] -> `pct_pred1_mean`

**[S59]**
- -0.007  <-  sheet `HYB_q2_energy_gain` (hybrid_q2_energy_metric_gain.csv): expression `d[d.model=='Logit'].Acc_gain_from_energy_metrics.mean()`
- -0.002  <-  sheet `HYB_q2_energy_gain` (hybrid_q2_energy_metric_gain.csv): expression `d[d.model=='RF'].Acc_gain_from_energy_metrics.mean()`
- 0.017  <-  sheet `HYB_q2_energy_gain` (hybrid_q2_energy_metric_gain.csv): expression `d[d.model=='XGB'].Acc_gain_from_energy_metrics.mean()`
- 0.053  <-  sheet `HYB_q2_energy_gain` (hybrid_q2_energy_metric_gain.csv): [model=XGB, fold=4] -> `Acc_gain_from_energy_metrics`
- 0.000  <-  sheet `HYB_q2_energy_gain` (hybrid_q2_energy_metric_gain.csv): expression `d[d.model=='Logit'].AUC_gain_from_energy_metrics.mean()`
- 0.002  <-  sheet `HYB_q2_energy_gain` (hybrid_q2_energy_metric_gain.csv): expression `d[d.model=='RF'].AUC_gain_from_energy_metrics.mean()`
- 0.005  <-  sheet `HYB_q2_energy_gain` (hybrid_q2_energy_metric_gain.csv): expression `d[d.model=='XGB'].AUC_gain_from_energy_metrics.mean()`
- 6  <-  sheet `HYB_paired_tests` (hybrid_paired_tests.csv): expression `len(d[d.Q=='Q2'])`
- 0.132  <-  sheet `HYB_paired_tests` (hybrid_paired_tests.csv): expression `d[d.Q=='Q2'].p_holm.min()`

**[S60]**
- 0.925  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=matching baseline, model=Persistence] -> `Acc_mean`
- 0.910  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=hybrid, model=Logit] -> `Acc_mean`
- 0.917  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=hybrid, model=RF] -> `Acc_mean`
- 0.923  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=hybrid, model=XGB] -> `Acc_mean`
- 0.917  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=lag-only, model=Logit] -> `Acc_mean`
- 0.919  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=lag-only, model=RF] -> `Acc_mean`
- 0.906  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=lag-only, model=XGB] -> `Acc_mean`
- 0.553  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=MAIN (same rows), model=Logit] -> `Acc_mean`
- 0.675  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=MAIN (same rows), model=RF] -> `Acc_mean`
- 0.679  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=MAIN (same rows), model=XGB] -> `Acc_mean`
- 0.533  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=hybrid, model=Logit] -> `pct_pred1_mean`
- 0.773  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=MAIN (same rows), model=Logit] -> `pct_pred1_mean`
- 0.977  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=hybrid, model=RF] -> `AUC_mean`
- 0.925  <-  sheet `HYB_q2_summary` (hybrid_q2_summary.csv): [group=matching baseline, model=Persistence] -> `AUC_mean`

**[S61]**
- 0.89  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=level, group=hybrid, model=Ridge] -> `RMSE_mean`
- 0.08  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=level, group=hybrid, model=Ridge] -> `RMSE_sd`
- 1.77  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=level, group=lag-only, model=Ridge] -> `RMSE_mean`
- 0.91  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=change, group=hybrid, model=Ridge] -> `RMSE_mean`
- 0.09  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=change, group=hybrid, model=Ridge] -> `RMSE_sd`
- 1.78  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=change, group=lag-only, model=Ridge] -> `RMSE_mean`

**[S62]**
- 1.63  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=level, group=hybrid, model=RF] -> `RMSE_mean`
- 0.19  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=level, group=hybrid, model=RF] -> `RMSE_sd`
- 1.85  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=level, group=lag-only, model=RF] -> `RMSE_mean`
- 0.89  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=change, group=hybrid, model=RF] -> `RMSE_mean`
- 0.12  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=change, group=hybrid, model=RF] -> `RMSE_sd`
- 1.78  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=change, group=lag-only, model=RF] -> `RMSE_mean`

**[S63]**
- 1.23  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=level, group=hybrid, model=XGB] -> `RMSE_mean`
- 0.15  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=level, group=hybrid, model=XGB] -> `RMSE_sd`
- 2.19  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=level, group=lag-only, model=XGB] -> `RMSE_mean`
- 0.68  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=change, group=hybrid, model=XGB] -> `RMSE_mean`
- 0.12  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=change, group=hybrid, model=XGB] -> `RMSE_sd`
- 1.79  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=change, group=lag-only, model=XGB] -> `RMSE_mean`

**[S64]**
- 1.79  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=reference, group=matching baseline, model=Previous-year share] -> `RMSE_mean`
- 0.20  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=reference, group=matching baseline, model=Previous-year share] -> `RMSE_sd`

**[S65]**
- 1.60  <-  sheet `HYB_q1_per_fold` (hybrid_q1_per_fold.csv): [variant=reference, group=matching baseline, model=Previous-year share, fold=1] -> `RMSE`
- 1.64  <-  sheet `HYB_q1_per_fold` (hybrid_q1_per_fold.csv): [variant=reference, group=matching baseline, model=Previous-year share, fold=2] -> `RMSE`
- 1.99  <-  sheet `HYB_q1_per_fold` (hybrid_q1_per_fold.csv): [variant=reference, group=matching baseline, model=Previous-year share, fold=3] -> `RMSE`
- 1.92  <-  sheet `HYB_q1_per_fold` (hybrid_q1_per_fold.csv): [variant=reference, group=matching baseline, model=Previous-year share, fold=4] -> `RMSE`
- 2.35  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=reference, group=reference baseline, model=Last known share] -> `RMSE_mean`
- 12.86  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=reference, group=MAIN (same rows), model=Ridge] -> `RMSE_mean`
- 10.91  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=reference, group=MAIN (same rows), model=RF] -> `RMSE_mean`
- 9.97  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=reference, group=MAIN (same rows), model=XGB] -> `RMSE_mean`
- 1.85  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=level, group=lag-only, model=RF] -> `RMSE_mean`
- 2.19  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=level, group=lag-only, model=XGB] -> `RMSE_mean`

**[S66]**
- 1.77  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=level, group=lag-only, model=Ridge] -> `RMSE_mean`
- 0.89  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=level, group=hybrid, model=Ridge] -> `RMSE_mean`
- 0.89  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=change, group=hybrid, model=RF] -> `RMSE_mean`
- 0.68  <-  sheet `HYB_q1_summary` (hybrid_q1_summary.csv): [variant=change, group=hybrid, model=XGB] -> `RMSE_mean`
- 6  <-  sheet `HYB_paired_tests` (hybrid_paired_tests.csv): expression `len(d[(d.Q=='Q1')&d.B.str.startswith('lag-only')])`
- <0.0001  <-  sheet `HYB_paired_tests` (hybrid_paired_tests.csv): expression `d[(d.Q=='Q1')&d.B.str.startswith('lag-only')].p_holm.max()`
- <0.0001  <-  sheet `HYB_paired_tests` (hybrid_paired_tests.csv): expression `d[(d.Q=='Q1')&(d.variant=='change')&d.B.str.startswith('matching')].p_holm.max()`
- 0.047  <-  sheet `HYB_paired_tests` (hybrid_paired_tests.csv): [Q=Q1, variant=level, A=hybrid RF, B=matching baseline: Previous-year share] -> `p_holm`
- 0.0022  <-  sheet `HYB_paired_tests` (hybrid_paired_tests.csv): [Q=Q1, variant=level, A=hybrid XGB, B=matching baseline: Previous-year share] -> `p_holm`

**[S67]**
- 1.77  <-  sheet `HYB_ridge_ablation` (hybrid_ridge_feature_ablation.csv): expression `d[d.config=='lag only'].RMSE.mean()`
- 1.77  <-  sheet `HYB_ridge_ablation` (hybrid_ridge_feature_ablation.csv): expression `d[d.config.str.startswith('lag + level')].RMSE.mean()`
- 1.77  <-  sheet `HYB_ridge_ablation` (hybrid_ridge_feature_ablation.csv): expression `d[d.config.str.startswith('lag + all other')].RMSE.mean()`
- 0.90  <-  sheet `HYB_ridge_ablation` (hybrid_ridge_feature_ablation.csv): expression `d[d.config.str.startswith('lag + energy and fossil')].RMSE.mean()`
- 0.89  <-  sheet `HYB_ridge_ablation` (hybrid_ridge_feature_ablation.csv): expression `d[d.config.str.startswith('full hybrid')].RMSE.mean()`

**[S68]**
- 4  <-  sheet `HYB_best_params` (hybrid_best_params.csv): expression `d[(d.Q=='Q1')&(d.variant=='level')&(d.group=='lag-only')&(d.model=='Ridge')].edge.sum()`
- 4  <-  sheet `HYB_best_params` (hybrid_best_params.csv): expression `((d.Q=='Q1')&(d.variant=='level')&(d.group=='lag-only')&(d.model=='Ridge')).sum()`
- 2  <-  sheet `HYB_best_params` (hybrid_best_params.csv): expression `d[(d.Q=='Q2')&(d.group=='lag-only')&(d.model=='Logit')].edge.sum()`
- 0  <-  sheet `HYB_best_params` (hybrid_best_params.csv): expression `d[(d.group=='hybrid')&d.model.isin(['Ridge','Logit'])].edge.sum()`

**[S69]**
- 2018  <-  sheet `DESIGN_settings` (design_settings.csv): [setting=q1_last_year] -> `value`
- 2022  <-  sheet `MAIN_step17_q2_resid_target` (step17_q2_residuals_by_target_year.csv): expression `d.label_year.max()`
- 54.4  <-  sheet `DATA_missingness_by_year` (missingness_by_year.csv): expression `d.nuclear_cons_change_pct.min()`
- 57.4  <-  sheet `DATA_missingness_by_year` (missingness_by_year.csv): expression `d.nuclear_cons_change_pct.max()`
- 1  <-  sheet `SENS_fc_runs` (run JSON files): expression `d.n_inner_splits.min()`
- 3  <-  sheet `SENS_fc_runs` (run JSON files): expression `d.n_inner_splits.max()`

