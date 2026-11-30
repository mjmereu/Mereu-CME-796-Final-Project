# Limitations notes (running list for the report)

- **Q1 capped at 2018:** gdp and energy_per_gdp are 100% missing for 2019-2022 (273 of 273 rows) and 0% missing for 1990-2018 (0 of 1,957). Test years 2019-2022 would have constant-median features and an unseen missing flag, so Q1 stops at 2018. Q1 = 1,957 rows, 75 countries.
- **Cutoffs:** the feature-completeness-by-year table (results/step3_completeness_by_year.csv, results/missingness_by_year.csv) supports both the 1990 start and the 2018 cap.
- **nuclear_cons_change_pct:** about 55% missing in every year (54.4% to 57.4%). Structural, many countries have no nuclear. Median imputation + missing indicator kept, nothing changed.
- Q2 is unaffected (feature years 1990-2017, gdp / energy_per_gdp non-missing in every fold).
- Optional, ask first: separate Q1 run on 2019-2022 with a feature set without gdp and energy_per_gdp.

# Analysis notes (Q1 walk-forward results)

- Correction (tree models vs Ridge): trees beating Ridge in the last fold of Set A (expanding fold 4, rolling fold 5) does NOT support the extrapolation hypothesis. That hypothesis predicts trees struggle at higher shares, not that they do better. Earlier note withdrawn.
- Set A, rolling: XGB beats Ridge in folds 1, 3 and 5 (not only the last fold). Set B: both trees beat Ridge in every fold, expanding and rolling.
- Extrapolation idea to test directly in the residual analysis (Steps 15/17): check whether tree predictions top out near the maximum share seen in training, and plot error vs. actual share.
- Optional later (not built, user decides after main results): robustness variant tuning with forward-chaining splits inside each training window instead of country-grouped inner CV.

# Pipeline decisions log

- MAIN pipeline: log1p on gdp, population, energy_per_capita, energy_per_gdp, fossil_fuel_consumption (Set A only) before imputation/scaling, same for all models. Linear search ranges widened to 1e-5..1e5 (Ridge alpha, Logit C).
- Labeled variants kept (not main): (a) raw features, narrow linear ranges (results/q1_runs_raw, q2_runs_raw; Q1 all folds, Q2 fold 1); (b) log1p with narrow linear ranges 1e-3..1e3 (results/q1_runs_log1p_narrow, q2_runs_log1p_narrow; Q1 Ridge all folds, Q2 fold 1).
- Q1 Ridge Set B: wide-range results are MAIN (RMSE 12.96 expanding, 12.86 rolling); narrow-range (12.45, 12.63) is a labeled sensitivity variant. Linear signal on Set B is "very weak" (not "none"): the wide search shrinks to a constant prediction, RMSE about equal to the training-mean baseline (12.99 / 12.87).
- The "edge" flag for Ridge Set B alpha is NOT meaningful: any alpha above about 1e4 gives the same (constant) prediction, so hitting the upper bound is not a tuning-range problem. Edge flags for Ridge Set A and for Logit are still informative.
- Set A is leaky (fossil_fuel_consumption with energy_per_capita * population reconstructs fossil share; fossil, nuclear, renewable shares sum to ~100%). Label it "A (leaky)" everywhere; no claims about beating a baseline using Set A.
- Q2 tuning used F1 on the positive class, which rewards over-predicting class 1 (always-predict-1 at ~50/50 gets F1 ~0.667). Report balanced accuracy and ROC-AUC alongside; re-tuning on a different score is an open option, not done.

# Step 12b wording (corrected)
- No clear effect of window length. The tree gain at 5-10 year windows (vs 3 years or "all") is about 0.4 RMSE for XGB and 0.6-0.8 for RF on Set B, only 1-2x the seed SD (0.4-0.5), from one train/test split per block. Ridge on Set B is flat (near-constant model). Q2: no steady trend for the trees; Logit is lower with more history but near chance anyway.
- The short-window pattern for Set A (leaky) linear models is not a headline finding (leaky features).
- Q2 "15-year" window does not exist for the 2006-2010 block (would start before 1990), so the Q2 15-year mean covers 2 of 3 blocks.

# Statistical caveats (Step 13)
- Countries are not independent (shared global trends, technology and policy waves, common shocks like 2008-09 and 2020), so Wilcoxon p-values across countries are indicative, not exact. n is about 68-75 countries; Holm correction within each family.

# Reminders for later steps
- Step 17 (residuals by year): report SIGNED mean residual per test year (bias), not only absolute error.
- Extrapolation check (trees topping out near the max training share; error vs actual share) goes in the residual analysis.
- Step 15 (robustness) and Step 17 not started.
