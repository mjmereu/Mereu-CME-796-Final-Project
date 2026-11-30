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

# Step 13 sanity check (done) and interpretation notes
- Q1 rolling Ridge-vs-RF (+1.394) and Ridge-vs-XGB (+1.385) are NOT identical, they only both round to 1.39. RF-vs-XGB (+0.403) is a median of per-country differences, not the difference of the two medians (1.394 - 1.385 would be ~0). No pooling or copy error (recomputed from the per-country table: mean paired differences are +1.37, +1.70, +0.33).
- Q2 vs persistence: persistence has per-country accuracy exactly 1.000 for 66% of countries, so its median is 1.000. The median of paired differences (RF -0.141, XGB -0.146) differs from the difference of medians (RF 0.706 - 1.0 = -0.294, XGB 0.771 - 1.0 = -0.229) because the median of differences is not the difference of medians. Mean paired differences (RF -0.258, XGB -0.253, Logit -0.368) are closer to the difference of medians. Recomputing per-country accuracy directly from the raw predictions matches the Stage 5 table. step13_paired_tests.csv now also has mean paired difference and both medians.
- Low power for Q2 per-country tests: per-country Q2 accuracy rests on about 17 test rows per country (median 17, mean 16.8, expanding), so many countries sit at 0 or 1 and ties/zeros are common (n_nonzero 48-61 of 68).
- INTERPRETATION (not a proven result): Set B permutation importance is dominated by slow-moving country-level features (population, energy_per_capita, energy_per_gdp, gdp), so the models likely act partly as country identifiers (recognizing which country a row is from) rather than learning an energy-transition mechanism. Not tested directly here.
- Git: only the branch claude/cme796-analysis was pushed; main was not touched. No further commits or pushes unless the user asks.

# Step 16 TabPFN (SUPPLEMENTARY; outside class methods)
- TabPFN is a pretrained model that was NOT tuned on this project's data (no tuning is planned; it only conditions on each fold's training window at fit time). It is not a class method and must be labeled SUPPLEMENTARY everywhere, kept out of the headline model comparison.
- STATUS: BLOCKED. pip install tabpfn works (tabpfn 10.3.0, needs jinja2), but the pretrained weights cannot be fetched: (1) the environment network policy denies huggingface.co (proxy 403 "no rule or network setting allows this host"), and (2) the default checkpoint (Prior-Labs/tabpfn_3_5) is a gated Hugging Face model that requires accepting its terms and a read token. Nothing was worked around. No TabPFN results exist; none are mocked.
- Planned design once unblocked: Set B, expanding (rolling if runtime is fine), same folds and the same Q2 gap rule, no tuning, input = our log1p + median imputer (+ missing indicators) so it sees the same features as the other models, same preprocessing in every fold; per-fold and mean +/- SD vs Ridge/Logit, RF, XGB and the baselines; a separate small Holm-corrected paired-test family; included in the Step 17 residual-by-year analysis.
- TabPFN blocker, exact requirements (supersedes the status line above): (a) a Prior Labs account with the license accepted (https://ux.priorlabs.ai, Licenses tab) and its API key set as TABPFN_TOKEN in the session environment; (b) network access for the weight download: huggingface.co is denied by the proxy (403), and the license check may need ux.priorlabs.ai too (not tested). Do not paste the token in chat.

# Step 17 wording: negative drift in Q1 residuals
- Ridge on Set B is near-constant (it predicts roughly the training mean) and it also drifts negative over the test years (-3.4 by 2018, expanding). The negative drift over time is therefore mostly a stale-training-mean / rising-share effect (renewable shares rise while the training window is older), not something specific to tree models. Last-known-share also drifts (about -1.0 by 2018).
