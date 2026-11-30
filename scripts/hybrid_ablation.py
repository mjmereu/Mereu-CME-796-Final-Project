# Small diagnostic (Q1, Ridge only, same tuning as MAIN): which Set B features carry the gain from the energy metrics once the lag is present?
# Lag-only vs lag + one feature group vs the full hybrid. Level target, expanding folds, seed 42, kept rows as in the hybrid run.
import sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts'); from step16_prep import prep
g = globals(); prep(g)
hist = countries[countries[TARGET].notna()][['country', 'year', TARGET]]; KEY = hist.set_index(['country', 'year'])[TARGET]
def lag1(df): return pd.Series(KEY.reindex(pd.MultiIndex.from_arrays([df['country'].values, df['year'].values - 1])).values, index=df.index)
CHG = ['energy_cons_change_pct', 'fossil_cons_change_pct', 'coal_cons_change_pct', 'gas_cons_change_pct', 'oil_cons_change_pct', 'nuclear_cons_change_pct']
LEV = ['energy_per_gdp', 'energy_per_capita', 'gdp', 'population']
CFG = {'lag only': [], 'lag + level features (gdp, population, energy per capita, energy per GDP)': LEV, 'lag + nuclear_share_elec': ['nuclear_share_elec'],
       'lag + same-year consumption changes (6 change_pct columns)': CHG, 'lag + energy and fossil consumption change only': ['energy_cons_change_pct', 'fossil_cons_change_pct'],
       'lag + all other Set B features except consumption changes': LEV + ['nuclear_share_elec'], 'full hybrid (lag + all Set B)': FEAT_B}
rows = []
for fold, st in enumerate(Q1_EXP, 1):
    tr, te = q1_fold(q1, *st); tr = tr.assign(lag1=lag1(tr)); te = te.assign(lag1=lag1(te)); tr = tr[tr.lag1.notna()]; te = te[te.lag1.notna()]
    for name, extra in CFG.items():
        feats = ['lag1'] + extra; seed = 42
        cv = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
        s = RandomizedSearchCV(make_pipe('Ridge', seed, True), SPACES['Ridge'], n_iter=N_ITER, cv=cv, scoring='neg_root_mean_squared_error', random_state=seed, n_jobs=-1).fit(tr[feats], tr[TARGET], groups=tr['country'])
        pred = np.clip(s.predict(te[feats]), 0, 100); rows.append(dict(fold=fold, config=name, n_features=len(feats), **reg_metrics(te[TARGET], pred)))
d = pd.DataFrame(rows); d.round(4).to_csv(f'{RESULTS_DIR}/hybrid_ridge_feature_ablation.csv', index=False)
t = d.pivot_table(index='config', columns='fold', values='RMSE'); t['mean'] = t.mean(axis=1); print(t.loc[list(CFG)].round(3).to_string())
