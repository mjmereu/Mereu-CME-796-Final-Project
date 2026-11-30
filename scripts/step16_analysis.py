# Step 16 analysis (SUPPLEMENTARY): per-fold + summary tables vs Ridge/Logit, RF, XGB (Set B, MAIN pipeline) and baselines;
# separate Step 13 Holm family; Step 17 residuals by year. Reads saved runs in results/step16_runs and existing MAIN results/predictions.
import sys, os, json, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts'); from step16_prep import prep
g = globals(); prep(g)
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = RESULTS_DIR; RUNS16 = f'{R}/step16_runs'
SUP = 'TabPFN (SUPPLEMENTARY)'
def loadp(d, pre): return pd.concat([pd.read_csv(f'{d}/{f}') for f in sorted(os.listdir(d)) if f.startswith(pre) and f.endswith('_preds.csv')], ignore_index=True)
def loadj(d, pre): return pd.DataFrame([json.load(open(f'{d}/{f}')) for f in sorted(os.listdir(d)) if f.startswith(pre) and f.endswith('.json')])
T1, T2 = loadp(RUNS16, 'Q1_'), loadp(RUNS16, 'Q2_')
J = loadj(RUNS16, '')
print('TabPFN runs:', len(J), '(expected 5 seeds x (9 Q1 + 8 Q2 folds) = 85) | version', J['tabpfn_version'].iloc[0], '| total fit min', round(J['seconds'].sum() / 60, 1))
assert len(J) == 85
# row-count check vs fold definitions
for q, setups_all, fn, df in [('Q1', {'Expanding': Q1_EXP, 'Rolling': Q1_ROLL}, q1_fold, q1), ('Q2', {'Expanding': Q2_EXP, 'Rolling': Q2_ROLL}, q2_fold, q2)]:
    for d, st in setups_all.items():
        for f, s in enumerate(st, 1):
            tr, te = fn(df, *s); j = J[(J.Q == q) & (J.design == d) & (J.fold == f)]
            assert (j.n_train == len(tr)).all() and (j.n_test == len(te)).all() and len(j) == 5
print('train/test sizes match the fold definitions')

# ---------------- Q1 per fold ----------------
rows = []
for k, gdf in T1.groupby(['design', 'fold', 'seed']):
    rows.append(dict(design=k[0], fold=k[1], seed=k[2], **reg_metrics(gdf['actual'], gdf['predicted'])))
t1s = pd.DataFrame(rows)
t1 = t1s.groupby(['design', 'fold']).agg(RMSE=('RMSE', 'mean'), RMSE_seed_sd=('RMSE', 'std'), MAE=('MAE', 'mean'), R2=('R2', 'mean')).reset_index()
t1['Clipped'] = t1.merge(J[J.Q == 'Q1'].groupby(['design', 'fold'])['Clipped'].sum().reset_index(), on=['design', 'fold'])['Clipped'].values
t1['model'] = SUP; t1['Set'] = 'B'
pf1 = pd.read_csv(f'{R}/eval_q1_per_fold_all_pipelines.csv'); pf1 = pf1[pf1.pipeline.str.startswith('MAIN') & (pf1.Set == 'B')]
bl1 = pd.read_csv(f'{R}/eval_q1_per_fold_baselines.csv').assign(Set='-')
q1_tab = pd.concat([pf1[['design', 'fold', 'Set', 'model', 'RMSE', 'MAE', 'R2']], bl1[['design', 'fold', 'Set', 'model', 'RMSE', 'MAE', 'R2']],
                    t1[['design', 'fold', 'Set', 'model', 'RMSE', 'MAE', 'R2']]], ignore_index=True)
q1_tab.round(4).to_csv(f'{R}/step16_q1_per_fold.csv', index=False)
ORD1 = ['Ridge', 'RF', 'XGB', 'Last known share', 'Training mean', SUP]
for d in ['Expanding', 'Rolling']:
    for m in ['RMSE', 'MAE', 'R2']:
        print(f'Q1 {d} Set B, {m} per fold'); print(q1_tab[q1_tab.design == d].pivot_table(index='fold', columns='model', values=m)[ORD1].round(3).to_string()); print()
s1 = q1_tab.groupby(['design', 'model']).agg(RMSE_mean=('RMSE', 'mean'), RMSE_sd=('RMSE', 'std'), MAE_mean=('MAE', 'mean'), MAE_sd=('MAE', 'std'), R2_mean=('R2', 'mean'), R2_sd=('R2', 'std')).reset_index()
sd_seed = t1s.groupby(['design', 'seed'])['RMSE'].mean().groupby('design').std()
s1['RMSE_sd_over_seeds_of_mean'] = np.where(s1.model == SUP, s1.design.map(sd_seed), np.nan)
s1['model'] = pd.Categorical(s1['model'], ORD1, ordered=True); s1 = s1.sort_values(['design', 'model']); s1.round(3).to_csv(f'{R}/step16_q1_summary.csv', index=False)
print('Q1 mean +/- SD across folds'); print(s1.round(3).to_string(index=False)); print('clipped predictions (summed over seeds):', t1.groupby('design')['Clipped'].sum().to_dict())

# ---------------- Q2 per fold ----------------
rows = []
for k, gdf in T2.groupby(['design', 'fold', 'seed']):
    y, p, pr = gdf['actual'], gdf['predicted'], gdf['proba']
    rows.append(dict(design=k[0], fold=k[1], seed=k[2], Acc=accuracy_score(y, p), F1=f1_score(y, p), BalAcc=balanced_accuracy_score(y, p), AUC=roc_auc_score(y, pr), pct_pred1=p.mean(), pct_true1=y.mean()))
t2s = pd.DataFrame(rows)
t2 = t2s.groupby(['design', 'fold']).mean(numeric_only=True).reset_index().drop(columns='seed'); t2['model'] = SUP; t2['Set'] = 'B'
ext = pd.read_csv(f'{R}/q2_per_fold_extended_metrics.csv'); ext = ext[ext.Set.isin(['B', '-'])]
cols2 = ['design', 'fold', 'Set', 'model', 'Acc', 'F1', 'BalAcc', 'AUC', 'pct_pred1', 'pct_true1']
q2_tab = pd.concat([ext[cols2], t2[cols2]], ignore_index=True); q2_tab.round(4).to_csv(f'{R}/step16_q2_per_fold.csv', index=False)
ORD2 = ['Logit', 'RF', 'XGB', 'Persistence', SUP]
for d in ['Expanding', 'Rolling']:
    for m in ['Acc', 'F1', 'BalAcc', 'AUC', 'pct_pred1']:
        print(f'Q2 {d} Set B, {m} per fold'); print(q2_tab[q2_tab.design == d].pivot_table(index='fold', columns='model', values=m)[ORD2].round(3).to_string()); print()
    print('true class-1 share per fold:', q2_tab[(q2_tab.design == d) & (q2_tab.model == 'RF')].set_index('fold')['pct_true1'].round(3).to_dict(), '\n')
m2 = ['Acc', 'F1', 'BalAcc', 'AUC', 'pct_pred1']
s2 = q2_tab.groupby(['design', 'model'])[m2].agg(['mean', 'std']); s2.columns = [f'{a}_{b}' for a, b in s2.columns]; s2 = s2.reset_index()
s2['model'] = pd.Categorical(s2['model'], ORD2, ordered=True); s2 = s2.sort_values(['design', 'model'])
sd2 = t2s.groupby(['design', 'seed'])[['Acc', 'AUC']].mean().groupby('design').std().add_suffix('_sd_over_seeds_of_mean')
s2 = s2.merge(sd2.reset_index().assign(model=pd.Categorical([SUP] * len(sd2), ORD2, ordered=True)), on=['design', 'model'], how='left'); s2.round(3).to_csv(f'{R}/step16_q2_summary.csv', index=False)
print('Q2 mean +/- SD across folds'); print(s2.round(3).to_string(index=False))

# ---------------- Step 13: separate Holm family for TabPFN (Set B) ----------------
q1c, q2c = pd.read_csv(f'{R}/eval_q1_per_country.csv'), pd.read_csv(f'{R}/eval_q2_per_country.csv')
T1['err'] = T1['predicted'] - T1['actual']; T2['correct'] = (T2['actual'] == T2['predicted']).astype(int)
tp1 = T1.groupby(['design', 'country', 'seed'])['err'].agg(MAE=lambda e: e.abs().mean(), n='size').reset_index().groupby(['design', 'country'])[['MAE', 'n']].mean().reset_index()
tp2 = T2.groupby(['design', 'country', 'seed'])['correct'].agg(Acc='mean', n='size').reset_index().groupby(['design', 'country'])[['Acc', 'n']].mean().reset_index()
def ptest(a, b):
    d = (a - b).dropna(); nz = d[d != 0]
    return len(d), len(nz), float(d.median()), float(d.mean()), (1.0 if len(nz) == 0 else wilcoxon(nz).pvalue)
rows = []
for Q, d, metric, lin, base, main_tab, tp in [(q, d, mt, l, b, mtab, tpf) for q, mt, l, b, mtab, tpf in [('Q1', 'MAE', 'Ridge', 'Last known share', q1c, tp1), ('Q2', 'Acc', 'Logit', 'Persistence', q2c, tp2)] for d in ['Expanding', 'Rolling']]:
    t = main_tab[main_tab.design == d]
    ser = {m: t[(t.Set == 'B') & (t.model == m)].set_index('country')[metric] for m in [lin, 'RF', 'XGB']}
    ser[base] = t[(t.Set == '-') & (t.model == base)].set_index('country')[metric]
    ser[SUP] = tp[tp.design == d].set_index('country')[metric]
    fam = []
    for b in [lin, 'RF', 'XGB', base]:
        n, nz, med, mean, p = ptest(ser[SUP], ser[b]); lower = metric == 'MAE'
        better = SUP if ((med < 0) if lower else (med > 0)) else (b if med != 0 else 'tie')
        fam.append(dict(Q=Q, design=d, Set='B', metric=metric, A=SUP, B=b, n_countries=n, n_nonzero=nz, median_diff_A_minus_B=round(med, 3), mean_diff_A_minus_B=round(mean, 3),
                        median_A=round(float(ser[SUP].median()), 3), median_B=round(float(ser[b].median()), 3), better_by_median=better, p_raw=p))
    fam = pd.DataFrame(fam); fam['p_holm'] = multipletests(fam['p_raw'], method='holm')[1]; fam['family'] = 'SUPPLEMENTARY TabPFN family (Set B), Holm within 4 tests'; rows.append(fam)
tests = pd.concat(rows, ignore_index=True); tests.round(5).to_csv(f'{R}/step16_paired_tests.csv', index=False)
print('\nStep 13, separate TabPFN family (negative diff = TabPFN better for MAE; positive = TabPFN better for Acc)')
print(tests[['Q', 'design', 'B', 'n_countries', 'n_nonzero', 'median_diff_A_minus_B', 'mean_diff_A_minus_B', 'median_A', 'median_B', 'better_by_median', 'p_raw', 'p_holm']].round(4).to_string(index=False))

# ---------------- Step 17: residuals by year ----------------
P1 = loadp(f'{R}/q1_runs_log1p', ''); P1['Set'] = P1['featset'].map({'A': 'A (leaky)', 'B': 'B'}); P1 = P1[P1.Set == 'B']
P1 = pd.concat([P1, q1_base_preds.assign(Set='-')[[c for c in P1.columns if c in q1_base_preds.columns] + ['Set']], T1.assign(Set='B', model=SUP)[[c for c in P1.columns if c in T1.columns] + ['Set']]], ignore_index=True)
P1['err'] = P1['predicted'] - P1['actual']
yy = P1.groupby(['design', 'Set', 'model', 'year', 'seed'])['err'].agg(MAE=lambda e: e.abs().mean(), RMSE=lambda e: np.sqrt((e ** 2).mean()), Bias='mean', n='size').reset_index().groupby(['design', 'Set', 'model', 'year'])[['MAE', 'RMSE', 'Bias', 'n']].mean().reset_index()
yy.round(4).to_csv(f'{R}/step16_q1_residuals_by_year.csv', index=False)
P2 = loadp(f'{R}/q2_runs_log1p', ''); P2['Set'] = P2['featset'].map({'A': 'A (leaky)', 'B': 'B'}); P2 = P2[P2.Set == 'B']
P2 = pd.concat([P2, q2_base_preds.assign(Set='-')[[c for c in P2.columns if c in q2_base_preds.columns] + ['Set']], T2.assign(Set='B', model=SUP)[[c for c in P2.columns if c in T2.columns] + ['Set']]], ignore_index=True)
P2['resid'] = P2['predicted'] - P2['actual']; P2['wrong'] = (P2['predicted'] != P2['actual']).astype(int)
def q2res(by):
    gg = P2.groupby(['design', 'Set', 'model', by, 'seed']).agg(Bias=('resid', 'mean'), ErrRate=('wrong', 'mean'), n=('wrong', 'size')).reset_index()
    return gg.groupby(['design', 'Set', 'model', by])[['Bias', 'ErrRate', 'n']].mean().reset_index()
r2t5, r2t = q2res('label_year'), q2res('year')
r2t5.round(4).to_csv(f'{R}/step16_q2_residuals_by_target_year.csv', index=False); r2t.round(4).to_csv(f'{R}/step16_q2_residuals_by_feature_year.csv', index=False)
for d in ['Expanding', 'Rolling']:
    t = yy[(yy.design == d)]
    print(f'\nQ1 {d}: signed mean residual by test year'); print(t.pivot_table(index='year', columns='model', values='Bias')[['Ridge', 'RF', 'XGB', 'Last known share', SUP]].round(2).to_string())
    print(f'Q1 {d}: RMSE by test year'); print(t.pivot_table(index='year', columns='model', values='RMSE')[['Ridge', 'RF', 'XGB', 'Last known share', SUP]].round(2).to_string())
    t = r2t5[r2t5.design == d]
    print(f'\nQ2 {d}: signed bias by target year'); print(t.pivot_table(index='label_year', columns='model', values='Bias')[['Logit', 'RF', 'XGB', 'Persistence', SUP]].round(2).to_string())
    print(f'Q2 {d}: error rate by target year'); print(t.pivot_table(index='label_year', columns='model', values='ErrRate')[['Logit', 'RF', 'XGB', 'Persistence', SUP]].round(2).to_string())

# ---------------- figures ----------------
COL = {'Ridge': '#257de0', 'Logit': '#257de0', 'RF': '#f47230', 'XGB': '#00b894', 'Last known share': '#666666', 'Persistence': '#666666', SUP: '#9b2fae'}
def style(ax):
    ax.grid(axis='y', color='#e5e5e5', lw=0.8)
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
fig, axes = plt.subplots(2, 2, figsize=(12, 6.6), sharex='col')
for j, d in enumerate(['Expanding', 'Rolling']):
    for i, (metric, yl) in enumerate([('Bias', 'Signed mean residual (pred - actual)'), ('RMSE', 'RMSE')]):
        ax = axes[i][j]
        for m in ['Ridge', 'RF', 'XGB', 'Last known share', SUP]:
            t = yy[(yy.design == d) & (yy.model == m)].sort_values('year')
            ax.plot(t['year'], t[metric], color=COL[m], marker='o', ms=4, lw=2.4 if m == SUP else 1.6, ls=':' if m == 'Last known share' else '-', label=m)
        ax.axvspan(2007.5, 2009.5, color='#f2a600', alpha=0.18); style(ax); ax.set_ylabel(yl if j == 0 else '')
        if metric == 'Bias': ax.axhline(0, color='#999999', lw=1)
        if i == 0: ax.set_title(f'{d} (shaded = 2008-09)', fontsize=10)
axes[0][0].legend(frameon=False, fontsize=8, ncol=2)
fig.suptitle('SUPPLEMENTARY: Q1 residuals by test year, Set B, with TabPFN (not a class method, not tuned)', fontsize=11, x=0.01, ha='left'); plt.tight_layout(); plt.savefig('figures/step16_q1_residuals_by_year_setB.png', dpi=150, bbox_inches='tight'); plt.close()
for d in ['Expanding', 'Rolling']:
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6))
    for j, (tab, xcol, xl) in enumerate([(r2t5, 'label_year', 'Target year (t+5)'), (r2t, 'year', 'Feature year t')]):
        for i, (metric, yl) in enumerate([('Bias', 'Signed bias (pred - true class-1 rate)'), ('ErrRate', 'Error rate')]):
            ax = axes[i][j]
            for m in ['Logit', 'RF', 'XGB', 'Persistence', SUP]:
                t = tab[(tab.design == d) & (tab.model == m)].sort_values(xcol)
                ax.plot(t[xcol], t[metric], color=COL[m], marker='o', ms=4, lw=2.4 if m == SUP else 1.6, ls=':' if m == 'Persistence' else '-', label=m)
            ax.axvspan(2007.5, 2009.5, color='#f2a600', alpha=0.18)
            if j == 0: ax.axvline(2020, color='#ec4647', lw=1, ls='--'); ax.axvline(2022, color='#ec4647', lw=1, ls='--')
            if metric == 'Bias': ax.axhline(0, color='#999999', lw=1)
            style(ax); ax.set_xlabel(xl); ax.set_ylabel(yl if j == 0 else '')
    axes[0][0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle(f'SUPPLEMENTARY: Q2 {d}, Set B, with TabPFN [left: target year, shaded 2008-09, dashed 2020/2022; right: feature year]', fontsize=10, x=0.01, ha='left')
    plt.tight_layout(); plt.savefig(f'figures/step16_q2_{d}_residuals_setB.png', dpi=150, bbox_inches='tight'); plt.close()
# per-fold metric figure
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, (tab, metric, ttl, mods) in zip(axes, [(q1_tab[q1_tab.design == 'Expanding'], 'RMSE', 'Q1 RMSE (Expanding, Set B)', ORD1[:4] + [SUP]), (q2_tab[q2_tab.design == 'Expanding'], 'BalAcc', 'Q2 balanced accuracy (Expanding, Set B)', ORD2),
                                              (q2_tab[q2_tab.design == 'Expanding'], 'AUC', 'Q2 ROC-AUC (Expanding, Set B)', ORD2)]):
    for m in mods:
        t = tab[tab.model == m].sort_values('fold'); ax.plot(t['fold'], t[metric], color=COL.get(m, '#999'), marker='o', lw=2.4 if m == SUP else 1.6, ls=':' if m in ('Last known share', 'Persistence') else '-', label=m)
    ax.set_title(ttl, fontsize=10); ax.set_xlabel('Fold'); ax.set_xticks(sorted(tab.fold.unique())); style(ax)
axes[0].legend(frameon=False, fontsize=8); fig.suptitle('SUPPLEMENTARY: TabPFN per fold next to class methods and baselines', fontsize=11, x=0.01, ha='left')
plt.tight_layout(); plt.savefig('figures/step16_per_fold_expanding.png', dpi=150, bbox_inches='tight'); plt.close()
print('\nfigures saved')
