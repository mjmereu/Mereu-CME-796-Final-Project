# SUPPLEMENTARY (hybrid lagged-share) analysis. Hybrid = Set B + lag; lag-only = lag features only; matching baseline = previous-year share (Q1) / persistence (Q2).
# Everything is scored on the same kept rows. MAIN and reference baselines are restricted to those rows from saved predictions (no refit).
import sys, os, json, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts'); from step16_prep import prep
g = globals(); prep(g)
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = RESULTS_DIR; RUNS = f'{R}/hybrid_runs'; HY = 'hybrid'; LO = 'lag-only'
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
J = pd.DataFrame([json.load(open(f'{RUNS}/{f}')) for f in sorted(os.listdir(RUNS)) if f.endswith('.json')])
assert len(J) == 264, len(J)
P = pd.concat([pd.read_csv(f'{RUNS}/{f}') for f in sorted(os.listdir(RUNS)) if f.endswith('_preds.csv')], ignore_index=True)
P['group'] = P['featset'].map({'hybrid': HY, 'lagonly': LO}); J['group'] = J['featset'].map({'hybrid': HY, 'lagonly': LO})
print('hybrid runs:', len(J), '| fit min', round(J.seconds.sum() / 60, 1), '| Q1', (J.Q == 'Q1').sum(), '| Q2', (J.Q == 'Q2').sum())
# ---------- row counts
rc = J.drop_duplicates(['Q', 'fold'])[['Q', 'fold', 'n_train_full', 'n_train', 'n_test_full', 'n_test']].copy()
rc['train_dropped'] = rc.n_train_full - rc.n_train; rc['test_dropped'] = rc.n_test_full - rc.n_test
rc.to_csv(f'{R}/hybrid_row_counts.csv', index=False); print('\nRow counts (rows without a lag dropped; Q2 none):'); print(rc.to_string(index=False))
# ---------- Q1
P1 = P[P.Q == 'Q1'].copy()
base = P1.drop_duplicates(['fold', 'country', 'year'])[['fold', 'country', 'year', 'actual', 'lag1']].assign(predicted=lambda d: d['lag1'].clip(0, 100), group='matching baseline', model='Previous-year share', variant='reference', seed=0)
lk = q1_base_preds[(q1_base_preds.design == 'Expanding')].merge(base[['fold', 'country', 'year']], on=['fold', 'country', 'year'])
refs = [base] + [lk[lk.model == m][['fold', 'country', 'year', 'actual', 'predicted', 'model']].assign(group='reference baseline', variant='reference', seed=0) for m in ['Last known share', 'Training mean']]
MP = pd.concat([pd.read_csv(f'{R}/q1_runs_log1p/{f}') for f in sorted(os.listdir(f'{R}/q1_runs_log1p')) if f.startswith('Expanding') and '_B_' in f and f.endswith('_preds.csv')], ignore_index=True)
MP = MP.merge(base[['fold', 'country', 'year']], on=['fold', 'country', 'year']).assign(group='MAIN (same rows)', variant='reference')
allp = pd.concat([P1[['variant', 'group', 'fold', 'model', 'seed', 'country', 'year', 'actual', 'predicted']]] + [r[['variant', 'group', 'fold', 'model', 'seed', 'country', 'year', 'actual', 'predicted']] for r in refs] + [MP[['variant', 'group', 'fold', 'model', 'seed', 'country', 'year', 'actual', 'predicted']]], ignore_index=True)
rows = [dict(zip(['variant', 'group', 'fold', 'model', 'seed'], k), n=len(d), **reg_metrics(d['actual'], d['predicted'])) for k, d in allp.groupby(['variant', 'group', 'fold', 'model', 'seed'])]
pr = pd.DataFrame(rows)
q1f = pr.groupby(['variant', 'group', 'fold', 'model']).agg(n=('n', 'first'), RMSE=('RMSE', 'mean'), RMSE_seed_sd=('RMSE', 'std'), MAE=('MAE', 'mean'), R2=('R2', 'mean')).reset_index()
q1f['Clipped_all_seeds'] = q1f.merge(J[J.Q == 'Q1'].groupby(['variant', 'group', 'fold', 'model'])['Clipped'].sum().reset_index(), on=['variant', 'group', 'fold', 'model'], how='left')['Clipped'].values
q1f.round(4).to_csv(f'{R}/hybrid_q1_per_fold.csv', index=False)
def lab(r): return f"{r['model']} ({r['group']})" if r['group'] in (HY, LO, 'MAIN (same rows)') else r['model']
q1f['label'] = q1f.apply(lab, axis=1)
ORD = [f'{m} ({gp})' for m in ['Ridge', 'RF', 'XGB'] for gp in [HY, LO, 'MAIN (same rows)']] + ['Previous-year share', 'Last known share', 'Training mean']
for v in ['level', 'change']:
    d = q1f[q1f.variant.isin([v, 'reference'])]
    for m in ['RMSE', 'MAE', 'R2']:
        pv = d.pivot_table(index='fold', columns='label', values=m); cols = [c for c in ORD if c in pv.columns]
        print(f'\nSUPPLEMENTARY (hybrid lagged-share) Q1 expanding, target = {v.upper()}, {m} per fold'); print(pv[cols].round(3).to_string())
s1 = q1f.groupby(['variant', 'group', 'model']).agg(RMSE_mean=('RMSE', 'mean'), RMSE_sd=('RMSE', 'std'), MAE_mean=('MAE', 'mean'), MAE_sd=('MAE', 'std'), R2_mean=('R2', 'mean'), R2_sd=('R2', 'std')).reset_index()
sdseed = pr[pr.variant != 'reference'].groupby(['variant', 'group', 'model', 'seed'])['RMSE'].mean().groupby(['variant', 'group', 'model']).std().rename('RMSE_sd_over_seeds_of_mean').reset_index()
s1 = s1.merge(sdseed, on=['variant', 'group', 'model'], how='left'); s1.round(3).to_csv(f'{R}/hybrid_q1_summary.csv', index=False)
print('\nQ1 mean +/- SD across the 4 folds'); print(s1.round(3).to_string(index=False))
# energy-metric gain: lag-only minus hybrid (positive = the energy metrics help)
gn = q1f[q1f.group.isin([HY, LO]) & q1f.model.isin(['Ridge', 'RF', 'XGB'])].pivot_table(index=['variant', 'model', 'fold'], columns='group', values=['RMSE', 'MAE']).reset_index()
gn.columns = ['_'.join(c).strip('_') for c in gn.columns]; gn['RMSE_gain_from_energy_metrics'] = gn[f'RMSE_{LO}'] - gn[f'RMSE_{HY}']; gn['MAE_gain_from_energy_metrics'] = gn[f'MAE_{LO}'] - gn[f'MAE_{HY}']
gn.round(4).to_csv(f'{R}/hybrid_q1_energy_metric_gain.csv', index=False)
print('\nQ1: RMSE gain from the energy metrics = lag-only minus hybrid (positive = metrics help); per fold and mean'); print(gn.pivot_table(index=['variant', 'model'], columns='fold', values='RMSE_gain_from_energy_metrics', margins=True, margins_name='mean', aggfunc='mean').round(3).to_string())
# ---------- Q2
P2 = P[P.Q == 'Q2'].copy()
rows = []
for k, d in P2.groupby(['group', 'fold', 'model', 'seed']):
    y, p, pr_ = d['actual'], d['predicted'], d['proba']
    rows.append(dict(group=k[0], fold=k[1], model=k[2], seed=k[3], Acc=accuracy_score(y, p), F1=f1_score(y, p), BalAcc=balanced_accuracy_score(y, p), AUC=roc_auc_score(y, pr_), pct_pred1=p.mean(), pct_true1=y.mean()))
q2r = pd.DataFrame(rows); q2f = q2r.groupby(['group', 'fold', 'model'])[['Acc', 'F1', 'BalAcc', 'AUC', 'pct_pred1', 'pct_true1']].mean().reset_index()
ext = pd.read_csv(f'{R}/q2_per_fold_extended_metrics.csv'); ext = ext[(ext.design == 'Expanding') & ext.Set.isin(['B', '-'])]
cols = ['fold', 'model', 'Acc', 'F1', 'BalAcc', 'AUC', 'pct_pred1', 'pct_true1']
q2t = pd.concat([q2f, ext[ext.Set == 'B'][cols].assign(group='MAIN (same rows)'), ext[ext.Set == '-'][cols].assign(group='matching baseline')], ignore_index=True)
q2t['label'] = q2t.apply(lambda r: f"{r['model']} ({r['group']})" if r['group'] in (HY, LO, 'MAIN (same rows)') else r['model'], axis=1)
q2t.round(4).to_csv(f'{R}/hybrid_q2_per_fold.csv', index=False)
ORD2 = [f'{m} ({gp})' for m in ['Logit', 'RF', 'XGB'] for gp in [HY, LO, 'MAIN (same rows)']] + ['Persistence']
for m in ['Acc', 'F1', 'BalAcc', 'AUC', 'pct_pred1']:
    print(f'\nSUPPLEMENTARY (hybrid lagged-share) Q2 expanding, {m} per fold'); print(q2t.pivot_table(index='fold', columns='label', values=m)[ORD2].round(3).to_string())
print('true class-1 share per fold:', q2t[q2t.model == 'Persistence'].set_index('fold')['pct_true1'].round(3).to_dict())
mets = ['Acc', 'F1', 'BalAcc', 'AUC', 'pct_pred1']
s2 = q2t.groupby(['group', 'model'])[mets].agg(['mean', 'std']); s2.columns = [f'{a}_{b}' for a, b in s2.columns]; s2 = s2.reset_index()
sd2 = q2r.groupby(['group', 'model', 'seed'])[['Acc', 'AUC']].mean().groupby(['group', 'model']).std().add_suffix('_sd_over_seeds_of_mean').reset_index()
s2 = s2.merge(sd2, on=['group', 'model'], how='left'); s2.round(3).to_csv(f'{R}/hybrid_q2_summary.csv', index=False)
print('\nQ2 mean +/- SD across the 4 folds'); print(s2.round(3).to_string(index=False))
g2 = q2f[q2f.group.isin([HY, LO])].pivot_table(index=['model', 'fold'], columns='group', values=['Acc', 'AUC', 'BalAcc']).reset_index(); g2.columns = ['_'.join(c).strip('_') for c in g2.columns]
for m in ['Acc', 'AUC', 'BalAcc']: g2[f'{m}_gain_from_energy_metrics'] = g2[f'{m}_{HY}'] - g2[f'{m}_{LO}']
g2.round(4).to_csv(f'{R}/hybrid_q2_energy_metric_gain.csv', index=False)
print('\nQ2: gain from the energy metrics = hybrid minus lag-only (positive = metrics help)'); print(g2.pivot_table(index='model', columns='fold', values='Acc_gain_from_energy_metrics', margins=True, margins_name='mean').round(3).to_string())
print(g2.pivot_table(index='model', columns='fold', values='AUC_gain_from_energy_metrics', margins=True, margins_name='mean').round(3).to_string())
# ---------- best params and edge flags
J['n_est'] = J.best_params.map(lambda b: b.get('est__n_estimators')); 
bp = J.copy()
for k in ['alpha', 'C', 'n_estimators', 'max_depth', 'min_samples_leaf', 'max_features', 'learning_rate', 'subsample', 'colsample_bytree']: bp[k] = bp.best_params.map(lambda b: b.get('est__' + k, np.nan))
bp[['Q', 'variant', 'group', 'fold', 'model', 'seed', 'alpha', 'C', 'edge', 'n_estimators', 'max_depth', 'min_samples_leaf', 'max_features', 'learning_rate', 'subsample', 'colsample_bytree', 'seconds']].to_csv(f'{R}/hybrid_best_params.csv', index=False)
lin = bp[bp.model.isin(['Ridge', 'Logit'])].copy(); lin['value'] = lin.alpha.fillna(lin.C)
print('\nRidge/Logit best value (edge flag) by fold:'); print(lin.assign(v=lambda d: d.value.map(lambda x: f'{x:.3g}') + np.where(d.edge == True, '*', '')).pivot_table(index=['Q', 'variant', 'group', 'model'], columns='fold', values='v', aggfunc='first').to_string()); print('(* = within 0.5 log10-units of the 1e-5..1e5 edge)')
# ---------- paired tests: three separate Holm families
allp['abs_err'] = (allp['predicted'] - allp['actual']).abs()
pc1 = allp.groupby(['variant', 'group', 'model', 'country', 'seed'])['abs_err'].mean().reset_index().groupby(['variant', 'group', 'model', 'country'])['abs_err'].mean().reset_index().rename(columns={'abs_err': 'MAE'})
pc1.round(5).to_csv(f'{R}/hybrid_q1_per_country_mae.csv', index=False)
P2['correct'] = (P2['actual'] == P2['predicted']).astype(int)
pers = q2_base_preds[q2_base_preds.design == 'Expanding'].assign(group='matching baseline', model='Persistence', seed=0); pers['correct'] = (pers['actual'] == pers['predicted']).astype(int)
pc2 = pd.concat([P2[['group', 'model', 'country', 'seed', 'correct']], pers[['group', 'model', 'country', 'seed', 'correct']]]).groupby(['group', 'model', 'country', 'seed'])['correct'].mean().reset_index().groupby(['group', 'model', 'country'])['correct'].mean().reset_index().rename(columns={'correct': 'Acc'})
pc2.round(5).to_csv(f'{R}/hybrid_q2_per_country_acc.csv', index=False)
def ptest(a, b):
    d = (a - b).dropna(); nz = d[d != 0]; return len(d), len(nz), float(d.median()), float(d.mean()), (1.0 if len(nz) == 0 else wilcoxon(nz).pvalue)
fam = []
def family(Q, variant, tab, metric, models, basename, basegroup):
    ser = lambda gp, m, v=None: (tab[(tab.group == gp) & (tab.model == m) & ((tab.variant == v) if v else True)].set_index('country')[metric])
    rows = []
    for m in models:
        A = ser(HY, m, variant) if variant else ser(HY, m)
        for lbl, B in [(f'matching baseline: {basename}', ser(basegroup, basename, 'reference') if variant else ser(basegroup, basename)), (f'lag-only {m}', ser(LO, m, variant) if variant else ser(LO, m))]:
            n, nz, med, mean, p = ptest(A, B); lower = metric == 'MAE'; better = f'hybrid {m}' if ((med < 0) if lower else (med > 0)) else (lbl if med != 0 else 'tie')
            rows.append(dict(Q=Q, design='Expanding', variant=variant or 'level (binary label)', metric=metric, A=f'hybrid {m}', B=lbl, n_countries=n, n_nonzero=nz, median_diff_A_minus_B=round(med, 4), mean_diff_A_minus_B=round(mean, 4), median_A=round(float(A.median()), 4), median_B=round(float(B.median()), 4), better_by_median=better, p_raw=p))
    d = pd.DataFrame(rows); d['p_holm'] = multipletests(d['p_raw'], method='holm')[1]; d['family'] = f'SUPPLEMENTARY hybrid family: {Q} {variant or "binary label"} (6 tests, Holm within)'; return d
fam.append(family('Q1', 'level', pc1, 'MAE', ['Ridge', 'RF', 'XGB'], 'Previous-year share', 'matching baseline'))
fam.append(family('Q1', 'change', pc1, 'MAE', ['Ridge', 'RF', 'XGB'], 'Previous-year share', 'matching baseline'))
fam.append(family('Q2', None, pc2, 'Acc', ['Logit', 'RF', 'XGB'], 'Persistence', 'matching baseline'))
tests = pd.concat(fam, ignore_index=True); tests.round(5).to_csv(f'{R}/hybrid_paired_tests.csv', index=False)
print('\nPaired tests (per-country MAE for Q1: negative diff = hybrid better; per-country accuracy for Q2: positive = hybrid better)')
print(tests[['Q', 'variant', 'A', 'B', 'n_countries', 'n_nonzero', 'median_diff_A_minus_B', 'mean_diff_A_minus_B', 'median_A', 'median_B', 'p_raw', 'p_holm']].round(4).to_string(index=False))
# ---------- residuals by year (Step 17 style)
allp['err'] = allp['predicted'] - allp['actual']
yy = allp.groupby(['variant', 'group', 'model', 'year', 'seed'])['err'].agg(MAE=lambda e: e.abs().mean(), RMSE=lambda e: np.sqrt((e ** 2).mean()), Bias='mean', n='size').reset_index().groupby(['variant', 'group', 'model', 'year'])[['MAE', 'RMSE', 'Bias', 'n']].mean().reset_index()
yy.round(4).to_csv(f'{R}/hybrid_q1_residuals_by_year.csv', index=False)
Pq2 = pd.concat([P2[['group', 'model', 'seed', 'year', 'label_year', 'actual', 'predicted']], pers[['group', 'model', 'seed', 'year', 'label_year', 'actual', 'predicted']]], ignore_index=True)
mp2 = pd.concat([pd.read_csv(f'{R}/q2_runs_log1p/{f}') for f in sorted(os.listdir(f'{R}/q2_runs_log1p')) if f.startswith('Expanding') and '_B_' in f and f.endswith('_preds.csv')], ignore_index=True).assign(group='MAIN (same rows)')
Pq2 = pd.concat([Pq2, mp2[['group', 'model', 'seed', 'year', 'label_year', 'actual', 'predicted']]], ignore_index=True)
Pq2['resid'] = Pq2['predicted'] - Pq2['actual']; Pq2['wrong'] = (Pq2['predicted'] != Pq2['actual']).astype(int)
def q2res(by):
    d = Pq2.groupby(['group', 'model', by, 'seed']).agg(Bias=('resid', 'mean'), ErrRate=('wrong', 'mean'), n=('wrong', 'size')).reset_index(); return d.groupby(['group', 'model', by])[['Bias', 'ErrRate', 'n']].mean().reset_index()
r2t5, r2t = q2res('label_year'), q2res('year'); r2t5.round(4).to_csv(f'{R}/hybrid_q2_residuals_by_target_year.csv', index=False); r2t.round(4).to_csv(f'{R}/hybrid_q2_residuals_by_feature_year.csv', index=False)
for v in ['level', 'change']:
    t = yy[(yy.variant.isin([v, 'reference'])) & (yy.group.isin([HY, 'matching baseline', 'reference baseline']))].copy(); t['label'] = t.apply(lambda r: f"{r['model']} ({r['group']})" if r['group'] == HY else r['model'], axis=1)
    print(f'\nQ1 {v}: signed mean residual by test year (hybrid vs previous-year share and last-known)'); print(t.pivot_table(index='year', columns='label', values='Bias')[['Ridge (hybrid)', 'RF (hybrid)', 'XGB (hybrid)', 'Previous-year share', 'Last known share']].round(2).to_string())
t = r2t5[r2t5.group.isin([HY, 'matching baseline'])].copy(); t['label'] = t.apply(lambda r: f"{r['model']} ({r['group']})" if r['group'] == HY else r['model'], axis=1)
print('\nQ2: signed bias by target year (hybrid vs persistence)'); print(t.pivot_table(index='label_year', columns='label', values='Bias')[['Logit (hybrid)', 'RF (hybrid)', 'XGB (hybrid)', 'Persistence']].round(2).to_string())
# ---------- figures
COL = {'Ridge': '#257de0', 'Logit': '#257de0', 'RF': '#f47230', 'XGB': '#00b894'}
def sty(ax):
    ax.grid(axis='y', color='#e5e5e5', lw=0.8)
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
for ax, v in zip(axes, ['level', 'change']):
    for m in ['Ridge', 'RF', 'XGB']:
        for gp, ls, lw in [(HY, '-', 2.2), (LO, '--', 1.5)]:
            t = q1f[(q1f.variant == v) & (q1f.group == gp) & (q1f.model == m)].sort_values('fold'); ax.plot(t.fold, t.RMSE, color=COL[m], ls=ls, lw=lw, marker='o', ms=4, label=f'{m} {gp}')
    for m, c in [('Previous-year share', '#666666'), ('Last known share', '#bbbbbb')]:
        t = q1f[(q1f.model == m) & (q1f.variant == 'reference')].sort_values('fold'); ax.plot(t.fold, t.RMSE, color=c, ls='-.', lw=2, label=m)
    ax.set_ylim(0, 3.2); ax.set_title(f'Q1 RMSE per fold, target = {v} (Expanding, Set B + lag)', fontsize=10); ax.set_xlabel('Fold'); ax.set_xticks([1, 2, 3, 4]); sty(ax)
axes[0].set_ylabel('RMSE (MAIN without lag is off scale: 10-13)'); axes[0].legend(frameon=False, fontsize=7, ncol=2)
fig.suptitle('SUPPLEMENTARY (hybrid lagged-share): solid = hybrid, dashed = lag-only control', fontsize=11, x=0.01, ha='left'); plt.tight_layout(); plt.savefig('figures/hybrid_q1_per_fold.png', dpi=150, bbox_inches='tight'); plt.close()
fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
for ax, (met, ttl) in zip(axes, [('Acc', 'Accuracy'), ('BalAcc', 'Balanced accuracy'), ('AUC', 'ROC-AUC'), ('pct_pred1', 'Predicted class-1 rate')]):
    for m in ['Logit', 'RF', 'XGB']:
        for gp, ls, lw in [(HY, '-', 2.2), (LO, '--', 1.5)]:
            t = q2f[(q2f.group == gp) & (q2f.model == m)].sort_values('fold'); ax.plot(t.fold, t[met], color=COL[m], ls=ls, lw=lw, marker='o', ms=4, label=f'{m} {gp}')
        t = q2t[(q2t.group == 'MAIN (same rows)') & (q2t.model == m)].sort_values('fold'); ax.plot(t.fold, t[met], color=COL[m], ls=':', lw=1, marker='x', alpha=0.45)
    t = q2t[q2t.model == 'Persistence'].sort_values('fold'); ax.plot(t.fold, t[met], color='#666666', ls='-.', lw=2, label='Persistence')
    if met == 'pct_pred1': ax.axhline(0.5, color='#999', lw=1)
    ax.set_title('Q2 ' + ttl + ' (Expanding)', fontsize=10); ax.set_xlabel('Fold'); ax.set_xticks([1, 2, 3, 4]); sty(ax)
axes[0].legend(frameon=False, fontsize=7, ncol=2); fig.suptitle('SUPPLEMENTARY (hybrid lagged-share): Q2 features share_t and rel_t added; dashed = lag-only; x = MAIN', fontsize=11, x=0.01, ha='left')
plt.tight_layout(); plt.savefig('figures/hybrid_q2_per_fold.png', dpi=150, bbox_inches='tight'); plt.close()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for ax, v in zip(axes, ['level', 'change']):
    for m in ['Ridge', 'RF', 'XGB']:
        t = yy[(yy.variant == v) & (yy.group == HY) & (yy.model == m)].sort_values('year'); ax.plot(t.year, t.Bias, color=COL[m], marker='o', ms=3, lw=1.8, label=f'{m} hybrid')
    for m, c in [('Previous-year share', '#666666'), ('Last known share', '#bbbbbb')]:
        t = yy[(yy.variant == 'reference') & (yy.model == m)].sort_values('year'); ax.plot(t.year, t.Bias, color=c, ls='-.', lw=2, label=m)
    ax.axhline(0, color='#999', lw=1); ax.axvspan(2007.5, 2009.5, color='#f2a600', alpha=0.18); ax.set_title(f'Q1 signed residual by test year, target = {v}', fontsize=10); sty(ax)
axes[0].set_ylabel('Signed mean residual (pred - actual)'); axes[0].legend(frameon=False, fontsize=7)
fig.suptitle('SUPPLEMENTARY (hybrid lagged-share): Q1 residuals by test year (shaded = 2008-09)', fontsize=11, x=0.01, ha='left'); plt.tight_layout(); plt.savefig('figures/hybrid_q1_residuals_by_year.png', dpi=150, bbox_inches='tight'); plt.close()
print('\nfigures saved')
