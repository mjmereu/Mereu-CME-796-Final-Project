# SENSITIVITY (forward-chaining tuning) analysis: FC vs MAIN (country-grouped tuning), Set B, expanding. Reads results/forward_chaining_runs and saved MAIN runs.
import sys, os, json, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts'); from step16_prep import prep
g = globals(); prep(g)
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def edge_flag(v, lo, hi, tol=0.5):
    l = np.log10(v); return bool(l < np.log10(lo) + tol or l > np.log10(hi) - tol)
R = RESULTS_DIR; FCD = f'{R}/forward_chaining_runs'; FC = 'FC'; MN = 'MAIN'; TP = 'TabPFN (SUPPLEMENTARY)'
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
def loadp(d, pre=''): return pd.concat([pd.read_csv(f'{d}/{f}') for f in sorted(os.listdir(d)) if f.startswith(pre) and f.endswith('_preds.csv')], ignore_index=True)
def loadj(d, pre=''): return pd.DataFrame([json.load(open(f'{d}/{f}')) for f in sorted(os.listdir(d)) if f.startswith(pre) and f.endswith('.json')])
J = loadj(FCD); assert len(J) == 77, len(J)
P = loadp(FCD); P1 = P[P.fold.notna() & P.columns.isin(['label_year']).any() == False] if False else None
FP1 = pd.concat([pd.read_csv(f'{FCD}/{f}') for f in sorted(os.listdir(FCD)) if f.startswith('Q1_') and f.endswith('_preds.csv')], ignore_index=True)
FP2 = pd.concat([pd.read_csv(f'{FCD}/{f}') for f in sorted(os.listdir(FCD)) if f.startswith('Q2_') and f.endswith('_preds.csv')], ignore_index=True)
print('FC runs:', len(J), '| Q1', (J.Q == 'Q1').sum(), '| Q2', (J.Q == 'Q2').sum(), '| fit min', round(J.seconds.sum() / 60, 1))
print('inner splits per fold:'); print(J.drop_duplicates(['Q', 'fold'])[['Q', 'fold', 'n_train', 'n_inner_splits', 'inner_train_rows', 'inner_val_rows']].to_string(index=False))
MAINQ1 = loadj(f'{R}/q1_runs_log1p'); MAINQ1 = MAINQ1[(MAINQ1.featset == 'B') & (MAINQ1.design == 'Expanding')]
MAINQ2 = loadj(f'{R}/q2_runs_log1p'); MAINQ2 = MAINQ2[(MAINQ2.featset == 'B') & (MAINQ2.design == 'Expanding')]

# ================= Q1 per fold =================
rows = []
for k, gdf in FP1.groupby(['fold', 'model', 'seed']): rows.append(dict(fold=k[0], model=k[1], seed=k[2], **reg_metrics(gdf['actual'], gdf['predicted'])))
f1 = pd.DataFrame(rows).groupby(['fold', 'model'])[['RMSE', 'MAE', 'R2']].mean().reset_index().assign(tuning=FC)
pf1 = pd.read_csv(f'{R}/eval_q1_per_fold_all_pipelines.csv'); pf1 = pf1[pf1.pipeline.str.startswith('MAIN') & (pf1.Set == 'B') & (pf1.design == 'Expanding')]
m1 = pf1[['fold', 'model', 'RMSE', 'MAE', 'R2']].assign(tuning=MN)
bl = pd.read_csv(f'{R}/eval_q1_per_fold_baselines.csv').query("design == 'Expanding'")[['fold', 'model', 'RMSE', 'MAE', 'R2']].assign(tuning='baseline')
tp = pd.read_csv(f'{R}/step16_q1_per_fold.csv').query("design == 'Expanding' and model.str.startswith('TabPFN')", engine='python')[['fold', 'model', 'RMSE', 'MAE', 'R2']].assign(tuning='SUPPLEMENTARY')
q1t = pd.concat([f1, m1, bl, tp], ignore_index=True); q1t['label'] = np.where(q1t.tuning.isin([FC, MN]), q1t.model + ' (' + q1t.tuning + ')', q1t.model)
q1t.round(4).to_csv(f'{R}/forward_chaining_q1_per_fold.csv', index=False)
ORD1 = ['Ridge (MAIN)', 'Ridge (FC)', 'RF (MAIN)', 'RF (FC)', 'XGB (MAIN)', 'XGB (FC)', 'Last known share', 'Training mean', TP]
for m in ['RMSE', 'MAE', 'R2']:
    print(f'\nSENSITIVITY (forward-chaining tuning) Q1 Expanding Set B, {m} per fold'); print(q1t.pivot_table(index='fold', columns='label', values=m)[ORD1].round(3).to_string())
s1 = q1t.groupby('label').agg(RMSE_mean=('RMSE', 'mean'), RMSE_sd=('RMSE', 'std'), MAE_mean=('MAE', 'mean'), MAE_sd=('MAE', 'std'), R2_mean=('R2', 'mean'), R2_sd=('R2', 'std')).reindex(ORD1).reset_index()
s1.round(3).to_csv(f'{R}/forward_chaining_q1_summary.csv', index=False); print('\nQ1 mean +/- SD across the 4 folds'); print(s1.round(3).to_string(index=False))
sdseed = pd.DataFrame([dict(model=k[0], seed=k[1], RMSE=reg_metrics(gdf2['actual'], gdf2['predicted'])['RMSE']) for k, gdf2 in []]) if False else None
ps = FP1.groupby(['model', 'seed', 'fold']).apply(lambda d: reg_metrics(d['actual'], d['predicted'])['RMSE'], include_groups=False).groupby(['model', 'seed']).mean().groupby('model').std()
print('SD over seeds of across-fold mean RMSE (FC):', ps.round(3).to_dict())

# ================= Q2 per fold =================
def q2m(Pq):
    rows = []
    for k, gdf in Pq.groupby(['fold', 'model', 'seed']):
        y, p, pr = gdf['actual'], gdf['predicted'], gdf['proba']
        rows.append(dict(fold=k[0], model=k[1], seed=k[2], Acc=accuracy_score(y, p), F1=f1_score(y, p), BalAcc=balanced_accuracy_score(y, p), AUC=roc_auc_score(y, pr), pct_pred1=p.mean(), pct_true1=y.mean()))
    return pd.DataFrame(rows).groupby(['fold', 'model'])[['Acc', 'F1', 'BalAcc', 'AUC', 'pct_pred1', 'pct_true1']].mean().reset_index()
f2 = q2m(FP2).assign(tuning=FC)
ext = pd.read_csv(f'{R}/q2_per_fold_extended_metrics.csv'); ext = ext[(ext.design == 'Expanding') & ext.Set.isin(['B', '-'])]
cols = ['fold', 'model', 'Acc', 'F1', 'BalAcc', 'AUC', 'pct_pred1', 'pct_true1']
m2 = ext[ext.Set == 'B'][cols].assign(tuning=MN); pe = ext[ext.Set == '-'][cols].assign(tuning='baseline')
tp2 = pd.read_csv(f'{R}/step16_q2_per_fold.csv').query("design == 'Expanding' and model.str.startswith('TabPFN')", engine='python')[cols].assign(tuning='SUPPLEMENTARY')
q2t = pd.concat([f2, m2, pe, tp2], ignore_index=True); q2t['label'] = np.where(q2t.tuning.isin([FC, MN]), q2t.model + ' (' + q2t.tuning + ')', q2t.model)
q2t.round(4).to_csv(f'{R}/forward_chaining_q2_per_fold.csv', index=False)
ORD2 = ['Logit (MAIN)', 'Logit (FC)', 'RF (MAIN)', 'RF (FC)', 'XGB (MAIN)', 'XGB (FC)', 'Persistence', TP]
for m in ['Acc', 'F1', 'BalAcc', 'AUC', 'pct_pred1']:
    print(f'\nSENSITIVITY (forward-chaining tuning) Q2 Expanding Set B, {m} per fold (FC has folds 2-4 only)'); print(q2t.pivot_table(index='fold', columns='label', values=m)[ORD2].round(3).to_string())
mets = ['Acc', 'F1', 'BalAcc', 'AUC', 'pct_pred1']
def summ(df):
    s = df.groupby('label')[mets].agg(['mean', 'std']); s.columns = [f'{a}_{b}' for a, b in s.columns]; return s.reindex(ORD2).reset_index()
s2_3 = summ(q2t[q2t.fold.isin([2, 3, 4])]).assign(folds='2-4 (matched)'); s2_4 = summ(q2t[q2t.label.str.contains('MAIN') | ~q2t.tuning.isin([FC])]).assign(folds='1-4 (MAIN, baseline, TabPFN only)')
s2 = pd.concat([s2_3, s2_4], ignore_index=True).dropna(subset=['Acc_mean']); s2.round(3).to_csv(f'{R}/forward_chaining_q2_summary.csv', index=False)
print('\nQ2 mean +/- SD, matched folds 2-4 (FC and MAIN on the same folds), then the 4-fold MAIN/baseline/TabPFN means'); print(s2.round(3).to_string(index=False))

# ================= best params and edge flags =================
def pflat(df, tuning):
    d = df.copy(); d['tuning'] = tuning
    for k in ['est__alpha', 'est__C', 'est__n_estimators', 'est__max_depth', 'est__min_samples_leaf', 'est__max_features', 'est__learning_rate', 'est__subsample', 'est__colsample_bytree']:
        d[k.replace('est__', '')] = d['best_params'].map(lambda b: b.get(k, np.nan))
    return d
FCJ = pflat(J, FC); MJ = pd.concat([pflat(MAINQ1.assign(Q='Q1'), MN), pflat(MAINQ2.assign(Q='Q2'), MN)], ignore_index=True)
for dfm in (MJ,):
    dfm['edge'] = [edge_flag(r.alpha, 1e-5, 1e5) if r.model == 'Ridge' else (edge_flag(r.C, 1e-5, 1e5) if r.model == 'Logit' else np.nan) for r in dfm.itertuples()]
bp = pd.concat([FCJ, MJ], ignore_index=True)
keep = ['Q', 'tuning', 'fold', 'model', 'seed', 'alpha', 'C', 'edge', 'n_estimators', 'max_depth', 'min_samples_leaf', 'max_features', 'learning_rate', 'subsample', 'colsample_bytree']
bp = bp[(bp.Q == 'Q1') | (bp.fold >= 1)][keep].sort_values(['Q', 'model', 'fold', 'tuning', 'seed']); bp.to_csv(f'{R}/forward_chaining_best_params.csv', index=False)
print('\nRidge / Logit best values and edge flags (edge = within 0.5 log10-units of 1e-5..1e5):')
lin = bp[bp.model.isin(['Ridge', 'Logit'])].copy(); lin['value'] = lin['alpha'].fillna(lin['C'])
print(lin.pivot_table(index=['Q', 'model', 'fold'], columns='tuning', values=['value', 'edge'], aggfunc='first').round(4).to_string())
tr_ = bp[bp.model.isin(['RF', 'XGB'])]
for mdl, cs in [('RF', ['n_estimators', 'max_depth', 'min_samples_leaf', 'max_features']), ('XGB', ['n_estimators', 'max_depth', 'learning_rate', 'subsample'])]:
    t = tr_[tr_.model == mdl].copy()
    for c in cs:
        if c == 'max_depth' and mdl == 'RF': t[c] = t[c].map(lambda v: 99 if v is None or (isinstance(v, float) and np.isnan(v)) else v)
        if c != 'max_features': t[c] = pd.to_numeric(t[c], errors='coerce')
    print(f'\n{mdl} tuned settings: median over seeds per fold (RF max_depth 99 = None)'); print(t.groupby(['Q', 'fold', 'tuning'])[[c for c in cs if c != 'max_features']].median().round(3).unstack('tuning').to_string())
    if mdl == 'RF': print('RF max_features counts:'); print(t.groupby(['Q', 'tuning'])['max_features'].value_counts().unstack().fillna(0).astype(int).to_string())
SEL = ['Q', 'model', 'tuning']

# ================= Q1 per-country MAE next to last-known-share =================
MP = loadp(f'{R}/q1_runs_log1p'); MP = MP[(MP.featset == 'B') & (MP.design == 'Expanding')]; MP['label'] = MP['model'] + ' (MAIN)'
FP1['label'] = FP1['model'] + ' (FC)'
LK = q1_base_preds[(q1_base_preds.design == 'Expanding') & (q1_base_preds.model == 'Last known share')].assign(label='Last known share')
TPR = pd.concat([pd.read_csv(f'{R}/step16_runs/{f}') for f in sorted(os.listdir(f'{R}/step16_runs')) if f.startswith('Q1_Expanding') and f.endswith('_preds.csv')], ignore_index=True).assign(label=TP)
allp = pd.concat([d[['country', 'year', 'fold', 'seed', 'actual', 'predicted', 'label']] for d in [FP1, MP, LK, TPR]], ignore_index=True)
allp['abs_err'] = (allp['predicted'] - allp['actual']).abs()
pc = allp.groupby(['label', 'country', 'seed'])['abs_err'].mean().reset_index().groupby(['label', 'country'])['abs_err'].mean().unstack('label')
pc.round(4).to_csv(f'{R}/forward_chaining_q1_per_country_mae.csv')
rows = []
for lab in [c for c in ORD1 if c in pc.columns and c != 'Training mean']:
    d = (pc[lab] - pc['Last known share']).dropna(); nz = d[d != 0]
    rows.append(dict(model=lab, n_countries=len(d), MAE_median=pc[lab].median(), MAE_mean=pc[lab].mean(), median_diff_vs_last_known=d.median(), mean_diff_vs_last_known=d.mean(),
                     n_better_than_last_known=int((d < 0).sum()), p_raw=(np.nan if lab == 'Last known share' or len(nz) == 0 else wilcoxon(nz).pvalue)))
pcs = pd.DataFrame(rows); mask = pcs.p_raw.notna() & pcs.model.str.contains('FC')
pcs['p_holm_FC_family'] = np.nan; pcs.loc[mask, 'p_holm_FC_family'] = multipletests(pcs.loc[mask, 'p_raw'], method='holm')[1]
pcs.round(5).to_csv(f'{R}/forward_chaining_q1_per_country_summary.csv', index=False)
print('\nQ1 per-country MAE next to last-known-share (Expanding, Set B, pooled over folds; diff = model minus last-known, negative = model better; Holm over the 3 FC tests only, descriptive)'); print(pcs.round(4).to_string(index=False))

# ================= hypothesis diagnostics =================
# (a) distance of predictions from the baseline predictions, (b) change FC - MAIN
lkp = LK.set_index(['fold', 'country', 'year'])['predicted'].rename('lk')
dd = allp.join(lkp, on=['fold', 'country', 'year']); dd['dist_lk'] = (dd['predicted'] - dd['lk']).abs()
dist = dd.groupby(['label', 'fold', 'seed'])['dist_lk'].mean().reset_index().groupby(['label', 'fold'])['dist_lk'].mean().unstack('fold')
dist['mean'] = dist.mean(axis=1); print('\nQ1: mean |prediction - last-known-share prediction| by fold (smaller = closer to the baseline)'); print(dist.reindex(ORD1[:-2] + [TP]).dropna(how='all').round(2).to_string())
dist.round(4).to_csv(f'{R}/forward_chaining_q1_distance_to_last_known.csv')
pers = q2_base_preds[(q2_base_preds.design == 'Expanding') & (q2_base_preds.fold >= 2)].set_index(['fold', 'country', 'year'])['predicted'].rename('pers')
MP2 = loadp(f'{R}/q2_runs_log1p'); MP2 = MP2[(MP2.featset == 'B') & (MP2.design == 'Expanding') & (MP2.fold >= 2)].assign(label=lambda d: d['model'] + ' (MAIN)')
FP2['label'] = FP2['model'] + ' (FC)'
TP2 = pd.concat([pd.read_csv(f'{R}/step16_runs/{f}') for f in sorted(os.listdir(f'{R}/step16_runs')) if f.startswith('Q2_Expanding') and f.endswith('_preds.csv')], ignore_index=True).query('fold >= 2').assign(label=TP)
a2 = pd.concat([d[['country', 'year', 'fold', 'seed', 'actual', 'predicted', 'label']] for d in [FP2, MP2, TP2]], ignore_index=True).join(pers, on=['fold', 'country', 'year'])
a2['disagree'] = (a2['predicted'] != a2['pers']).astype(int)
d2 = a2.groupby(['label', 'fold', 'seed'])['disagree'].mean().reset_index().groupby(['label', 'fold'])['disagree'].mean().unstack('fold'); d2['mean'] = d2.mean(axis=1)
print('\nQ2: share of test rows where the prediction differs from persistence, folds 2-4 (smaller = closer to the baseline)'); print(d2.reindex(ORD2[:-2][:0] + [o for o in ORD2 if o in d2.index]).round(3).to_string())
d2.round(4).to_csv(f'{R}/forward_chaining_q2_disagreement_with_persistence.csv')
# (c) change FC - MAIN per fold
ch = []
for lab in ['Ridge', 'RF', 'XGB']:
    a = q1t[q1t.label == f'{lab} (FC)'].set_index('fold'); b = q1t[q1t.label == f'{lab} (MAIN)'].set_index('fold')
    ch.append(pd.DataFrame(dict(Q='Q1', model=lab, fold=a.index, dRMSE=(a.RMSE - b.RMSE).values, dMAE=(a.MAE - b.MAE).values)))
for lab in ['Logit', 'RF', 'XGB']:
    a = q2t[q2t.label == f'{lab} (FC)'].set_index('fold'); b = q2t[(q2t.label == f'{lab} (MAIN)') & q2t.fold.isin([2, 3, 4])].set_index('fold')
    ch.append(pd.DataFrame(dict(Q='Q2', model=lab, fold=a.index, dAcc=(a.Acc - b.Acc).values, dAUC=(a.AUC - b.AUC).values, dPredRate=(a.pct_pred1 - b.pct_pred1).values)))
chg = pd.concat(ch, ignore_index=True); chg.round(4).to_csv(f'{R}/forward_chaining_change_vs_main.csv', index=False)
print('\nChange FC minus MAIN per fold (Q1: negative = FC better; Q2: positive = FC better)'); print(chg.round(3).to_string(index=False))

# ================= figures =================
COL = {'Ridge': '#257de0', 'Logit': '#257de0', 'RF': '#f47230', 'XGB': '#00b894'}
def sty(ax):
    ax.grid(axis='y', color='#e5e5e5', lw=0.8)
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
for ax, (met, ttl) in zip(axes, [('RMSE', 'Q1 RMSE'), ('MAE', 'Q1 MAE'), ('R2', 'Q1 R2')]):
    for lab in ORD1:
        t = q1t[q1t.label == lab].sort_values('fold'); base = lab.split(' (')[0]
        if lab == 'Training mean': continue
        if lab.endswith('(FC)'): ax.plot(t.fold, t[met], color=COL[base], marker='o', lw=2, label=lab)
        elif lab.endswith('(MAIN)'): ax.plot(t.fold, t[met], color=COL[base], marker='o', lw=1.4, ls='--', alpha=0.8, label=lab)
        elif lab == TP: ax.plot(t.fold, t[met], color='#9b2fae', marker='s', lw=1.8, label='TabPFN (SUPPL.)')
        else: ax.plot(t.fold, t[met], color='#666666', ls=':', lw=2, label=lab)
    ax.set_title(ttl + ' (Expanding, Set B)', fontsize=10); ax.set_xlabel('Fold'); ax.set_xticks([1, 2, 3, 4]); sty(ax)
axes[0].legend(frameon=False, fontsize=7, ncol=1)
fig.suptitle('SENSITIVITY (forward-chaining tuning): solid = forward-chaining, dashed = MAIN country-grouped tuning', fontsize=11, x=0.01, ha='left'); plt.tight_layout(); plt.savefig('figures/forward_chaining_q1_per_fold.png', dpi=150, bbox_inches='tight'); plt.close()
fig, axes = plt.subplots(1, 4, figsize=(18, 4.3))
for ax, (met, ttl) in zip(axes, [('Acc', 'Accuracy'), ('BalAcc', 'Balanced accuracy'), ('AUC', 'ROC-AUC'), ('pct_pred1', 'Predicted class-1 rate')]):
    for lab in ORD2:
        t = q2t[q2t.label == lab].sort_values('fold'); base = lab.split(' (')[0]
        if lab.endswith('(FC)'): ax.plot(t.fold, t[met], color=COL[base], marker='o', lw=2, label=lab)
        elif lab.endswith('(MAIN)'): ax.plot(t.fold, t[met], color=COL[base], marker='o', lw=1.4, ls='--', alpha=0.8, label=lab)
        elif lab == TP: ax.plot(t.fold, t[met], color='#9b2fae', marker='s', lw=1.8, label='TabPFN (SUPPL.)')
        else: ax.plot(t.fold, t[met], color='#666666', ls=':', lw=2, label=lab)
    if met == 'pct_pred1': ax.axhline(0.5, color='#999', lw=1)
    ax.set_title('Q2 ' + ttl + ' (Expanding, Set B)', fontsize=10); ax.set_xlabel('Fold (FC: 2-4 only)'); ax.set_xticks([1, 2, 3, 4]); sty(ax)
axes[0].legend(frameon=False, fontsize=7)
fig.suptitle('SENSITIVITY (forward-chaining tuning): solid = forward-chaining, dashed = MAIN country-grouped tuning', fontsize=11, x=0.01, ha='left'); plt.tight_layout(); plt.savefig('figures/forward_chaining_q2_per_fold.png', dpi=150, bbox_inches='tight'); plt.close()
# distance to baseline
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
dq = dist.reindex([o for o in ORD1[:-2] if o in dist.index and o != 'Last known share'] + [TP])['mean']; axes[0].barh(range(len(dq)), dq.values, color=['#9b2fae' if i == TP else COL[i.split(' (')[0]] for i in dq.index], alpha=0.9)
axes[0].set_yticks(range(len(dq))); axes[0].set_yticklabels([i.replace(TP, 'TabPFN (SUPPL.)') for i in dq.index], fontsize=8); axes[0].set_title('Q1: mean |pred - last-known-share pred|', fontsize=10); axes[0].invert_yaxis()
dq2 = d2['mean'].reindex([o for o in ORD2 if o in d2.index]); axes[1].barh(range(len(dq2)), dq2.values, color=['#9b2fae' if i == TP else COL[i.split(' (')[0]] for i in dq2.index], alpha=0.9)
axes[1].set_yticks(range(len(dq2))); axes[1].set_yticklabels([i.replace(TP, 'TabPFN (SUPPL.)') for i in dq2.index], fontsize=8); axes[1].set_title('Q2: share of rows differing from persistence (folds 2-4)', fontsize=10); axes[1].invert_yaxis()
for ax in axes: sty(ax)
fig.suptitle('SENSITIVITY (forward-chaining tuning): distance of predictions from the baselines', fontsize=11, x=0.01, ha='left'); plt.tight_layout(); plt.savefig('figures/forward_chaining_distance_to_baseline.png', dpi=150, bbox_inches='tight'); plt.close()
print('\nfigures saved')
