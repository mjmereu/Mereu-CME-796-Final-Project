# SUPPLEMENTARY (hybrid lagged-share): Set B + a leak-free lagged share, and a lag-only control; expanding design; MAIN setup and tuning.
# Q1: lag1 = the country's share in year t-1 (past only, taken from the full share history, incl. pre-window years). Rows without a lag are DROPPED
#     from train and test (all models and baselines are scored on the same kept rows). Two target variants: LEVEL (target = share_t) and CHANGE
#     (target = share_t - lag1, prediction = lag1 + predicted change, clipped to 0-100).
# Q2: features share_t and rel_t = share_t - median_t (median over the year-t cross-section only); gap rule unchanged; no rows dropped.
import sys, time, json, os, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts'); from step16_prep import prep
g = globals(); prep(g)
OUT = f'{RESULTS_DIR}/hybrid_runs'; os.makedirs(OUT, exist_ok=True)
def edge_flag(v, lo, hi, tol=0.5):
    l = np.log10(v); return bool(l < np.log10(lo) + tol or l > np.log10(hi) - tol)
hist = countries[countries[TARGET].notna()][['country', 'year', TARGET]]
KEY = hist.set_index(['country', 'year'])[TARGET]; assert KEY.index.is_unique
def lag1(df):
    # share one year earlier, looked up from the country's own history; only earlier years are ever read
    ly = df['year'].values - 1; assert (ly < df['year'].values).all()
    return pd.Series(KEY.reindex(pd.MultiIndex.from_arrays([df['country'].values, ly])).values, index=df.index)
# ---- assertions for Q2 (done once, before any fitting)
for y, gdf in q2.groupby('year'):
    m = countries[(countries['year'] == y) & countries[TARGET].notna()][TARGET].median()      # year-t cross-section ONLY
    assert gdf['median_t'].nunique() == 1 and np.isclose(gdf['median_t'].iloc[0], m), f'median_t is not the year-{y} cross-section median'
q2 = q2.assign(share_t=q2[TARGET], rel_t=q2[TARGET] - q2['median_t'])
assert q2[['share_t', 'rel_t']].notna().all().all()
reg = pd.read_csv(f'{RESULTS_DIR}/fold_registry.csv')
FS = {'hybrid': None, 'lagonly': None}
Q1_H, Q1_L = FEAT_B + ['lag1'], ['lag1']
Q2_H, Q2_L = FEAT_B + ['share_t', 'rel_t'], ['share_t', 'rel_t']
def tune(pipe, space, scoring, X, y, groups, seed):
    cv = GroupKFold(n_splits=min(5, groups.nunique()), shuffle=True, random_state=seed)
    s = RandomizedSearchCV(pipe, space, n_iter=N_ITER, cv=cv, scoring=scoring, random_state=seed, n_jobs=-1); s.fit(X, y, groups=groups); return s
t_all = time.time()
# ================= Q1 =================
for fold, st in enumerate(Q1_EXP, 1):
    tr, te = q1_fold(q1, *st); n_tr_full, n_te_full = len(tr), len(te)
    tr = tr.assign(lag1=lag1(tr)); te = te.assign(lag1=lag1(te)); tr = tr[tr['lag1'].notna()]; te = te[te['lag1'].notna()]
    assert tr['year'].max() < te['year'].min()
    r = reg[(reg.Question == 'Q1') & (reg.Design == 'Expanding') & (reg.Fold == fold)].iloc[0]; assert (n_tr_full, n_te_full) == (r.Train_rows, r.Test_rows)
    print(f'Q1 fold {fold}: train {n_tr_full}->{len(tr)}, test {n_te_full}->{len(te)} (rows without a t-1 lag dropped)', flush=True)
    for variant in ['level', 'change']:
        ytr = tr[TARGET] if variant == 'level' else tr[TARGET] - tr['lag1']
        for fs, feats in [('hybrid', Q1_H), ('lagonly', Q1_L)]:
            for model in ['Ridge', 'RF', 'XGB']:
                for seed in ([42] if model == 'Ridge' else SEEDS):
                    stem = f'{OUT}/Q1_{variant}_{fs}_f{fold}_{model}_s{seed}'
                    if os.path.exists(stem + '.json'): continue
                    t0 = time.time(); s = tune(make_pipe(model, seed, True), SPACES[model], 'neg_root_mean_squared_error', tr[feats], ytr, tr['country'], seed)
                    raw = s.predict(te[feats]) + (te['lag1'].values if variant == 'change' else 0)
                    n_clip = int(((raw < 0) | (raw > 100)).sum()); pred = np.clip(raw, 0, 100)
                    bp = {k: (v.item() if hasattr(v, 'item') else v) for k, v in s.best_params_.items()}
                    preds = pd.DataFrame(dict(country=te['country'].values, year=te['year'].values, actual=te[TARGET].values, predicted=pred, lag1=te['lag1'].values))
                    preds.assign(Q='Q1', variant=variant, featset=fs, fold=fold, model=model, seed=seed).to_csv(stem + '_preds.csv', index=False)
                    info = dict(**reg_metrics(te[TARGET], pred), Clipped=n_clip, inner_cv_rmse=-s.best_score_)
                    if model == 'Ridge': info['edge'] = edge_flag(bp['est__alpha'], 1e-5, 1e5)
                    json.dump(dict(Q='Q1', variant=variant, featset=fs, design='Expanding', fold=fold, model=model, seed=seed, n_train=len(tr), n_test=len(te), n_train_full=n_tr_full, n_test_full=n_te_full,
                                   n_features=len(feats), best_params=bp, seconds=time.time() - t0, **info), open(stem + '.json', 'w'))
    print(f'  Q1 fold {fold} done, elapsed min {(time.time() - t_all) / 60:.1f}', flush=True)
# ================= Q2 =================
for fold, st in enumerate(Q2_EXP, 1):
    tr, te = q2_fold(q2, *st)
    assert tr['label_year'].max() < te['year'].min() and tr['year'].max() <= st[2] - HORIZON - 1, 'gap rule violated'
    r = reg[(reg.Question == 'Q2') & (reg.Design == 'Expanding') & (reg.Fold == fold)].iloc[0]; assert (len(tr), len(te)) == (r.Train_rows, r.Test_rows), 'fold rows differ from the registry'
    assert (tr['year'] <= tr['year'].max()).all() and tr['median_t'].notna().all() and te['median_t'].notna().all()
    print(f'Q2 fold {fold}: train {len(tr)}, test {len(te)} (no rows dropped; gap rule and registry counts asserted)', flush=True)
    for fs, feats in [('hybrid', Q2_H), ('lagonly', Q2_L)]:
        for model in ['Logit', 'RF', 'XGB']:
            for seed in ([42] if model == 'Logit' else SEEDS):
                stem = f'{OUT}/Q2_level_{fs}_f{fold}_{model}_s{seed}'
                if os.path.exists(stem + '.json'): continue
                t0 = time.time(); s = tune(make_pipe_q2(model, seed, True), SPACES_Q2[model], 'f1', tr[feats], tr['label'], tr['country'], seed)
                pred = s.predict(te[feats]); proba = s.predict_proba(te[feats])[:, 1]; y = te['label']
                bp = {k: (v.item() if hasattr(v, 'item') else v) for k, v in s.best_params_.items()}
                preds = pd.DataFrame(dict(country=te['country'].values, year=te['year'].values, label_year=te['label_year'].values, actual=y.values, predicted=pred, proba=proba))
                preds.assign(Q='Q2', variant='level', featset=fs, fold=fold, model=model, seed=seed).to_csv(stem + '_preds.csv', index=False)
                info = dict(Accuracy=accuracy_score(y, pred), F1=f1_score(y, pred, zero_division=0), pct_pred1=float(pred.mean()), inner_cv_f1=s.best_score_)
                if model == 'Logit': info['edge'] = edge_flag(bp['est__C'], 1e-5, 1e5)
                json.dump(dict(Q='Q2', variant='level', featset=fs, design='Expanding', fold=fold, model=model, seed=seed, n_train=len(tr), n_test=len(te), n_train_full=len(tr), n_test_full=len(te),
                               n_features=len(feats), best_params=bp, seconds=time.time() - t0, **info), open(stem + '.json', 'w'))
    print(f'  Q2 fold {fold} done, elapsed min {(time.time() - t_all) / 60:.1f}', flush=True)
print('ALL DONE', flush=True)
