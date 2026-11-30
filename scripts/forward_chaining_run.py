# SENSITIVITY (forward-chaining tuning): same models, search spaces, 20 iterations, scoring and 5 seeds as the MAIN runs, Set B, expanding design only.
# Only the inner CV changes: forward splits in time inside each outer training window instead of country-grouped shuffled CV.
# Q1: expanding-origin, 3-year validation blocks, >= 5 inner-train years, up to the last 3 blocks, no gap. Q2: 2-year validation blocks, >= 3 inner-train years, up to 3 blocks,
# 5-year purge (inner-train feature year <= validation start - 6, so training labels precede validation features). Q2 fold 1 has no valid split (excluded).
import sys, time, json, os, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts'); from step16_prep import prep
g = globals(); prep(g)
OUT = f'{RESULTS_DIR}/forward_chaining_runs'; os.makedirs(OUT, exist_ok=True)
def inner_splits(train, vb, min_tr, purge, maxs):
    y = train['year'].values; ye, y0 = y.max(), y.min(); out = []; v1 = ye
    while len(out) < maxs:
        v0 = v1 - vb + 1; tr_end = v0 - 1 - purge
        if tr_end - y0 + 1 < min_tr: break
        tri = np.where(y <= tr_end)[0]; vai = np.where((y >= v0) & (y <= v1))[0]
        assert y[tri].max() < y[vai].min()
        out.append((tri, vai)); v1 = v0 - 1
    return out[::-1]
def edge(v, lo=1e-5, hi=1e5): return edge_flag(v, lo, hi)
def edge_flag(v, lo, hi, tol=0.5):
    l = np.log10(v); return bool(l < np.log10(lo) + tol or l > np.log10(hi) - tol)
t_all = time.time()
for Q in ['Q1', 'Q2']:
    setups = Q1_EXP if Q == 'Q1' else Q2_EXP
    for fold, st in enumerate(setups, 1):
        if Q == 'Q2' and fold == 1: continue
        tr, te = (q1_fold(q1, *st) if Q == 'Q1' else q2_fold(q2, *st))
        if Q == 'Q2': assert tr['label_year'].max() < te['year'].min()
        tr = tr.reset_index(drop=True)
        sp = inner_splits(tr, 3, 5, 0, 3) if Q == 'Q1' else inner_splits(tr, 2, 3, 5, 3)
        if Q == 'Q2':  # gap rule inside the window: training labels precede validation features
            for a, b in sp: assert tr['label_year'].values[a].max() < tr['year'].values[b].min()
        for model in (['Ridge', 'RF', 'XGB'] if Q == 'Q1' else ['Logit', 'RF', 'XGB']):
            for seed in ([42] if model in ('Ridge', 'Logit') else SEEDS):
                stem = f'{OUT}/{Q}_Expanding_f{fold}_B_{model}_s{seed}'
                if os.path.exists(stem + '.json'): continue
                t0 = time.time()
                if Q == 'Q1':
                    pipe, space, scoring, yv = make_pipe(model, seed, True), SPACES[model], 'neg_root_mean_squared_error', tr[TARGET]
                else:
                    pipe, space, scoring, yv = make_pipe_q2(model, seed, True), SPACES_Q2[model], 'f1', tr['label']
                search = RandomizedSearchCV(pipe, space, n_iter=N_ITER, cv=sp, scoring=scoring, random_state=seed, n_jobs=-1)
                search.fit(tr[FEAT_B], yv)
                bp = {k: (v.item() if hasattr(v, 'item') else v) for k, v in search.best_params_.items()}
                if Q == 'Q1':
                    raw = search.predict(te[FEAT_B]); n_clip = int(((raw < 0) | (raw > 100)).sum()); pred = np.clip(raw, 0, 100)
                    preds = pd.DataFrame(dict(country=te['country'].values, year=te['year'].values, actual=te[TARGET].values, predicted=pred))
                    info = dict(**reg_metrics(te[TARGET], pred), Clipped=n_clip, inner_cv_rmse=-search.best_score_)
                else:
                    pred = search.predict(te[FEAT_B]); proba = search.predict_proba(te[FEAT_B])[:, 1]; y = te['label']
                    preds = pd.DataFrame(dict(country=te['country'].values, year=te['year'].values, label_year=te['label_year'].values, actual=y.values, predicted=pred, proba=proba))
                    info = dict(Accuracy=accuracy_score(y, pred), F1=f1_score(y, pred, zero_division=0), pct_pred1=float(pred.mean()), inner_cv_f1=search.best_score_)
                if model == 'Ridge': info['edge'] = edge_flag(bp['est__alpha'], 1e-5, 1e5)
                if model == 'Logit': info['edge'] = edge_flag(bp['est__C'], 1e-5, 1e5)
                preds.assign(design='Expanding', fold=fold, featset='B', model=model, seed=seed).to_csv(stem + '_preds.csv', index=False)
                json.dump(dict(Q=Q, design='Expanding', fold=fold, featset='B', model=model, seed=seed, n_train=len(tr), n_test=len(te), n_inner_splits=len(sp),
                               inner_train_rows=[len(a) for a, b in sp], inner_val_rows=[len(b) for a, b in sp], best_params=bp, seconds=time.time() - t0, **info), open(stem + '.json', 'w'))
        print(Q, 'fold', fold, 'done, elapsed min', round((time.time() - t_all) / 60, 1), flush=True)
print('ALL DONE', flush=True)
