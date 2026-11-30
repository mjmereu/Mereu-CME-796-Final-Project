# Step 16 (SUPPLEMENTARY): TabPFN on Set B, expanding + rolling, same folds / Q2 gap rule, no tuning, defaults.
# Preprocessing (identical in every fold, fit on that fold's TRAINING rows only): log1p on gdp, population, energy_per_capita, energy_per_gdp
# -> median imputer with missing indicators (same as the main pipeline) -> TabPFN (no scaler; TabPFN normalises internally). Resumable.
import sys, time, json, os, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts'); from step16_prep import prep
g = globals(); prep(g)
from tabpfn import TabPFNRegressor, TabPFNClassifier
OUT = f'{RESULTS_DIR}/step16_runs'; os.makedirs(OUT, exist_ok=True)
SEEDS16 = [42, 43, 44, 45, 46]
def pre(): return Pipeline(log_step(True) + [('imp', SimpleImputer(strategy='median', add_indicator=True))])
t_all = time.time()
for q, setups_all in [('Q1', {'Expanding': Q1_EXP, 'Rolling': Q1_ROLL}), ('Q2', {'Expanding': Q2_EXP, 'Rolling': Q2_ROLL})]:
    for design, setups in setups_all.items():
        for fold, st in enumerate(setups, 1):
            tr, te = (q1_fold if q == 'Q1' else q2_fold)(q1 if q == 'Q1' else q2, *st)
            assert set(tr.index).isdisjoint(te.index)
            if q == 'Q2': assert tr['label_year'].max() < te['year'].min()
            else: assert tr['year'].max() < te['year'].min()
            p = pre(); Xtr = p.fit_transform(tr[FEAT_B]); Xte = p.transform(te[FEAT_B])
            for seed in SEEDS16:
                stem = f'{OUT}/{q}_{design}_f{fold}_B_TabPFN_s{seed}'
                if os.path.exists(stem + '.json'): continue
                t0 = time.time()
                if q == 'Q1':
                    m = TabPFNRegressor(device='cpu', random_state=seed); m.fit(Xtr, tr[TARGET].values)
                    raw = m.predict(Xte); n_clip = int(((raw < 0) | (raw > 100)).sum()); pred = np.clip(raw, 0, 100)
                    preds = pd.DataFrame(dict(country=te['country'].values, year=te['year'].values, actual=te[TARGET].values, predicted=pred))
                    info = dict(**reg_metrics(te[TARGET], pred), Clipped=n_clip)
                else:
                    m = TabPFNClassifier(device='cpu', random_state=seed); m.fit(Xtr, tr['label'].values)
                    proba = m.predict_proba(Xte)[:, 1]; pred = (proba >= 0.5).astype(int)
                    preds = pd.DataFrame(dict(country=te['country'].values, year=te['year'].values, label_year=te['label_year'].values, actual=te['label'].values, predicted=pred, proba=proba))
                    info = dict(Accuracy=accuracy_score(te['label'], pred), F1=f1_score(te['label'], pred, zero_division=0), pct_pred1=float(pred.mean()))
                preds.assign(design=design, fold=fold, featset='B', model='TabPFN', seed=seed).to_csv(stem + '_preds.csv', index=False)
                json.dump(dict(Q=q, design=design, fold=fold, featset='B', model='TabPFN', seed=seed, n_train=len(tr), n_test=len(te), n_features_in=int(Xtr.shape[1]),
                               seconds=time.time() - t0, tabpfn_version=__import__('tabpfn').__version__, **info), open(stem + '.json', 'w'))
        print(q, design, 'done, elapsed min', round((time.time() - t_all) / 60, 1), flush=True)
print('ALL DONE', flush=True)
