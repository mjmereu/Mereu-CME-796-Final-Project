import nbformat as nbf
nb = nbf.v4.new_notebook()
C = []
def md(s): C.append(nbf.v4.new_markdown_cell(s))
def code(s): C.append(nbf.v4.new_code_cell(s.strip('\n')))

md("# CME 796 Final Project\n## Stage 0-1: Setup, data checks, Q2 labels and walk-forward folds")
code("""
# Imports and library versions
import sys, os
import numpy as np, pandas as pd, sklearn, xgboost, scipy, statsmodels
print(sys.version.split()[0], 'pandas', pd.__version__, 'numpy', np.__version__, 'sklearn', sklearn.__version__,
      'xgboost', xgboost.__version__, 'scipy', scipy.__version__, 'statsmodels', statsmodels.__version__)
""")
code("""
# Paths and constants (run from repo root or notebooks/)
if not os.path.exists('data') and os.path.exists('../data'): os.chdir('..')
DATA_PATH = 'data/World_Energy_Consumption.csv'
RESULTS_DIR = 'results'
os.makedirs(RESULTS_DIR, exist_ok=True)
SEED = 42
TARGET = 'renewables_share_energy'
HORIZON = 5
""")
md("### Step 1: Load data")
code("""
# Load raw data
df_raw = pd.read_csv(DATA_PATH)
print(df_raw.shape, df_raw['year'].min(), df_raw['year'].max(), df_raw['country'].nunique(), 'entities')
""")
md("### Step 2: Keep countries only")
code("""
# Keep countries only (iso_code not null, not OWID_)
is_owid = df_raw['iso_code'].astype(str).str.startswith('OWID_')
print('OWID_ codes in file:', is_owid.sum())
countries = df_raw[df_raw['iso_code'].notna() & ~is_owid].copy()
print('country rows:', len(countries), '| countries:', countries['country'].nunique())
print('duplicate country-year rows:', countries.duplicated(['country', 'year']).sum())
""")
code("""
# Countries kept
print(sorted(countries['country'].unique()))
""")
md("### Step 3: Why 1990? Feature completeness by year")
code("""
# Feature sets
FEAT_A = ['fossil_fuel_consumption', 'energy_per_gdp', 'energy_per_capita', 'gdp', 'population',
          'coal_share_elec', 'gas_share_elec', 'oil_share_elec', 'nuclear_share_elec',
          'energy_cons_change_pct', 'fossil_cons_change_pct', 'coal_cons_change_pct',
          'gas_cons_change_pct', 'oil_cons_change_pct', 'nuclear_cons_change_pct']
FEAT_B = [f for f in FEAT_A if f not in ['fossil_fuel_consumption', 'coal_share_elec', 'gas_share_elec', 'oil_share_elec']]
print(len(FEAT_A), len(FEAT_B), 'dropped in B:', sorted(set(FEAT_A) - set(FEAT_B)))
""")
code("""
# Completeness by year among rows with a target (1965+)
d65 = countries[(countries['year'] >= 1965) & countries[TARGET].notna()]
comp = d65.groupby('year').apply(lambda g: pd.Series({
    'n_countries': len(g),
    'pct_A_features_present': g[FEAT_A].notna().mean().mean() * 100,
    'pct_B_features_present': g[FEAT_B].notna().mean().mean() * 100,
    'pct_complete_rows_A': g[FEAT_A].notna().all(axis=1).mean() * 100,
    'pct_complete_rows_B': g[FEAT_B].notna().all(axis=1).mean() * 100}), include_groups=False).round(1)
comp.to_csv(f'{RESULTS_DIR}/step3_completeness_by_year.csv')
print(comp.loc[[1965, 1970, 1975, 1980, 1985, 1988, 1989, 1990, 1991, 1995, 2000, 2010, 2018, 2019, 2022]])
""")
code("""
# Which features drive the drop before 1990 and after 2018
chk = d65.assign(period=pd.cut(d65['year'], [1964, 1989, 2018, 2022], labels=['1965-89', '1990-2018', '2019-22']))
print(chk.groupby('period', observed=True)[FEAT_A].apply(lambda g: g.notna().mean() * 100).round(0).T)
print(chk.groupby('period', observed=True).size())
""")
code("""
# Plot completeness
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(comp.index, comp['pct_A_features_present'], label='Set A: % feature cells present')
ax.plot(comp.index, comp['pct_B_features_present'], label='Set B: % feature cells present')
ax.plot(comp.index, comp['n_countries'] / comp['n_countries'].max() * 100, label='Countries with target (% of max)', ls='--')
ax.axvline(1990, color='k', ls=':', label='1990 cutoff')
ax.set_xlabel('Year'); ax.set_ylabel('%'); ax.set_title('Feature completeness by year (countries with a target)')
ax.legend(); plt.tight_layout(); plt.savefig('figures/step3_completeness.png', dpi=150); plt.show()
""")
md("### Data facts check (Section 4)")
code("""
# Target-complete data 1990-2022 (q_all feeds Q2 labels; Q1 is capped at 2018 below)
q_all = countries[(countries['year'] >= 1990) & (countries['year'] <= 2022) & countries[TARGET].notna()].copy()
q_all = q_all.sort_values(['country', 'year']).reset_index(drop=True)
q1 = q_all
t65 = d65
print('1965+ rows / countries:', len(t65), t65['country'].nunique(), '(expected 3382 / 75)')
print('1990+ rows / countries:', len(q1), q1['country'].nunique(), '(expected 2230 / 75)')
print('median years per country:', q1.groupby('country').size().median(), '(expected 33)')
print('complete-case rows, Set A:', q1[FEAT_A].notna().all(axis=1).sum(), '(you said ~1660)')
print('complete-case rows, Set A w/o nuclear_cons_change_pct:', q1[[f for f in FEAT_A if f != 'nuclear_cons_change_pct']].notna().all(axis=1).sum())
print('complete-case rows, Set B:', q1[FEAT_B].notna().all(axis=1).sum())
print('% missing nuclear_cons_change_pct:', round(q1['nuclear_cons_change_pct'].isna().mean() * 100, 1))
""")
md("### Missingness by year: gdp, energy_per_gdp, nuclear_cons_change_pct (decides the Q1 cap)")
code("""
# % missing by year among target rows, 1990-2022
miss_cols = ['gdp', 'energy_per_gdp', 'nuclear_cons_change_pct']
miss = q_all.groupby('year')[miss_cols].apply(lambda g: g.isna().mean() * 100).round(1)
miss['n_rows'] = q_all.groupby('year').size()
miss.to_csv(f'{RESULTS_DIR}/missingness_by_year.csv')
print(miss.to_string())
""")
code("""
# Last year gdp and energy_per_gdp exist, and the nuclear_cons_change_pct range
last_ok = q_all[q_all[['gdp', 'energy_per_gdp']].notna().any(axis=1)]['year'].max()
print('last year with any gdp or energy_per_gdp value:', last_ok)
print('rows 1990-2018 missing gdp / energy_per_gdp:', q_all[q_all['year'] <= 2018][['gdp', 'energy_per_gdp']].isna().sum().to_dict(), 'of', (q_all['year'] <= 2018).sum())
print('rows 2019-2022 missing gdp / energy_per_gdp:', q_all[q_all['year'] >= 2019][['gdp', 'energy_per_gdp']].isna().sum().to_dict(), 'of', (q_all['year'] >= 2019).sum())
print('nuclear_cons_change_pct % missing by year: min', miss['nuclear_cons_change_pct'].min(), 'max', miss['nuclear_cons_change_pct'].max())
""")
code("""
# Cap Q1 at 2018 (last year gdp and energy_per_gdp exist)
Q1_LAST_YEAR = 2018
q1 = q_all[q_all['year'] <= Q1_LAST_YEAR].copy()
print('Q1 rows / countries:', len(q1), q1['country'].nunique(), '(expected 1957 / 75)')
assert len(q1) == 1957 and q1['country'].nunique() == 75
""")
md("### Step 6: Q2 labels (t+5, above/below that year's cross-country median)")
code("""
# Shares by country-year (calendar join, not positional shift)
share = q_all[['country', 'year', TARGET]]
fut = share.rename(columns={TARGET: 'share_t5', 'year': 'label_year'})
""")
code("""
# Median and terciles across ALL countries with a share in each label year
stats = share.groupby('year')[TARGET].agg(median='median', t1=lambda x: x.quantile(1/3), t2=lambda x: x.quantile(2/3), n='size')
stats.index.name = 'label_year'
stats = stats.reset_index()
print(stats.head(3).to_string(index=False))
""")
code("""
# Pair feature year t with label year t+5
q_all['label_year'] = q_all['year'] + HORIZON
q2 = q_all.merge(fut, on=['country', 'label_year'], how='inner').merge(stats, on='label_year')
print('rows with share at t AND t+5:', len(q2), '(expected 1860)')
print('feature years:', q2['year'].min(), 'to', q2['year'].max())
""")
code("""
# Explain the 1900 vs 1860 gap from Gemini's notebook
full = countries[(countries['year'] >= 1990) & (countries['year'] <= 2022)][['country', 'year', TARGET]]
g = full.assign(label_year=full['year'] + HORIZON).merge(fut, on=['country', 'label_year'])
print('rows with valid share at t+5 (share at t may be null):', len(g))
print('of those, share at t is null:', g[TARGET].isna().sum())
print('=> 1900 - 40 =', len(g) - g[TARGET].isna().sum())
""")
code("""
# Binary label (strictly above median) and tercile label (top=1, bottom=0, middle dropped)
q2['label'] = (q2['share_t5'] > q2['median']).astype(int)
q2['label_tercile'] = np.select([q2['share_t5'] <= q2['t1'], q2['share_t5'] > q2['t2']], [0, 1], default=np.nan)
print('binary balance:', q2['label'].value_counts(normalize=True).round(3).to_dict())
print('tercile kept rows:', q2['label_tercile'].notna().sum(), '| balance:', q2['label_tercile'].value_counts(normalize=True).round(3).to_dict())
""")
code("""
# Label balance by label year
bal = q2.groupby('label_year').agg(n=('label', 'size'), pct_above=('label', 'mean'), tercile_n=('label_tercile', 'count')).round(3)
print(bal.to_string())
print('min / max share above median:', bal['pct_above'].min(), bal['pct_above'].max())
""")
code("""
# Save labeled Q2 data
q2.to_csv(f'{RESULTS_DIR}/q2_labeled.csv', index=False)
bal.to_csv(f'{RESULTS_DIR}/q2_label_balance_by_year.csv')
""")
md("### Step 7: Walk-forward folds")
code("""
# Fold definitions: (train_start, train_end, test_start, test_end)
Q1_EXP = [(1990, 2000, 2001, 2005), (1990, 2005, 2006, 2010), (1990, 2010, 2011, 2015), (1990, 2015, 2016, 2018)]  # capped at 2018
Q1_ROLL = [(1990, 1994, 1995, 1999), (1995, 1999, 2000, 2004), (2000, 2004, 2005, 2009), (2005, 2009, 2010, 2014), (2010, 2014, 2015, 2018)]  # capped at 2018
Q2_EXP = [(1990, 2000, 2001, 2005), (1990, 2005, 2006, 2010), (1990, 2010, 2011, 2015), (1990, 2015, 2016, 2020)]
Q2_ROLL = [(1990, 1994, 2000, 2004), (1995, 1999, 2005, 2009), (2000, 2004, 2010, 2014), (2005, 2009, 2015, 2019)]
MAX_T = 2022 - HORIZON
Q1_WINDOW_BLOCKS = [(2006, 2010), (2011, 2015), (2016, 2018)]  # Step 12b test blocks (Q1)
""")
code("""
# Fold row selectors (Q1: no gap rule; Q2: t + 5 < test_start, test t <= 2017)
def q1_fold(df, tr0, tr1, te0, te1):
    tr = df[(df['year'] >= tr0) & (df['year'] <= tr1)]
    te = df[(df['year'] >= te0) & (df['year'] <= te1)]
    assert tr['year'].max() < te['year'].min()
    return tr, te

def q2_fold(df, tr0, tr1, te0, te1):
    tr = df[(df['year'] >= tr0) & (df['year'] <= min(tr1, te0 - HORIZON - 1))]
    te = df[(df['year'] >= te0) & (df['year'] <= min(te1, MAX_T))]
    assert tr['label_year'].max() < te['year'].min(), 'gap rule violated'
    assert te['year'].max() <= MAX_T
    return tr, te
""")
code("""
# Expected counts (train, test) from the handoff
EXP = {('Q1', 'Expanding'): [(745, 330), (1075, 336), (1411, 340), (1751, 206)],
       ('Q1', 'Rolling'): [(330, 349), (349, 330), (330, 334), (334, 340), (340, 274)],
       ('Q2', 'Expanding'): [(391, 330), (720, 334), (1050, 340), (1384, 136)],
       ('Q2', 'Rolling'): [(327, 330), (327, 332), (330, 340), (332, 204)]}
SETUPS = {('Q1', 'Expanding'): Q1_EXP, ('Q1', 'Rolling'): Q1_ROLL, ('Q2', 'Expanding'): Q2_EXP, ('Q2', 'Rolling'): Q2_ROLL}
""")
code("""
# Build fold table next to expected counts
rows = []
for (q, design), setups in SETUPS.items():
    data, fn = (q1, q1_fold) if q == 'Q1' else (q2, q2_fold)
    for i, (a, b, c, d) in enumerate(setups):
        tr, te = fn(data, a, b, c, d)
        e_tr, e_te = EXP[(q, design)][i]
        rows.append(dict(Question=q, Design=design, Fold=i + 1, Train_years=f"{tr['year'].min()}-{tr['year'].max()}",
                         Test_years=f"{te['year'].min()}-{te['year'].max()}", Train_rows=len(tr), Exp_train=e_tr,
                         Test_rows=len(te), Exp_test=e_te, Match=(len(tr) == e_tr and len(te) == e_te)))
fold_tbl = pd.DataFrame(rows)
print(fold_tbl.to_string(index=False))
""")
code("""
# All folds must match expected counts
print('all folds match:', fold_tbl['Match'].all(), '| n folds:', len(fold_tbl))
assert fold_tbl['Match'].all()
fold_tbl.to_csv(f'{RESULTS_DIR}/fold_registry.csv', index=False)
""")
code("""
# gdp and energy_per_gdp missing counts in every Q2 fold (train and test)
chk_rows = []
for (q, design), setups in SETUPS.items():
    if q != 'Q2': continue
    for i, st in enumerate(setups):
        tr, te = q2_fold(q2, *st)
        chk_rows.append(dict(Design=design, Fold=i + 1, train_max_year=tr['year'].max(), test_max_year=te['year'].max(),
                             gdp_miss_train=tr['gdp'].isna().sum(), epg_miss_train=tr['energy_per_gdp'].isna().sum(),
                             gdp_miss_test=te['gdp'].isna().sum(), epg_miss_test=te['energy_per_gdp'].isna().sum()))
q2chk = pd.DataFrame(chk_rows)
print(q2chk.to_string(index=False))
print('Q2 rows (all) missing gdp / energy_per_gdp:', q2[['gdp', 'energy_per_gdp']].isna().sum().to_dict())
""")
code("""
# Q2 class balance per fold (test set)
bal_rows = []
for (q, design), setups in SETUPS.items():
    if q != 'Q2': continue
    for i, s in enumerate(setups):
        tr, te = q2_fold(q2, *s)
        bal_rows.append(dict(Design=design, Fold=i + 1, train_pct_1=round(tr['label'].mean(), 3), test_pct_1=round(te['label'].mean(), 3), test_n=len(te)))
print(pd.DataFrame(bal_rows).to_string(index=False))
""")

md("## Stage 2 / Step 9: Baselines")
code("""
# Metric helpers
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
def reg_metrics(y, p):
    return dict(RMSE=np.sqrt(mean_squared_error(y, p)), MAE=mean_absolute_error(y, p), R2=r2_score(y, p))
""")
code("""
# Q1 baselines per fold: last known training share per country, and training mean
q1_rows, q1_preds = [], []
for design, setups in [('Expanding', Q1_EXP), ('Rolling', Q1_ROLL)]:
    for i, st in enumerate(setups, 1):
        tr, te = q1_fold(q1, *st)
        last = tr.sort_values('year').groupby('country')[TARGET].last()
        train_median, train_mean = tr[TARGET].median(), tr[TARGET].mean()
        p_last = te['country'].map(last)
        fb = p_last.isna()
        p_last = p_last.fillna(train_median)
        for name, p in [('Last known share', p_last), ('Training mean', pd.Series(train_mean, index=te.index))]:
            n_clip = int(((p < 0) | (p > 100)).sum())
            p = p.clip(0, 100)
            q1_rows.append(dict(Design=design, Fold=i, Model=name, Test_years=f"{te['year'].min()}-{te['year'].max()}", n_test=len(te),
                                **reg_metrics(te[TARGET], p), Fallback_rows=int(fb.sum()) if name == 'Last known share' else 0,
                                Fallback_countries=te.loc[fb, 'country'].nunique() if name == 'Last known share' else 0, Clipped=n_clip))
            q1_preds.append(pd.DataFrame(dict(country=te['country'], year=te['year'], actual=te[TARGET], predicted=p, model=name, design=design, fold=i, seed=0)))
q1_base = pd.DataFrame(q1_rows)
q1_base_preds = pd.concat(q1_preds)
print(q1_base.round(3).to_string(index=False))
""")
code("""
# Q1 baselines: mean and SD across folds
q1_base_sum = q1_base.groupby(['Design', 'Model'])[['RMSE', 'MAE', 'R2']].agg(['mean', 'std']).round(3)
print(q1_base_sum)
""")
code("""
# Evidence for the Q1 baseline: spot check one country in expanding fold 1 and the fallback counts
tr, te = q1_fold(q1, *Q1_EXP[0])
c = 'Brazil'
print(c, 'last train year / share:', tr[tr.country == c].sort_values('year')[['year', TARGET]].iloc[-1].tolist())
print(q1_base_preds[(q1_base_preds.country == c) & (q1_base_preds.design == 'Expanding') & (q1_base_preds.fold == 1) & (q1_base_preds.model == 'Last known share')].head(3).to_string(index=False))
print('countries in test but not in train, by fold:'); print(q1_base[q1_base.Model == 'Last known share'][['Design', 'Fold', 'Fallback_rows', 'Fallback_countries']].to_string(index=False))
print('predictions outside [0,100] before clipping:', int(q1_base['Clipped'].sum()))
""")
code("""
# Q2 persistence baseline: predict 1 if share at t is above the median share in year t
med_t = share.groupby('year')[TARGET].median()
q2['median_t'] = q2['year'].map(med_t)
assert q2['median_t'].notna().all() and q2[TARGET].notna().all()
q2['persist_pred'] = (q2[TARGET] > q2['median_t']).astype(int)
print('rows:', len(q2), '| persistence predicts 1 for', round(q2['persist_pred'].mean(), 3))
""")
code("""
# Q2 persistence per fold (test sets)
q2_rows, q2_preds = [], []
for design, setups in [('Expanding', Q2_EXP), ('Rolling', Q2_ROLL)]:
    for i, st in enumerate(setups, 1):
        tr, te = q2_fold(q2, *st)
        y, p = te['label'], te['persist_pred']
        tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
        q2_rows.append(dict(Design=design, Fold=i, Model='Persistence', Test_years=f"{te['year'].min()}-{te['year'].max()}", n_test=len(te),
                            pct_class1=round(y.mean(), 3), Accuracy=accuracy_score(y, p), Precision=precision_score(y, p, zero_division=0),
                            Recall=recall_score(y, p, zero_division=0), F1=f1_score(y, p, zero_division=0), TN=tn, FP=fp, FN=fn, TP=tp))
        q2_preds.append(pd.DataFrame(dict(country=te['country'], year=te['year'], label_year=te['label_year'], actual=y, predicted=p, model='Persistence', design=design, fold=i, seed=0)))
q2_base = pd.DataFrame(q2_rows)
q2_base_preds = pd.concat(q2_preds)
print(q2_base.round(3).to_string(index=False))
print(q2_base.groupby('Design')[['Accuracy', 'Precision', 'Recall', 'F1']].agg(['mean', 'std']).round(3))
""")
code("""
# Evidence for persistence: row check, and that confusion counts add up to the test sizes
r = q2[(q2.country == 'Brazil') & (q2.year == 2005)][['country', 'year', TARGET, 'median_t', 'label_year', 'share_t5', 'median', 'label', 'persist_pred']]
print(r.to_string(index=False))
assert (q2_base[['TN', 'FP', 'FN', 'TP']].sum(axis=1) == q2_base['n_test']).all()
print('confusion counts sum to n_test in every fold: True')
""")
code("""
# Save baseline results
q1_base.to_csv(f'{RESULTS_DIR}/baselines_q1_per_fold.csv', index=False)
q2_base.to_csv(f'{RESULTS_DIR}/baselines_q2_per_fold.csv', index=False)
q1_base_preds.to_csv(f'{RESULTS_DIR}/baselines_q1_predictions.csv', index=False)
q2_base_preds.to_csv(f'{RESULTS_DIR}/baselines_q2_predictions.csv', index=False)
""")


md("## Stage 3 / Steps 8 and 10: Q1 models on walk-forward folds")
code("""
# Run settings (FAST_MODE: 2 seeds, 8 search iterations)
FAST_MODE = False
SEEDS = [42, 43] if FAST_MODE else [42, 43, 44, 45, 46]
N_ITER = 8 if FAST_MODE else 20
RUNS_DIR = f'{RESULTS_DIR}/q1_runs_raw'          # raw features (robustness variant)
RUNS_DIR_LOG = f'{RESULTS_DIR}/q1_runs_log1p'    # MAIN: log1p, widened linear ranges
RUNS_DIR_LOG_NARROW = f'{RESULTS_DIR}/q1_runs_log1p_narrow'  # log1p, linear ranges 1e-3..1e3 (robustness)
for d in [RUNS_DIR, RUNS_DIR_LOG, RUNS_DIR_LOG_NARROW]: os.makedirs(d, exist_ok=True)
FEATSETS = {'A': FEAT_A, 'B': FEAT_B}
print('FAST_MODE', FAST_MODE, '| seeds', SEEDS, '| n_iter', N_ITER)
""")
code("""
# Pipelines: median imputer (+ missing indicator), scaler for Ridge only
import json, time
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import RandomizedSearchCV, GroupKFold
from scipy.stats import loguniform, randint, uniform

from sklearn.base import BaseEstimator, TransformerMixin
LOG_COLS = ['gdp', 'population', 'energy_per_capita', 'energy_per_gdp', 'fossil_fuel_consumption']

class Log1pCols(BaseEstimator, TransformerMixin):
    # log1p on strictly positive level columns only (change_pct and share columns untouched)
    def __init__(self, cols=None):
        self.cols = cols
    def fit(self, X, y=None):
        c = [x for x in (self.cols or []) if x in X.columns]
        assert (X[c].min() > 0).all(), 'log1p columns must be positive'
        return self
    def transform(self, X):
        X = X.copy()
        for c in (self.cols or []):
            if c in X.columns:
                X[c] = np.log1p(X[c])
        return X

def log_step(log1p):
    return [('log', Log1pCols(LOG_COLS))] if log1p else []

def make_pipe(model_name, seed, log1p=False):
    steps = log_step(log1p) + [('imp', SimpleImputer(strategy='median', add_indicator=True))]
    if model_name == 'Ridge':
        steps += [('sc', StandardScaler()), ('est', Ridge())]
    elif model_name == 'RF':
        steps += [('est', RandomForestRegressor(random_state=seed, n_jobs=1))]
    else:
        steps += [('est', XGBRegressor(random_state=seed, n_jobs=1))]
    return Pipeline(steps)
""")
code("""
# Search spaces
SPACES = {
    'Ridge': {'est__alpha': loguniform(1e-5, 1e5)},  # widened from 1e-3..1e3 (narrow runs kept as a variant)
    'RF': {'est__n_estimators': [200, 500], 'est__max_depth': [3, 5, 8, 12, None],
           'est__min_samples_leaf': [1, 3, 5, 10], 'est__max_features': ['sqrt', 0.5, 1.0]},
    'XGB': {'est__n_estimators': randint(100, 601), 'est__learning_rate': loguniform(0.01, 0.3),
            'est__max_depth': randint(2, 7), 'est__subsample': uniform(0.6, 0.4), 'est__colsample_bytree': uniform(0.6, 0.4)}}
""")
code("""
# Tune inside the training window (country-grouped shuffled CV), predict test, clip to 0-100
def fit_eval_q1(train, test, feats, model_name, seed, log1p=False):
    assert train['year'].max() < test['year'].min() and set(train.index).isdisjoint(test.index)
    g = train['country']
    cv = GroupKFold(n_splits=min(5, g.nunique()), shuffle=True, random_state=seed)
    search = RandomizedSearchCV(make_pipe(model_name, seed, log1p), SPACES[model_name], n_iter=N_ITER, cv=cv,
                                scoring='neg_root_mean_squared_error', random_state=seed, n_jobs=-1)
    t0 = time.time()
    search.fit(train[feats], train[TARGET], groups=g)
    raw = search.predict(test[feats])
    n_clip = int(((raw < 0) | (raw > 100)).sum())
    pred = np.clip(raw, 0, 100)
    out = dict(**reg_metrics(test[TARGET], pred), Clipped=n_clip, inner_cv_rmse=-search.best_score_,
               best_params={k: (v.item() if hasattr(v, 'item') else v) for k, v in search.best_params_.items()}, seconds=time.time() - t0)
    preds = pd.DataFrame(dict(country=test['country'].values, year=test['year'].values, actual=test[TARGET].values, predicted=pred))
    return out, preds
""")
code("""
# Run one (design, fold, feature set, model, seed); skip if already saved
SETUP_Q1 = {'Expanding': Q1_EXP, 'Rolling': Q1_ROLL}
def run_q1(design, fold, fs, model_name, seed, variant='raw'):
    stem = f"{RUNS_DIR_LOG if variant == 'log1p' else RUNS_DIR}/{design}_f{fold}_{fs}_{model_name}_s{seed}"
    if os.path.exists(stem + '.json'):
        return
    tr, te = q1_fold(q1, *SETUP_Q1[design][fold - 1])
    out, preds = fit_eval_q1(tr, te, FEATSETS[fs], model_name, seed, log1p=(variant == 'log1p'))
    preds.assign(design=design, fold=fold, featset=fs, model=model_name, seed=seed).to_csv(stem + '_preds.csv', index=False)
    json.dump(dict(design=design, fold=fold, featset=fs, model=model_name, seed=seed, variant=variant, n_train=len(tr), n_test=len(te), **out), open(stem + '.json', 'w'))
""")
code("""
# Run the chosen folds (resumable; results saved after every run)
RUN_FOLDS = [('Expanding', i) for i in range(1, 5)] + [('Rolling', i) for i in range(1, 6)]
t_all = time.time()
for design, fold in RUN_FOLDS:
    for fs in FEATSETS:
        for m in ['Ridge', 'RF', 'XGB']:
            for seed in ([42] if m == 'Ridge' else SEEDS):
                run_q1(design, fold, fs, m, seed)
    print(design, fold, 'done, elapsed min:', round((time.time() - t_all) / 60, 1))
""")
code("""
# Load all saved Q1 runs
def load_runs(runs_dir):
    return pd.DataFrame([json.load(open(f'{runs_dir}/{f}')) for f in sorted(os.listdir(runs_dir)) if f.endswith('.json')])
q1_runs = load_runs(RUNS_DIR)
print(len(q1_runs), 'runs |', q1_runs['seconds'].sum() / 60, 'min total fit time')
""")
code("""
# First fold: models (mean +/- SD over seeds) next to the baselines
f1 = q1_runs[(q1_runs.design == 'Expanding') & (q1_runs.fold == 1)]
res = f1.groupby(['featset', 'model']).agg(n_seeds=('seed', 'size'), RMSE=('RMSE', 'mean'), RMSE_sd=('RMSE', 'std'), MAE=('MAE', 'mean'),
                                           R2=('R2', 'mean'), R2_sd=('R2', 'std'), Clipped=('Clipped', 'sum'), inner_cv_RMSE=('inner_cv_rmse', 'mean')).round(3)
print(res)
b = q1_base[(q1_base.Design == 'Expanding') & (q1_base.Fold == 1)][['Model', 'RMSE', 'MAE', 'R2']].round(3)
print(); print(b.to_string(index=False))
""")
code("""
# Best hyperparameters per run, first fold
print(f1[['featset', 'model', 'seed', 'RMSE', 'best_params']].to_string(index=False))
""")

code("""
# Per-fold Q1 results: models (mean over seeds) with seed SD, plus baselines
pf = q1_runs.groupby(['design', 'fold', 'featset', 'model']).agg(n_seeds=('seed', 'size'), RMSE=('RMSE', 'mean'), RMSE_seed_sd=('RMSE', 'std'),
        MAE=('MAE', 'mean'), R2=('R2', 'mean'), Clipped=('Clipped', 'sum')).reset_index()
pf.to_csv(f'{RESULTS_DIR}/q1_per_fold_models.csv', index=False)
print(pf.round(3).to_string(index=False))
""")
code("""
# Mean +/- SD across folds, models and baselines (design x feature set x model)
agg = pf.groupby(['design', 'featset', 'model']).agg(RMSE_mean=('RMSE', 'mean'), RMSE_sd=('RMSE', 'std'), MAE_mean=('MAE', 'mean'), MAE_sd=('MAE', 'std'),
        R2_mean=('R2', 'mean'), R2_sd=('R2', 'std'), Clipped=('Clipped', 'sum')).round(3)
base_agg = q1_base.groupby(['Design', 'Model']).agg(RMSE_mean=('RMSE', 'mean'), RMSE_sd=('RMSE', 'std'), MAE_mean=('MAE', 'mean'), MAE_sd=('MAE', 'std'),
        R2_mean=('R2', 'mean'), R2_sd=('R2', 'std')).round(3)
agg.to_csv(f'{RESULTS_DIR}/q1_summary_models.csv')
print(agg.to_string()); print(); print(base_agg.to_string())
""")
code("""
# Clipping counts by design, set and model (predictions outside 0-100, per seed summed)
print(q1_runs.groupby(['design', 'featset', 'model'])['Clipped'].agg(['sum', 'max']).rename(columns={'sum': 'total_clipped_all_seeds', 'max': 'max_single_run'}).to_string())
print('test rows per design:', {d: int(q1_runs[q1_runs.design == d].drop_duplicates(['fold'])['n_test'].sum()) for d in ['Expanding', 'Rolling']})
""")
code("""
# Run-count and runtime check
print(len(q1_runs), 'runs (expected 9 folds x 2 sets x (1 + 5 + 5) = 198) | fit time min:', round(q1_runs['seconds'].sum() / 60, 1))
assert len(q1_runs) == 198
""")

md("## Stage 4 / Step 11: Q2 models on walk-forward folds (with the 5-year gap rule)")
code("""
# Q2 setup: same pipeline pieces, classifiers, F1 scoring
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
RUNS_DIR_Q2 = f'{RESULTS_DIR}/q2_runs_raw'
RUNS_DIR_Q2_LOG = f'{RESULTS_DIR}/q2_runs_log1p'
RUNS_DIR_Q2_LOG_NARROW = f'{RESULTS_DIR}/q2_runs_log1p_narrow'
for d in [RUNS_DIR_Q2, RUNS_DIR_Q2_LOG, RUNS_DIR_Q2_LOG_NARROW]: os.makedirs(d, exist_ok=True)

def make_pipe_q2(model_name, seed, log1p=False):
    steps = log_step(log1p) + [('imp', SimpleImputer(strategy='median', add_indicator=True))]
    if model_name == 'Logit':
        steps += [('sc', StandardScaler()), ('est', LogisticRegression(max_iter=5000))]
    elif model_name == 'RF':
        steps += [('est', RandomForestClassifier(random_state=seed, n_jobs=1))]
    else:
        steps += [('est', XGBClassifier(random_state=seed, n_jobs=1))]
    return Pipeline(steps)

# Logit C widened from 1e-3..1e3
SPACES_Q2 = {'Logit': {'est__C': loguniform(1e-5, 1e5)}, 'RF': SPACES['RF'], 'XGB': SPACES['XGB']}
""")
code("""
# Tune inside the training window (country-grouped shuffled CV, F1), predict test
def fit_eval_q2(train, test, feats, model_name, seed, log1p=False):
    assert train['label_year'].max() < test['year'].min(), 'gap rule violated'
    assert set(train.index).isdisjoint(test.index)
    g = train['country']
    cv = GroupKFold(n_splits=min(5, g.nunique()), shuffle=True, random_state=seed)
    search = RandomizedSearchCV(make_pipe_q2(model_name, seed, log1p), SPACES_Q2[model_name], n_iter=N_ITER, cv=cv,
                                scoring='f1', random_state=seed, n_jobs=-1)
    t0 = time.time()
    search.fit(train[feats], train['label'], groups=g)
    pred = search.predict(test[feats])
    proba = search.predict_proba(test[feats])[:, 1]
    y = test['label']
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = dict(Accuracy=accuracy_score(y, pred), Precision=precision_score(y, pred, zero_division=0), Recall=recall_score(y, pred, zero_division=0),
               F1=f1_score(y, pred, zero_division=0), TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp), pct_pred1=float(pred.mean()), pct_class1=float(y.mean()),
               inner_cv_f1=search.best_score_, best_params={k: (v.item() if hasattr(v, 'item') else v) for k, v in search.best_params_.items()}, seconds=time.time() - t0)
    preds = pd.DataFrame(dict(country=test['country'].values, year=test['year'].values, label_year=test['label_year'].values, actual=y.values, predicted=pred, proba=proba))
    return out, preds
""")
code("""
# Run one Q2 (design, fold, feature set, model, seed); skip if already saved
SETUP_Q2 = {'Expanding': Q2_EXP, 'Rolling': Q2_ROLL}
def run_q2(design, fold, fs, model_name, seed, variant='raw'):
    stem = f"{RUNS_DIR_Q2_LOG if variant == 'log1p' else RUNS_DIR_Q2}/{design}_f{fold}_{fs}_{model_name}_s{seed}"
    if os.path.exists(stem + '.json'):
        return
    tr, te = q2_fold(q2, *SETUP_Q2[design][fold - 1])
    out, preds = fit_eval_q2(tr, te, FEATSETS[fs], model_name, seed, log1p=(variant == 'log1p'))
    preds.assign(design=design, fold=fold, featset=fs, model=model_name, seed=seed).to_csv(stem + '_preds.csv', index=False)
    json.dump(dict(design=design, fold=fold, featset=fs, model=model_name, seed=seed, variant=variant, n_train=len(tr), n_test=len(te), **out), open(stem + '.json', 'w'))
""")
code("""
# Run the chosen Q2 folds (resumable)
RUN_FOLDS_Q2 = [('Expanding', 1)]
t_all = time.time()
for design, fold in RUN_FOLDS_Q2:
    for fs in FEATSETS:
        for m in ['Logit', 'RF', 'XGB']:
            for seed in ([42] if m == 'Logit' else SEEDS):
                run_q2(design, fold, fs, m, seed)
    print(design, fold, 'done, elapsed min:', round((time.time() - t_all) / 60, 1))
""")
code("""
# Load all saved Q2 runs
q2_runs = load_runs(RUNS_DIR_Q2)
print(len(q2_runs), 'runs |', round(q2_runs['seconds'].sum() / 60, 1), 'min fit time')
""")
code("""
# Q2 first fold: models (mean +/- SD over seeds) next to the persistence baseline
g1 = q2_runs[(q2_runs.design == 'Expanding') & (q2_runs.fold == 1)]
res2 = g1.groupby(['featset', 'model']).agg(n_seeds=('seed', 'size'), Acc=('Accuracy', 'mean'), Acc_sd=('Accuracy', 'std'), Prec=('Precision', 'mean'),
        Rec=('Recall', 'mean'), F1=('F1', 'mean'), F1_sd=('F1', 'std'), TN=('TN', 'mean'), FP=('FP', 'mean'), FN=('FN', 'mean'), TP=('TP', 'mean'),
        pct_pred1=('pct_pred1', 'mean'), inner_cv_F1=('inner_cv_f1', 'mean')).round(3)
print(res2.to_string()); print()
print(q2_base[(q2_base.Design == 'Expanding') & (q2_base.Fold == 1)][['Model', 'n_test', 'pct_class1', 'Accuracy', 'Precision', 'Recall', 'F1', 'TN', 'FP', 'FN', 'TP']].round(3).to_string(index=False))
""")
code("""
# Best hyperparameters per run, Q2 first fold
print(g1[['featset', 'model', 'seed', 'Accuracy', 'F1', 'best_params']].to_string(index=False))
""")

md("## Preprocessing fix: log1p on level features (raw results kept as a labeled robustness variant)")
code("""
# Skew before and after log1p (training rows 1990-2018)
print(pd.DataFrame({'skew_raw': q1[LOG_COLS].skew(), 'skew_log1p': np.log1p(q1[LOG_COLS]).skew(), 'min': q1[LOG_COLS].min(), 'n_missing': q1[LOG_COLS].isna().sum()}).round(2))
""")
code("""
# Load the saved log1p Q1 runs made with the NARROW linear range (Ridge all folds + trees on expanding fold 1)
q1_log = load_runs(RUNS_DIR_LOG_NARROW)
print(len(q1_log), 'log1p (narrow range) Q1 runs (expected 18 Ridge + 20 tree = 38)')
""")
code("""
# Q1 Ridge: raw vs log1p, per fold
q1_raw_all = load_runs(RUNS_DIR)
def pick(df, **kw):
    for k, v in kw.items(): df = df[df[k] == v]
    return df
rows = []
for (d, f, fs), g in q1_raw_all[q1_raw_all.model == 'Ridge'].groupby(['design', 'fold', 'featset']):
    n = pick(q1_log, design=d, fold=f, featset=fs, model='Ridge').iloc[0]; o = g.iloc[0]
    rows.append(dict(design=d, fold=f, featset=fs, RMSE_raw=o.RMSE, RMSE_log=n.RMSE, MAE_raw=o.MAE, MAE_log=n.MAE, R2_raw=o.R2, R2_log=n.R2, Clip_raw=o.Clipped, Clip_log=n.Clipped, alpha_raw=o.best_params['est__alpha'], alpha_log=n.best_params['est__alpha']))
cmp_ridge = pd.DataFrame(rows)
cmp_ridge.round(3).to_csv(f'{RESULTS_DIR}/compare_q1_ridge_raw_vs_log1p.csv', index=False)
print(cmp_ridge.round(3).to_string(index=False))
""")
code("""
# Q1 Ridge: mean +/- SD across folds, raw vs log1p, next to baselines
sm = cmp_ridge.groupby(['design', 'featset']).agg(RMSE_raw=('RMSE_raw', 'mean'), RMSE_raw_sd=('RMSE_raw', 'std'), RMSE_log=('RMSE_log', 'mean'), RMSE_log_sd=('RMSE_log', 'std'),
        R2_raw=('R2_raw', 'mean'), R2_log=('R2_log', 'mean'), Clip_raw=('Clip_raw', 'sum'), Clip_log=('Clip_log', 'sum')).round(3)
print(sm.to_string()); print(); print(base_agg[['RMSE_mean', 'RMSE_sd', 'R2_mean']].to_string())
""")
code("""
# Q1 trees, expanding fold 1: raw vs log1p (mean over 5 seeds)
t_raw = pick(q1_raw_all, design='Expanding', fold=1); t_raw = t_raw[t_raw.model != 'Ridge']
t_log = pick(q1_log, design='Expanding', fold=1); t_log = t_log[t_log.model != 'Ridge']
tc = pd.DataFrame({'RMSE_raw': t_raw.groupby(['featset', 'model'])['RMSE'].mean(), 'RMSE_log': t_log.groupby(['featset', 'model'])['RMSE'].mean(),
                   'sd_raw': t_raw.groupby(['featset', 'model'])['RMSE'].std(), 'sd_log': t_log.groupby(['featset', 'model'])['RMSE'].std()})
tc['diff'] = tc['RMSE_log'] - tc['RMSE_raw']
print(tc.round(3).to_string())
""")
code("""
# Load the saved log1p Q2 fold 1 runs made with the NARROW linear range
q2_log = load_runs(RUNS_DIR_Q2_LOG_NARROW)
q2_raw_all = load_runs(RUNS_DIR_Q2)
print(len(q2_log), 'log1p (narrow range) Q2 runs (expected 22)')
""")
code("""
# Q2 fold 1: raw vs log1p (seed mean), next to persistence
def q2tab(df, tag):
    return df[(df.design == 'Expanding') & (df.fold == 1)].groupby(['featset', 'model']).agg(Acc=('Accuracy', 'mean'), Acc_sd=('Accuracy', 'std'), F1=('F1', 'mean'),
              Prec=('Precision', 'mean'), Rec=('Recall', 'mean'), pct_pred1=('pct_pred1', 'mean')).add_suffix('_' + tag)
q2c = q2tab(q2_raw_all, 'raw').join(q2tab(q2_log, 'log'))
q2c['Acc_diff'] = q2c['Acc_log'] - q2c['Acc_raw']
q2c.round(3).to_csv(f'{RESULTS_DIR}/compare_q2_fold1_raw_vs_log1p.csv')
print(q2c.round(3).to_string()); print('persistence acc / F1:', q2_base.iloc[0][['Accuracy', 'F1']].round(3).to_dict())
""")

md("## log1p is the MAIN pipeline; widen linear search ranges to 1e-5..1e5")
code("""
# Tree runs do not use the linear ranges, so the saved log1p tree runs are valid for the main set: copy them (provenance: narrow dirs)
import shutil
def copy_tree_runs(src, dst):
    n = 0
    for f in sorted(os.listdir(src)):
        if ('_RF_' in f or '_XGB_' in f) and not os.path.exists(f'{dst}/{f}'):
            shutil.copy(f'{src}/{f}', f'{dst}/{f}'); n += 1
    return n
print('copied Q1 tree files:', copy_tree_runs(RUNS_DIR_LOG_NARROW, RUNS_DIR_LOG), '| Q2 tree files:', copy_tree_runs(RUNS_DIR_Q2_LOG_NARROW, RUNS_DIR_Q2_LOG))
""")
code("""
# Edge check: does a best value sit within 0.5 log10-units of the search range bounds?
def edge_flag(v, lo, hi, tol=0.5):
    l = np.log10(v); return bool(l < np.log10(lo) + tol or l > np.log10(hi) - tol)
""")
code("""
# Re-run Q1 Ridge (all folds, both sets) with log1p and widened alpha range
for design, setups in [('Expanding', Q1_EXP), ('Rolling', Q1_ROLL)]:
    for fold in range(1, len(setups) + 1):
        for fs in FEATSETS:
            run_q1(design, fold, fs, 'Ridge', 42, variant='log1p')
q1_main = load_runs(RUNS_DIR_LOG)
print(len(q1_main), 'main Q1 log1p runs (18 Ridge wide + 20 tree fold 1 = 38)')
""")
code("""
# Q1 Ridge: narrow vs widened range (log1p), per fold, with best alpha
nar = q1_log[q1_log.model == 'Ridge'].set_index(['design', 'fold', 'featset']); wid = q1_main[q1_main.model == 'Ridge'].set_index(['design', 'fold', 'featset'])
cw = pd.DataFrame({'RMSE_narrow': nar.RMSE, 'RMSE_wide': wid.RMSE, 'R2_narrow': nar.R2, 'R2_wide': wid.R2, 'Clip_narrow': nar.Clipped, 'Clip_wide': wid.Clipped,
                   'alpha_narrow': nar.best_params.map(lambda d: d['est__alpha']), 'alpha_wide': wid.best_params.map(lambda d: d['est__alpha'])})
cw['edge_narrow'] = cw.alpha_narrow.map(lambda v: edge_flag(v, 1e-3, 1e3)); cw['edge_wide'] = cw.alpha_wide.map(lambda v: edge_flag(v, 1e-5, 1e5))
cw.reset_index().round(4).to_csv(f'{RESULTS_DIR}/compare_q1_ridge_narrow_vs_wide.csv', index=False)
print(cw.round(4).to_string())
""")
code("""
# Q1 Ridge narrow vs wide: mean +/- SD across folds, and how many best alphas sit at an edge
cs_ = cw.groupby(['design', 'featset']).agg(RMSE_narrow=('RMSE_narrow', 'mean'), sd_narrow=('RMSE_narrow', 'std'), RMSE_wide=('RMSE_wide', 'mean'), sd_wide=('RMSE_wide', 'std'),
        R2_wide=('R2_wide', 'mean'), Clip_wide=('Clip_wide', 'sum'), edge_narrow=('edge_narrow', 'sum'), edge_wide=('edge_wide', 'sum'), n=('RMSE_wide', 'size')).round(3)
print(cs_.to_string())
print('best alpha (wide) range by set:'); print(cw.groupby('featset')['alpha_wide'].agg(['min', 'median', 'max']).round(4))
""")
code("""
# Re-run Q2 fold 1 Logit (both sets) with widened C range
for fs in FEATSETS:
    run_q2('Expanding', 1, fs, 'Logit', 42, variant='log1p')
q2_main = load_runs(RUNS_DIR_Q2_LOG)
n2 = q2_log[(q2_log.model == 'Logit') & (q2_log.design == 'Expanding') & (q2_log.fold == 1)].set_index('featset'); w2 = q2_main[(q2_main.model == 'Logit') & (q2_main.design == 'Expanding') & (q2_main.fold == 1)].set_index('featset')
lc = pd.DataFrame({'Acc_narrow': n2.Accuracy, 'Acc_wide': w2.Accuracy, 'F1_narrow': n2.F1, 'F1_wide': w2.F1, 'C_narrow': n2.best_params.map(lambda d: d['est__C']), 'C_wide': w2.best_params.map(lambda d: d['est__C']),
                   'pct_pred1_wide': w2.pct_pred1})
lc['edge_narrow'] = lc.C_narrow.map(lambda v: edge_flag(v, 1e-3, 1e3)); lc['edge_wide'] = lc.C_wide.map(lambda v: edge_flag(v, 1e-5, 1e5))
print(lc.round(4).to_string())
""")
md("### Q2 remaining folds on the main pipeline (log1p, widened linear ranges)")
code("""
# Run Q2 expanding folds 2-4 and rolling folds 1-4 (resumable; fold 1 already saved)
RUN_FOLDS_Q2 = [('Expanding', i) for i in range(1, 5)] + [('Rolling', i) for i in range(1, 5)]
t_all = time.time()
for design, fold in RUN_FOLDS_Q2:
    for fs in FEATSETS:
        for m in ['Logit', 'RF', 'XGB']:
            for seed in ([42] if m == 'Logit' else SEEDS):
                run_q2(design, fold, fs, m, seed, variant='log1p')
    print(design, fold, 'done, elapsed min:', round((time.time() - t_all) / 60, 1))
q2_main = load_runs(RUNS_DIR_Q2_LOG)
print(len(q2_main), 'main Q2 runs (expected 8 folds x 2 sets x (1 + 5 + 5) = 176)')
assert len(q2_main) == 176
""")
code("""
# Q2 per-fold results (seed mean) next to persistence
pf2 = q2_main.groupby(['design', 'fold', 'featset', 'model']).agg(n_seeds=('seed', 'size'), Acc=('Accuracy', 'mean'), Acc_seed_sd=('Accuracy', 'std'), Prec=('Precision', 'mean'),
        Rec=('Recall', 'mean'), F1=('F1', 'mean'), TN=('TN', 'mean'), FP=('FP', 'mean'), FN=('FN', 'mean'), TP=('TP', 'mean'), pct_pred1=('pct_pred1', 'mean')).reset_index()
pf2.to_csv(f'{RESULTS_DIR}/q2_per_fold_models_log1p.csv', index=False)
wide = pf2.pivot_table(index=['design', 'fold'], columns=['featset', 'model'], values='Acc').round(3)
wide[('Persistence', 'Acc')] = q2_base.set_index(['Design', 'Fold']).Accuracy.round(3).values
print(wide.to_string())
""")
code("""
# Q2 per-fold F1 and class balance
wf = pf2.pivot_table(index=['design', 'fold'], columns=['featset', 'model'], values='F1').round(3)
wf[('Persistence', 'F1')] = q2_base.set_index(['Design', 'Fold']).F1.round(3).values
wf[('Test', 'pct_class1')] = q2_base.set_index(['Design', 'Fold']).pct_class1.values
print(wf.to_string())
""")
code("""
# Q2 mean +/- SD across folds (models) and persistence
agg2 = pf2.groupby(['design', 'featset', 'model']).agg(Acc_mean=('Acc', 'mean'), Acc_sd=('Acc', 'std'), F1_mean=('F1', 'mean'), F1_sd=('F1', 'std'),
        Prec_mean=('Prec', 'mean'), Rec_mean=('Rec', 'mean'), pct_pred1=('pct_pred1', 'mean')).round(3)
agg2.to_csv(f'{RESULTS_DIR}/q2_summary_models_log1p.csv')
pb = q2_base.groupby('Design').agg(Acc_mean=('Accuracy', 'mean'), Acc_sd=('Accuracy', 'std'), F1_mean=('F1', 'mean'), F1_sd=('F1', 'std')).round(3)
print(agg2.to_string()); print(); print(pb.to_string())
""")
code("""
# Edge check on all Q2 linear runs (Logit C) and run-time summary
lg = q2_main[q2_main.model == 'Logit'].copy(); lg['C'] = lg.best_params.map(lambda d: d['est__C']); lg['edge'] = lg.C.map(lambda v: edge_flag(v, 1e-5, 1e5))
print(lg[['design', 'fold', 'featset', 'C', 'edge', 'Accuracy', 'pct_pred1']].round(4).to_string(index=False))
print('fit time min (main Q2):', round(q2_main['seconds'].sum() / 60, 1))
""")

md("## Q2 metric check (existing predictions, no re-tuning): balanced accuracy, ROC-AUC, always-predict-1 reference")
code("""
# Load saved Q2 test predictions (main pipeline) and compute extra metrics per run
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
FS_LABEL = {'A': 'A (leaky)', 'B': 'B'}
def load_preds(d):
    return pd.concat([pd.read_csv(f'{d}/{f}') for f in sorted(os.listdir(d)) if f.endswith('_preds.csv')], ignore_index=True)

def q2_run_metrics(P):
    rows = []
    for k, g in P.groupby(['design', 'fold', 'featset', 'model', 'seed']):
        y, p, pr = g['actual'], g['predicted'], g['proba']
        rows.append(dict(zip(['design', 'fold', 'featset', 'model', 'seed'], k), Acc=accuracy_score(y, p), F1=f1_score(y, p), BalAcc=balanced_accuracy_score(y, p),
                         AUC=roc_auc_score(y, pr), pct_pred1=p.mean(), pct_true1=y.mean(), always1_Acc=y.mean(), always1_F1=2 * y.mean() / (1 + y.mean())))
    return pd.DataFrame(rows)
q2_preds_main = load_preds(RUNS_DIR_Q2_LOG)
print('proba saved:', 'proba' in q2_preds_main.columns, '| prediction rows:', len(q2_preds_main))
q2_rm = q2_run_metrics(q2_preds_main)
q2_rm['Set'] = q2_rm['featset'].map(FS_LABEL)
""")
code("""
# Persistence rows (hard 0/1 prediction, so AUC = balanced accuracy) in the same format
pp = q2_base_preds.copy()
rows = []
for (d, f), g in pp.groupby(['design', 'fold']):
    y, p = g['actual'], g['predicted']
    rows.append(dict(design=d, fold=f, Set='-', model='Persistence', Acc=accuracy_score(y, p), F1=f1_score(y, p), BalAcc=balanced_accuracy_score(y, p), AUC=roc_auc_score(y, p),
                     pct_pred1=p.mean(), pct_true1=y.mean(), always1_Acc=y.mean(), always1_F1=2 * y.mean() / (1 + y.mean())))
q2_pers = pd.DataFrame(rows)
cols = ['Acc', 'F1', 'BalAcc', 'AUC', 'pct_pred1', 'pct_true1', 'always1_Acc', 'always1_F1']
q2_pf2 = pd.concat([q2_rm.groupby(['design', 'fold', 'Set', 'model'])[cols].mean().reset_index(), q2_pers], ignore_index=True)
q2_pf2.round(4).to_csv(f'{RESULTS_DIR}/q2_per_fold_extended_metrics.csv', index=False)
print('saved; rows:', len(q2_pf2))
""")
code("""
# Per fold: true class-1 share, always-predict-1 reference (acc, F1), then per model: predicted class-1 rate
ref = q2_pers.set_index(['design', 'fold'])[['pct_true1', 'always1_Acc', 'always1_F1']].round(3)
print(ref.to_string())
print(); print('Predicted class-1 rate per fold (seed mean):')
print(q2_pf2.pivot_table(index=['design', 'fold'], columns=['Set', 'model'], values='pct_pred1').round(3).to_string())
""")
code("""
# Per fold: balanced accuracy and ROC-AUC
print('Balanced accuracy:'); print(q2_pf2.pivot_table(index=['design', 'fold'], columns=['Set', 'model'], values='BalAcc').round(3).to_string())
print(); print('ROC-AUC (Persistence uses its hard 0/1 prediction):'); print(q2_pf2.pivot_table(index=['design', 'fold'], columns=['Set', 'model'], values='AUC').round(3).to_string())
""")
code("""
# Summary across folds: mean +/- SD of accuracy, F1, balanced accuracy, AUC, predicted class-1 rate
sm2 = q2_pf2.groupby(['design', 'Set', 'model'])[['Acc', 'F1', 'BalAcc', 'AUC', 'pct_pred1']].agg(['mean', 'std']).round(3)
sm2.to_csv(f'{RESULTS_DIR}/q2_summary_extended_metrics.csv')
print(sm2.to_string())
print(); print('always-predict-1 reference (mean over folds):'); print(q2_pers.groupby('design')[['always1_Acc', 'always1_F1']].mean().round(3).to_string())
""")
code("""
# Persistence confusion matrix per fold
print(q2_base[['Design', 'Fold', 'Test_years', 'n_test', 'pct_class1', 'TN', 'FP', 'FN', 'TP']].to_string(index=False))
""")
md("## Q2 Logit with very large C: convergence check (refit saved best params; no re-tuning)")
code("""
# Refit each saved Logit config on its training fold and record warnings; max_iter is 5000
import warnings
from sklearn.exceptions import ConvergenceWarning
q2_main_ = load_runs(RUNS_DIR_Q2_LOG)
rows = []
for _, r in q2_main_[q2_main_.model == 'Logit'].iterrows():
    tr, te = q2_fold(q2, *SETUP_Q2[r.design][r.fold - 1])
    pipe = make_pipe_q2('Logit', 42, log1p=True).set_params(**r.best_params)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        pipe.fit(tr[FEATSETS[r.featset]], tr['label'])
    rows.append(dict(design=r.design, fold=r.fold, Set=FS_LABEL[r.featset], C=round(r.best_params['est__C'], 3), n_iter=int(pipe.named_steps['est'].n_iter_[0]), max_iter=5000,
                     ConvergenceWarning=any(issubclass(x.category, ConvergenceWarning) for x in w), n_warnings=len(w)))
conv = pd.DataFrame(rows)
print(conv.to_string(index=False))
""")
code("""
# The three C ~ 32,147 configs: also check the inner CV fits (single process so warnings are visible)
lg_ = q2_main_[q2_main_.model == 'Logit']
big = lg_[lg_.best_params.map(lambda d: d['est__C']) > 3e4]
for _, r in big.iterrows():
    tr, te = q2_fold(q2, *SETUP_Q2[r.design][r.fold - 1])
    cvs = GroupKFold(n_splits=min(5, tr['country'].nunique()), shuffle=True, random_state=42)
    n_w = 0
    for a, b in cvs.split(tr, groups=tr['country']):
        pipe = make_pipe_q2('Logit', 42, log1p=True).set_params(**r.best_params)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); pipe.fit(tr.iloc[a][FEATSETS[r.featset]], tr.iloc[a]['label'])
        n_w += sum(issubclass(x.category, ConvergenceWarning) for x in w)
    print(r.design, r.fold, FS_LABEL[r.featset], 'C =', round(r.best_params['est__C']), '| inner-CV ConvergenceWarnings:', n_w)
""")
md("## Stage 5a: re-run Q1 trees (RF, XGB) on log1p, all folds, both sets")
code("""
# Q1 trees on the main pipeline (resumable; expanding fold 1 already saved)
t_all = time.time()
for design, setups in [('Expanding', Q1_EXP), ('Rolling', Q1_ROLL)]:
    for fold in range(1, len(setups) + 1):
        for fs in FEATSETS:
            for m in ['RF', 'XGB']:
                for seed in SEEDS:
                    run_q1(design, fold, fs, m, seed, variant='log1p')
        print(design, fold, 'done, elapsed min:', round((time.time() - t_all) / 60, 1))
q1_main = load_runs(RUNS_DIR_LOG)
print(len(q1_main), 'main Q1 runs (expected 198)')
assert len(q1_main) == 198
""")
md("## Stage 5b: evaluation tables (Step 12). Set A is leaky everywhere.")
code("""
# Assemble Q1 runs: MAIN plus labeled variants
PIPE_MAIN = 'MAIN: log1p, wide linear range'
PIPE_NARROW = 'VARIANT: log1p, narrow Ridge range'
PIPE_RAW = 'VARIANT: raw features, narrow Ridge range'
q1_all = pd.concat([q1_main.assign(pipeline=PIPE_MAIN), load_runs(RUNS_DIR_LOG_NARROW).query("model == 'Ridge'").assign(pipeline=PIPE_NARROW),
                    load_runs(RUNS_DIR).assign(pipeline=PIPE_RAW)], ignore_index=True)
q1_all['Set'] = q1_all['featset'].map(FS_LABEL)
print(q1_all.groupby('pipeline').size())
""")
code("""
# Q1 per-fold table (seed mean), all pipelines; save full
pf1 = q1_all.groupby(['pipeline', 'design', 'fold', 'Set', 'model']).agg(n_seeds=('seed', 'size'), RMSE=('RMSE', 'mean'), RMSE_seed_sd=('RMSE', 'std'), MAE=('MAE', 'mean'),
        R2=('R2', 'mean'), Clipped=('Clipped', 'sum')).reset_index()
pf1.round(4).to_csv(f'{RESULTS_DIR}/eval_q1_per_fold_all_pipelines.csv', index=False)
bl = q1_base.rename(columns={'Design': 'design', 'Fold': 'fold', 'Model': 'model'})[['design', 'fold', 'model', 'Test_years', 'n_test', 'RMSE', 'MAE', 'R2']]
bl.round(4).to_csv(f'{RESULTS_DIR}/eval_q1_per_fold_baselines.csv', index=False)
main1 = pf1[pf1.pipeline == PIPE_MAIN]
for d in ['Expanding', 'Rolling']:
    t = main1[main1.design == d].pivot_table(index='fold', columns=['Set', 'model'], values='RMSE')
    b = bl[bl.design == d].pivot_table(index='fold', columns='model', values='RMSE')
    b.columns = pd.MultiIndex.from_product([['baseline'], b.columns])
    print(f'Q1 {d}: RMSE per fold (MAIN pipeline)'); print(pd.concat([t, b], axis=1).round(2).to_string()); print()
""")
code("""
# Q1 per-fold R2 and clipping (MAIN)
for d in ['Expanding', 'Rolling']:
    t = main1[main1.design == d].pivot_table(index='fold', columns=['Set', 'model'], values='R2')
    b = bl[bl.design == d].pivot_table(index='fold', columns='model', values='R2')
    b.columns = pd.MultiIndex.from_product([['baseline'], b.columns])
    print(f'Q1 {d}: R2 per fold (MAIN)'); print(pd.concat([t, b], axis=1).round(3).to_string()); print()
print('Clipped predictions (MAIN, summed over folds and seeds):'); print(main1.groupby(['design', 'Set', 'model'])['Clipped'].sum().unstack().to_string())
""")
code("""
# Q1 mean +/- SD across folds, and SD across seeds of the across-fold mean (RF/XGB), all pipelines
agg1 = pf1.groupby(['pipeline', 'design', 'Set', 'model']).agg(RMSE_mean=('RMSE', 'mean'), RMSE_sd_folds=('RMSE', 'std'), MAE_mean=('MAE', 'mean'), MAE_sd_folds=('MAE', 'std'),
        R2_mean=('R2', 'mean'), R2_sd_folds=('R2', 'std'), Clipped=('Clipped', 'sum'))
ps = q1_all.groupby(['pipeline', 'design', 'Set', 'model', 'seed'])[['RMSE', 'MAE', 'R2']].mean().reset_index()
agg1['RMSE_sd_seeds'] = ps.groupby(['pipeline', 'design', 'Set', 'model'])['RMSE'].std()
agg1 = agg1.round(3); agg1.to_csv(f'{RESULTS_DIR}/eval_q1_summary_all_pipelines.csv')
base1 = q1_base.groupby(['Design', 'Model']).agg(RMSE_mean=('RMSE', 'mean'), RMSE_sd_folds=('RMSE', 'std'), MAE_mean=('MAE', 'mean'), R2_mean=('R2', 'mean'), R2_sd_folds=('R2', 'std')).round(3)
base1.to_csv(f'{RESULTS_DIR}/eval_q1_summary_baselines.csv')
print('MAIN pipeline:'); print(agg1.loc[PIPE_MAIN].to_string()); print(); print('Baselines:'); print(base1.to_string())
""")
code("""
# Q1 variants (labeled): Ridge narrow range, and raw-feature models
print(agg1.loc[[PIPE_NARROW, PIPE_RAW]][['RMSE_mean', 'RMSE_sd_folds', 'R2_mean', 'Clipped', 'RMSE_sd_seeds']].to_string())
""")
code("""
# Per-country and per-year Q1 errors (MAIN predictions + baselines), pooled over test folds; seed-averaged
P1 = load_preds(RUNS_DIR_LOG)
P1['Set'] = P1['featset'].map(FS_LABEL)
B1 = q1_base_preds.assign(Set='-')
P1 = pd.concat([P1, B1[P1.columns.intersection(B1.columns)]], ignore_index=True)
P1['err'] = P1['predicted'] - P1['actual']
def err_table(P, by):
    g = P.groupby(['design', 'Set', 'model', by, 'seed'])['err'].agg(MAE=lambda e: e.abs().mean(), RMSE=lambda e: np.sqrt((e ** 2).mean()), Bias='mean', n='size').reset_index()
    return g.groupby(['design', 'Set', 'model', by])[['MAE', 'RMSE', 'Bias', 'n']].mean().reset_index()
q1_country = err_table(P1, 'country'); q1_year = err_table(P1, 'year')
q1_country.round(4).to_csv(f'{RESULTS_DIR}/eval_q1_per_country.csv', index=False); q1_year.round(4).to_csv(f'{RESULTS_DIR}/eval_q1_per_year.csv', index=False)
print('per-country rows:', len(q1_country), '| countries:', q1_country['country'].nunique(), '| per-year rows:', len(q1_year))
""")
code("""
# Per-country Q1 MAE (Expanding, Set B + baseline): ten hardest countries for XGB, with the other models
t = q1_country[(q1_country.design == 'Expanding') & (q1_country.Set.isin(['B', '-'])) & (q1_country.model.isin(['Ridge', 'RF', 'XGB', 'Last known share']))]
w = t.pivot_table(index='country', columns='model', values='MAE').join(t[t.model == 'XGB'].set_index('country')['n'].rename('n_test_rows'))
print(w.sort_values('XGB', ascending=False).head(10).round(2).to_string())
print(); print('median per-country MAE:', w[['Ridge', 'RF', 'XGB', 'Last known share']].median().round(2).to_dict())
""")
code("""
# Per-year Q1 RMSE (Expanding, Set B + baseline)
t = q1_year[(q1_year.design == 'Expanding') & (q1_year.Set.isin(['B', '-'])) & (q1_year.model.isin(['Ridge', 'RF', 'XGB', 'Last known share']))]
print(t.pivot_table(index='year', columns='model', values='RMSE').round(2).to_string())
""")
code("""
# Q2 per-country and per-year accuracy (MAIN predictions + persistence), pooled over test folds; seed-averaged
P2 = load_preds(RUNS_DIR_Q2_LOG)
P2['Set'] = P2['featset'].map(FS_LABEL)
P2 = pd.concat([P2, q2_base_preds.assign(Set='-')[P2.columns.intersection(q2_base_preds.columns).tolist() + ['Set']]], ignore_index=True)
P2['correct'] = (P2['actual'] == P2['predicted']).astype(int)
def acc_table(P, by):
    g = P.groupby(['design', 'Set', 'model', by, 'seed'])['correct'].agg(Acc='mean', n='size').reset_index()
    return g.groupby(['design', 'Set', 'model', by])[['Acc', 'n']].mean().reset_index()
q2_country = acc_table(P2, 'country'); q2_year = acc_table(P2, 'year')
q2_country.round(4).to_csv(f'{RESULTS_DIR}/eval_q2_per_country.csv', index=False); q2_year.round(4).to_csv(f'{RESULTS_DIR}/eval_q2_per_year.csv', index=False)
t = q2_year[(q2_year.design == 'Expanding') & (q2_year.Set.isin(['B', '-']))]
print('Q2 per-year accuracy (Expanding, Set B + persistence), by feature year t:'); print(t.pivot_table(index='year', columns='model', values='Acc').round(3).to_string())
""")
code("""
# Q2 per-country accuracy: spread across countries and the hardest countries for persistence (Expanding)
t = q2_country[(q2_country.design == 'Expanding') & (q2_country.Set.isin(['B', '-']))]
w = t.pivot_table(index='country', columns='model', values='Acc')
print('countries:', len(w), '| per-country accuracy median / min:'); print(w.agg(['median', 'min']).round(3).to_string())
print(); print(w.sort_values('Persistence').head(8).round(2).to_string())
""")
md("## Stage 5c / Step 12b: training-window comparison (log1p main pipeline, widened ranges)")
code("""
# Window setup: fixed test blocks, window lengths in years ending right before the block (Q2: before the 5-year gap)
WIN_LENGTHS = [3, 5, 10, 15, 'all']
Q2_WIN_BLOCKS = [(2006, 2010), (2011, 2015), (2016, 2017)]
WIN_DIR = {'Q1': f'{RESULTS_DIR}/q1_window_runs', 'Q2': f'{RESULTS_DIR}/q2_window_runs'}
for d in WIN_DIR.values(): os.makedirs(d, exist_ok=True)
print('Q1 blocks:', Q1_WINDOW_BLOCKS, '| Q2 blocks:', Q2_WIN_BLOCKS)

def window_sets(q, block, L):
    te0, te1 = block
    end = te0 - 1 if q == 'Q1' else te0 - HORIZON - 1
    start = 1990 if L == 'all' else end - L + 1
    if start < 1990:
        return None
    data = q1 if q == 'Q1' else q2
    tr = data[(data['year'] >= start) & (data['year'] <= end)]
    te = data[(data['year'] >= te0) & (data['year'] <= min(te1, 2018 if q == 'Q1' else MAX_T))]
    if q == 'Q2':
        assert tr['label_year'].max() < te['year'].min()
    else:
        assert tr['year'].max() < te['year'].min()
    return tr, te, start, end

def run_window(q, block, L, fs, m, seed):
    stem = f"{WIN_DIR[q]}/{block[0]}-{block[1]}_L{L}_{fs}_{m}_s{seed}"
    if os.path.exists(stem + '.json'):
        return
    ws = window_sets(q, block, L)
    if ws is None:
        return
    tr, te, a, b = ws
    fn = fit_eval_q1 if q == 'Q1' else fit_eval_q2
    out, preds = fn(tr, te, FEATSETS[fs], m, seed, log1p=True)
    json.dump(dict(q=q, block=f'{block[0]}-{block[1]}', L=str(L), train_start=int(a), train_end=int(b), n_train=len(tr), n_test=len(te), featset=fs, model=m, seed=seed, **out), open(stem + '.json', 'w'))
""")
code("""
# Which windows exist (train years and rows) per block
rows = []
for q, blocks in [('Q1', Q1_WINDOW_BLOCKS), ('Q2', Q2_WIN_BLOCKS)]:
    for blk in blocks:
        for L in WIN_LENGTHS:
            ws = window_sets(q, blk, L)
            rows.append(dict(Q=q, block=f'{blk[0]}-{blk[1]}', L=str(L), exists=ws is not None, train_years=f'{ws[2]}-{ws[3]}' if ws else '-', n_train=len(ws[0]) if ws else 0, n_test=len(ws[1]) if ws else 0))
win_plan = pd.DataFrame(rows)
print(win_plan.to_string(index=False)); print('windows:', win_plan.exists.sum(), '| runs:', int(win_plan.exists.sum()) * 22)
""")
code("""
# Run all window comparisons (resumable)
t_all = time.time()
for q, blocks, lin in [('Q1', Q1_WINDOW_BLOCKS, 'Ridge'), ('Q2', Q2_WIN_BLOCKS, 'Logit')]:
    for blk in blocks:
        for L in WIN_LENGTHS:
            if window_sets(q, blk, L) is None:
                continue
            for fs in FEATSETS:
                for m in [lin, 'RF', 'XGB']:
                    for seed in ([42] if m == lin else SEEDS):
                        run_window(q, blk, L, fs, m, seed)
            print(q, blk, L, 'done, elapsed min:', round((time.time() - t_all) / 60, 1))
""")
code("""
# Window baselines: last known share (Q1) per block and window; persistence (Q2) per block
rows = []
for blk in Q1_WINDOW_BLOCKS:
    for L in WIN_LENGTHS:
        ws = window_sets('Q1', blk, L)
        if ws is None: continue
        tr, te = ws[0], ws[1]
        last = tr.sort_values('year').groupby('country')[TARGET].last(); pr = te['country'].map(last); nfb = int(pr.isna().sum()); pr = pr.fillna(tr[TARGET].median()).clip(0, 100)
        rows.append(dict(Q='Q1', block=f'{blk[0]}-{blk[1]}', L=str(L), Set='-', model='Last known share', fallback_rows=nfb, **reg_metrics(te[TARGET], pr)))
for blk in Q2_WIN_BLOCKS:
    te = q2[(q2.year >= blk[0]) & (q2.year <= min(blk[1], MAX_T))]
    for L in WIN_LENGTHS:
        if window_sets('Q2', blk, L) is None: continue
        rows.append(dict(Q='Q2', block=f'{blk[0]}-{blk[1]}', L=str(L), Set='-', model='Persistence', Accuracy=accuracy_score(te['label'], te['persist_pred']), F1=f1_score(te['label'], te['persist_pred'])))
win_base = pd.DataFrame(rows)
win_runs = pd.concat([load_runs(WIN_DIR['Q1']), load_runs(WIN_DIR['Q2'])], ignore_index=True)
win_runs['Set'] = win_runs['featset'].map(FS_LABEL)
print(len(win_runs), 'window runs (expected', int(win_plan.exists.sum()) * 22, ')')
""")
code("""
# Q1 window table (seed mean) by block, window length, set, model, plus baseline; save
w1 = win_runs[win_runs.q == 'Q1'].groupby(['block', 'L', 'Set', 'model']).agg(n_train=('n_train', 'first'), RMSE=('RMSE', 'mean'), MAE=('MAE', 'mean'), R2=('R2', 'mean'), Clipped=('Clipped', 'sum')).reset_index()
w1 = pd.concat([w1, win_base[win_base.Q == 'Q1'].drop(columns=['Q', 'fallback_rows'])], ignore_index=True)
w1.round(3).to_csv(f'{RESULTS_DIR}/step12b_q1_window_table.csv', index=False)
print(w1[w1.Set.isin(['B', '-'])].pivot_table(index=['block', 'L'], columns='model', values='RMSE', sort=False).round(2).to_string())
""")
code("""
# Q1 window table, Set A (leaky), RMSE
print(w1[w1.Set == 'A (leaky)'].pivot_table(index=['block', 'L'], columns='model', values='RMSE', sort=False).round(2).to_string())
""")
code("""
# Q2 window table (seed mean) by block, window length, set, model, plus persistence; save
w2 = win_runs[win_runs.q == 'Q2'].groupby(['block', 'L', 'Set', 'model']).agg(n_train=('n_train', 'first'), Accuracy=('Accuracy', 'mean'), F1=('F1', 'mean'), pct_pred1=('pct_pred1', 'mean')).reset_index()
w2 = pd.concat([w2, win_base[win_base.Q == 'Q2'].drop(columns=['Q'])], ignore_index=True)
w2.round(3).to_csv(f'{RESULTS_DIR}/step12b_q2_window_table.csv', index=False)
print('Set B + persistence, accuracy:'); print(w2[w2.Set.isin(['B', '-'])].pivot_table(index=['block', 'L'], columns='model', values='Accuracy', sort=False).round(3).to_string())
print(); print('Set A (leaky), accuracy:'); print(w2[w2.Set == 'A (leaky)'].pivot_table(index=['block', 'L'], columns='model', values='Accuracy', sort=False).round(3).to_string())
""")
code("""
# Window-length line plots, one figure per metric (Set A dashed = leaky; baseline grey)
import matplotlib.pyplot as plt
COL = {'Ridge': '#257de0', 'Logit': '#257de0', 'RF': '#f47230', 'XGB': '#00b894', 'Last known share': '#666666', 'Persistence': '#666666'}
POS = {str(L): i for i, L in enumerate(WIN_LENGTHS)}
def plot_window(df, metric, ylab, fname, title):
    blocks = sorted(df['block'].unique())
    fig, axes = plt.subplots(1, len(blocks), figsize=(12, 3.8), sharey=True)
    for ax, b in zip(axes, blocks):
        g = df[df['block'] == b]
        for (st, m), gg in g.groupby(['Set', 'model']):
            gg = gg.assign(x=gg['L'].map(POS)).sort_values('x')
            base = st == '-'
            ax.plot(gg['x'], gg[metric], color=COL[m], ls=':' if base else ('--' if st.startswith('A') else '-'), marker=None if base else 'o', ms=5, lw=2,
                    label=m if base else f'{m} ({st})')
        ax.set_xticks(list(POS.values())); ax.set_xticklabels(list(POS.keys())); ax.set_title(f'Test {b}', fontsize=10, color='#191919')
        ax.set_xlabel('Training window (years)'); ax.grid(axis='y', color='#e5e5e5', lw=0.8)
        for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
    axes[0].set_ylabel(ylab)
    h, l = axes[-1].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(title, fontsize=11, x=0.01, ha='left'); plt.tight_layout(); plt.savefig(f'figures/{fname}', dpi=150, bbox_inches='tight'); plt.show()
for metric, yl in [('RMSE', 'RMSE (share points)'), ('MAE', 'MAE (share points)'), ('R2', 'R2')]:
    plot_window(w1, metric, yl, f'step12b_q1_{metric}.png', f'Q1 {metric} by training-window length (Set A dashed = leaky)')
""")
code("""
# Q2 window plots
for metric, yl in [('Accuracy', 'Accuracy'), ('F1', 'F1')]:
    plot_window(w2, metric, yl, f'step12b_q2_{metric}.png', f'Q2 {metric} by training-window length (Set A dashed = leaky)')
""")
code("""
# Does more history help? Set B: mean over test blocks by window length (only blocks where the window exists)
a = w1[w1.Set.isin(['B', '-'])].pivot_table(index='L', columns='model', values='RMSE', aggfunc='mean').reindex([str(x) for x in WIN_LENGTHS]).round(2)
print('Q1 RMSE, Set B, mean over blocks:'); print(a.to_string())
a2 = w2[w2.Set.isin(['B', '-'])].pivot_table(index='L', columns='model', values='Accuracy', aggfunc='mean').reindex([str(x) for x in WIN_LENGTHS]).round(3)
print(); print('Q2 accuracy, Set B, mean over blocks:'); print(a2.to_string())
""")

md("## SENSITIVITY: drop test rows from countries unseen in the training window (fallback rows)")
code("""
# Flag test rows whose country has no row in the fold's training window (these use the median fallback in the Q1 baseline)
def unseen_flags():
    out = []
    for q, setups_by_design, data, fn in [('Q1', SETUP_Q1, q1, q1_fold), ('Q2', SETUP_Q2, q2, q2_fold)]:
        for design, setups in setups_by_design.items():
            for fold, st in enumerate(setups, 1):
                tr, te = fn(data, *st)
                out.append(pd.DataFrame(dict(Q=q, design=design, fold=fold, country=te['country'].values, year=te['year'].values,
                                             unseen=(~te['country'].isin(set(tr['country']))).values)))
    return pd.concat(out, ignore_index=True)
UF = unseen_flags()
drop_rows = []
for (q, d, f), g in UF.groupby(['Q', 'design', 'fold']):
    drop_rows.append(dict(Q=q, design=d, fold=f, n_test=len(g), n_dropped=int(g['unseen'].sum()), n_countries_dropped=g.loc[g['unseen'], 'country'].nunique(),
                          countries=', '.join(sorted(g.loc[g['unseen'], 'country'].unique()))))
drop_tbl = pd.DataFrame(drop_rows)
drop_tbl.to_csv(f'{RESULTS_DIR}/sensitivity_dropped_rows_per_fold.csv', index=False)
print(drop_tbl.to_string(index=False))
print('total dropped: Q1', int(drop_tbl[drop_tbl.Q == 'Q1'].n_dropped.sum()), '| Q2', int(drop_tbl[drop_tbl.Q == 'Q2'].n_dropped.sum()))
""")
code("""
# SENSITIVITY Q1: metrics with and without unseen-country rows (all models and baselines; seed-mean per fold, then mean +/- SD across folds)
def subset_metrics(P, UFq, kind):
    M = P.merge(UFq[['design', 'fold', 'country', 'year', 'unseen']], on=['design', 'fold', 'country', 'year'], how='left')
    assert M['unseen'].notna().all()
    rows = []
    for subset in ['all rows', 'seen countries only']:
        D = M if subset == 'all rows' else M[~M['unseen'].astype(bool)]
        for k, g in D.groupby(['design', 'fold', 'Set', 'model', 'seed']):
            base = dict(zip(['design', 'fold', 'Set', 'model', 'seed'], k), subset=subset, n=len(g))
            if kind == 'Q1':
                rows.append(dict(**base, **reg_metrics(g['actual'], g['predicted'])))
            else:
                rows.append(dict(**base, Acc=accuracy_score(g['actual'], g['predicted']), F1=f1_score(g['actual'], g['predicted'], zero_division=0)))
    return pd.DataFrame(rows)
S1 = subset_metrics(P1.drop(columns=['err']), UF[UF.Q == 'Q1'], 'Q1')
S1f = S1.groupby(['design', 'fold', 'Set', 'model', 'subset'])[['n', 'RMSE', 'MAE', 'R2']].mean().reset_index()
S1a = S1f.groupby(['design', 'Set', 'model', 'subset'])[['RMSE', 'MAE', 'R2']].agg(['mean', 'std']).round(3)
S1f.round(4).to_csv(f'{RESULTS_DIR}/sensitivity_q1_per_fold.csv', index=False); S1a.to_csv(f'{RESULTS_DIR}/sensitivity_q1_summary.csv')
w = S1f.pivot_table(index=['design', 'Set', 'model'], columns='subset', values='RMSE', aggfunc=['mean', 'std']).round(3)
print('SENSITIVITY Q1: RMSE across folds, mean and SD, all rows vs seen countries only'); print(w.to_string())
""")
code("""
# SENSITIVITY Q1: baselines per fold (rows dropped and RMSE with / without)
b1 = S1f[S1f.model.isin(['Last known share', 'Training mean'])].pivot_table(index=['design', 'fold', 'model'], columns='subset', values=['n', 'RMSE']).round(3)
print(b1.to_string())
""")
code("""
# SENSITIVITY Q2: accuracy and F1 with and without unseen-country rows
S2 = subset_metrics(P2.drop(columns=['correct']), UF[UF.Q == 'Q2'], 'Q2')
S2f = S2.groupby(['design', 'fold', 'Set', 'model', 'subset'])[['n', 'Acc', 'F1']].mean().reset_index()
S2f.round(4).to_csv(f'{RESULTS_DIR}/sensitivity_q2_per_fold.csv', index=False)
S2f.groupby(['design', 'Set', 'model', 'subset'])[['Acc', 'F1']].agg(['mean', 'std']).round(3).to_csv(f'{RESULTS_DIR}/sensitivity_q2_summary.csv')
w = S2f.pivot_table(index=['design', 'Set', 'model'], columns='subset', values='Acc', aggfunc=['mean', 'std']).round(3)
print('SENSITIVITY Q2: accuracy across folds, mean and SD, all rows vs seen countries only'); print(w.to_string())
print(); print(S2f[S2f.model == 'Persistence'].pivot_table(index=['design', 'fold'], columns='subset', values=['n', 'Acc']).round(3).to_string())
""")
md("## Step 13: paired tests (Wilcoxon signed-rank on per-country metrics, Holm within family)")
code("""
# Per-country metric tables come from the MAIN predictions (seed-averaged); build the families
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
def paired_test(a, b):
    d = (a - b).dropna()
    nz = d[d != 0]
    p = 1.0 if len(nz) == 0 else wilcoxon(nz).pvalue
    return len(d), len(nz), float(d.median()), p

def family(Q, design, setlabel, tab, metric, lin, base):
    t = tab[(tab.design == design)]
    ser = {m: t[(t.Set == setlabel) & (t.model == m)].set_index('country')[metric] for m in [lin, 'RF', 'XGB']}
    ser[base] = t[(t.Set == '-') & (t.model == base)].set_index('country')[metric]
    pairs = [(lin, 'RF'), (lin, 'XGB'), ('RF', 'XGB'), (lin, base), ('RF', base), ('XGB', base)]
    rows = []
    for a, b in pairs:
        n, nz, med, p = paired_test(ser[a], ser[b])
        dd = (ser[a] - ser[b]).dropna()
        lower_better = metric == 'MAE'
        better = a if ((med < 0) if lower_better else (med > 0)) else (b if med != 0 else 'tie')
        rows.append(dict(Q=Q, design=design, Set=setlabel, metric=metric, A=a, B=b, n_countries=n, n_nonzero=nz, median_diff_A_minus_B=round(med, 3), mean_diff_A_minus_B=round(float(dd.mean()), 3),
                         median_A=round(float(ser[a].median()), 3), median_B=round(float(ser[b].median()), 3), median_rows_per_country=float(t[(t.model == a)]['n'].median()), better_by_median=better, p_raw=p))
    out = pd.DataFrame(rows)
    out['p_holm'] = multipletests(out['p_raw'], method='holm')[1]
    return out
fams = []
for design in ['Expanding', 'Rolling']:
    for setlabel in ['B', 'A (leaky)']:
        fams.append(family('Q1', design, setlabel, q1_country, 'MAE', 'Ridge', 'Last known share'))
        fams.append(family('Q2', design, setlabel, q2_country, 'Acc', 'Logit', 'Persistence'))
tests = pd.concat(fams, ignore_index=True)
tests['family'] = np.where(tests['Set'] == 'B', 'PRIMARY (Set B)', 'SECONDARY (Set A, leaky)')
tests.round(5).to_csv(f'{RESULTS_DIR}/step13_paired_tests.csv', index=False)
print('tests:', len(tests), '| families:', tests.groupby(['Q', 'design', 'Set']).ngroups)
""")
code("""
# PRIMARY family: Set B. Q1 uses per-country MAE (negative difference = first model better); Q2 uses per-country accuracy (positive = first better)
pd.set_option('display.width', 250)
for q in ['Q1', 'Q2']:
    for d in ['Expanding', 'Rolling']:
        t = tests[(tests.Q == q) & (tests.design == d) & (tests.Set == 'B')]
        print(f'{q} {d} (Set B, metric {t.metric.iloc[0]}):')
        print(t[['A', 'B', 'n_countries', 'n_nonzero', 'median_diff_A_minus_B', 'mean_diff_A_minus_B', 'median_A', 'median_B', 'median_rows_per_country', 'better_by_median', 'p_raw', 'p_holm']].round(4).to_string(index=False)); print()
""")
code("""
# SECONDARY family: Set A (leaky), kept out of the headline
for q in ['Q1', 'Q2']:
    for d in ['Expanding', 'Rolling']:
        t = tests[(tests.Q == q) & (tests.design == d) & (tests.Set == 'A (leaky)')]
        print(f'{q} {d} (Set A LEAKY, metric {t.metric.iloc[0]}):')
        print(t[['A', 'B', 'n_countries', 'n_nonzero', 'median_diff_A_minus_B', 'better_by_median', 'p_raw', 'p_holm']].round(4).to_string(index=False)); print()
""")
md("## Step 14: permutation importance (fold-trained models, saved best params, raw columns through the full pipeline)")
code("""
# Correlated level features (log1p scale, training rows 1990-2018): importance can be split among them
CORR_GROUP = ['energy_per_capita', 'gdp', 'population', 'energy_per_gdp']
print(np.log1p(q1[CORR_GROUP]).corr(method='spearman').round(2).to_string())
""")
code("""
# Permutation importance: refit saved best params on each fold's training rows, permute RAW input columns of the whole pipeline (indicators move with them)
from sklearn.inspection import permutation_importance
IMP_DIR = {'Q1': f'{RESULTS_DIR}/q1_importance', 'Q2': f'{RESULTS_DIR}/q2_importance'}
for d in IMP_DIR.values(): os.makedirs(d, exist_ok=True)
def scorer_q1(est, X, y):
    return -np.sqrt(mean_squared_error(y, np.clip(est.predict(X), 0, 100)))
def scorer_q2(est, X, y):
    return accuracy_score(y, est.predict(X))

def importance_run(q, r):
    stem = f"{IMP_DIR[q]}/{r.design}_f{r.fold}_{r.featset}_{r.model}_s{r.seed}"
    if os.path.exists(stem + '_perm.csv'):
        return
    st = (SETUP_Q1 if q == 'Q1' else SETUP_Q2)[r.design][r.fold - 1]
    tr, te = q1_fold(q1, *st) if q == 'Q1' else q2_fold(q2, *st)
    feats = FEATSETS[r.featset]; ycol = TARGET if q == 'Q1' else 'label'
    pipe = (make_pipe if q == 'Q1' else make_pipe_q2)(r.model, r.seed, True).set_params(**r.best_params)
    pipe.fit(tr[feats], tr[ycol])
    pred = pipe.predict(te[feats])
    saved = r.RMSE if q == 'Q1' else r.Accuracy
    now = np.sqrt(mean_squared_error(te[ycol], np.clip(pred, 0, 100))) if q == 'Q1' else accuracy_score(te[ycol], pred)
    res = permutation_importance(pipe, te[feats], te[ycol], scoring=scorer_q1 if q == 'Q1' else scorer_q2, n_repeats=10, random_state=r.seed, n_jobs=-1)
    pd.DataFrame(dict(feature=feats, importance=res.importances_mean, importance_sd_repeats=res.importances_std, repro_abs_diff=abs(now - saved))).to_csv(stem + '_perm.csv', index=False)
    if r.model in ('Ridge', 'Logit'):
        est = pipe.named_steps['est']; names = pipe.named_steps['imp'].get_feature_names_out(feats)
        coef = est.coef_.ravel()
        pd.DataFrame(dict(feature=names, std_coef=coef)).to_csv(stem + '_coef.csv', index=False)
""")
code("""
# Run all main-pipeline runs (Q1: 198, Q2: 176); resumable
t_all = time.time()
for q, runs in [('Q1', load_runs(RUNS_DIR_LOG)), ('Q2', load_runs(RUNS_DIR_Q2_LOG))]:
    for i, (_, r) in enumerate(runs.iterrows(), 1):
        importance_run(q, r)
        if i % 40 == 0: print(q, i, 'of', len(runs), 'elapsed min:', round((time.time() - t_all) / 60, 1))
print('done, elapsed min:', round((time.time() - t_all) / 60, 1))
""")
code("""
# Load importance files; check refits reproduce the saved test metric
def load_imp(q, suffix):
    rows = []
    for f in sorted(os.listdir(IMP_DIR[q])):
        if f.endswith(suffix):
            parts = f[:-len(suffix)].split('_')
            d, fo, fs, m, sd = parts[0], int(parts[1][1:]), parts[2], parts[3], int(parts[4][1:])
            x = pd.read_csv(f'{IMP_DIR[q]}/{f}'); x['design'], x['fold'], x['featset'], x['model'], x['seed'], x['Q'] = d, fo, fs, m, sd, q
            rows.append(x)
    out = pd.concat(rows, ignore_index=True); out['Set'] = out['featset'].map(FS_LABEL); return out
IMP = pd.concat([load_imp('Q1', '_perm.csv'), load_imp('Q2', '_perm.csv')], ignore_index=True)
COEF = pd.concat([load_imp('Q1', '_coef.csv'), load_imp('Q2', '_coef.csv')], ignore_index=True)
print('importance rows:', len(IMP), '| runs:', IMP.groupby(['Q', 'design', 'fold', 'featset', 'model', 'seed']).ngroups, '(expected 198 + 176 = 374)')
print('max |refit metric - saved test metric| over all runs:', float(IMP['repro_abs_diff'].max()))
IMP.to_csv(f'{RESULTS_DIR}/step14_permutation_importance_all_runs.csv', index=False)
""")
code("""
# Aggregate: seed mean per fold, then mean +/- SD across folds; flag the correlated group
IMP['model'] = IMP['model'].replace({'Ridge': 'Ridge/Logit', 'Logit': 'Ridge/Logit'})
pf_imp = IMP.groupby(['Q', 'design', 'Set', 'model', 'fold', 'feature'])['importance'].mean().reset_index()
agg_imp = pf_imp.groupby(['Q', 'design', 'Set', 'model', 'feature'])['importance'].agg(mean='mean', sd='std', n_folds='size').reset_index()
agg_imp['rank'] = agg_imp.groupby(['Q', 'design', 'Set', 'model'])['mean'].rank(ascending=False, method='min').astype(int)
agg_imp['corr_group'] = agg_imp['feature'].isin(CORR_GROUP)
agg_imp.round(5).to_csv(f'{RESULTS_DIR}/step14_permutation_importance_summary.csv', index=False)
for q, unit in [('Q1', 'RMSE increase when permuted (share points)'), ('Q2', 'accuracy drop when permuted')]:
    for d in ['Expanding', 'Rolling']:
        t = agg_imp[(agg_imp.Q == q) & (agg_imp.design == d) & (agg_imp.Set == 'B')]
        w = t.pivot_table(index='feature', columns='model', values='mean')
        w['corr_group'] = w.index.isin(CORR_GROUP)
        print(f'{q} {d}, Set B: {unit}; mean over folds'); print(w.sort_values('XGB', ascending=False).round(4).to_string()); print()
""")
code("""
# Top 5 features per model with SD across folds (Set B primary); the correlated group is marked *
for q in ['Q1', 'Q2']:
    for d in ['Expanding', 'Rolling']:
        for m in ['Ridge/Logit', 'RF', 'XGB']:
            t = agg_imp[(agg_imp.Q == q) & (agg_imp.design == d) & (agg_imp.Set == 'B') & (agg_imp.model == m)].sort_values('rank').head(5)
            print(q, d, m + ':', '; '.join(f"{r.feature}{'*' if r.corr_group else ''} {r['mean']:.3f}+/-{r.sd:.3f}" for _, r in t.iterrows()))
""")
code("""
# Rank agreement between models: Spearman on mean importances and top-5 overlap (Set B primary, Set A leaky secondary)
from scipy.stats import spearmanr
rows = []
for (q, d, st), g in agg_imp.groupby(['Q', 'design', 'Set']):
    w = g.pivot_table(index='feature', columns='model', values='mean')
    for a, b in [('Ridge/Logit', 'RF'), ('Ridge/Logit', 'XGB'), ('RF', 'XGB')]:
        top = lambda m: set(w[m].sort_values(ascending=False).head(5).index)
        rows.append(dict(Q=q, design=d, Set=st, pair=f'{a} vs {b}', spearman=round(spearmanr(w[a], w[b])[0], 2), top5_overlap=len(top(a) & top(b))))
agree = pd.DataFrame(rows); agree.to_csv(f'{RESULTS_DIR}/step14_rank_agreement.csv', index=False)
print(agree.pivot_table(index=['Q', 'design', 'Set'], columns='pair', values=['spearman', 'top5_overlap']).to_string())
""")
code("""
# Standardized coefficients (Ridge for Q1, Logit for Q2): mean across folds, SD, and sign consistency; indicators listed separately
C = COEF.groupby(['Q', 'design', 'Set', 'fold', 'feature'])['std_coef'].mean().reset_index()
ca = C.groupby(['Q', 'design', 'Set', 'feature'])['std_coef'].agg(mean='mean', sd='std', n_pos=lambda x: int((x > 0).sum()), n_folds='size').reset_index()
ca['abs_mean'] = ca['mean'].abs(); ca['indicator'] = ca['feature'].str.startswith('missingindicator')
ca.round(4).to_csv(f'{RESULTS_DIR}/step14_standardized_coefficients.csv', index=False)
for q in ['Q1', 'Q2']:
    for d in ['Expanding', 'Rolling']:
        t = ca[(ca.Q == q) & (ca.design == d) & (ca.Set == 'B')].sort_values('abs_mean', ascending=False)
        print(f'{q} {d} Set B standardized coefficients:'); print(t[['feature', 'mean', 'sd', 'n_pos', 'n_folds']].head(8).round(3).to_string(index=False)); print()
""")
code("""
# Bar plots: permutation importance per model and design, Set B (hatched = correlated level features)
import matplotlib.pyplot as plt
MCOL = {'Ridge/Logit': '#257de0', 'RF': '#f47230', 'XGB': '#00b894'}
def plot_imp(q, d, st, fname):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=False)
    for ax, m in zip(axes, ['Ridge/Logit', 'RF', 'XGB']):
        t = agg_imp[(agg_imp.Q == q) & (agg_imp.design == d) & (agg_imp.Set == st) & (agg_imp.model == m)].sort_values('mean')
        ax.barh(t['feature'], t['mean'], xerr=t['sd'], color=MCOL[m], height=0.62, error_kw=dict(lw=1, ecolor='#666666', capsize=2),
                hatch=None)
        for bar, cg in zip(ax.patches, t['corr_group']):
            if cg: bar.set_hatch('//'); bar.set_edgecolor('white')
        ax.set_title({'Ridge/Logit': 'Ridge' if q == 'Q1' else 'Logit'}.get(m, m), fontsize=10, color='#191919'); ax.grid(axis='x', color='#e5e5e5', lw=0.8)
        ax.set_xlabel('RMSE increase' if q == 'Q1' else 'Accuracy drop')
        ax.tick_params(axis='y', labelsize=8)
        for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
    fig.suptitle(f'{q} {d}: permutation importance, mean +/- SD over folds (Set {st}; hatched = correlated level features)', fontsize=10, x=0.01, ha='left')
    plt.tight_layout(); plt.savefig(f'figures/{fname}', dpi=150, bbox_inches='tight'); plt.show()
for q in ['Q1', 'Q2']:
    for d in ['Expanding', 'Rolling']:
        plot_imp(q, d, 'B', f'step14_{q}_{d}_permutation_importance_setB.png')
""")
code("""
# Secondary: Set A (leaky) importance plots, labeled
for q in ['Q1', 'Q2']:
    for d in ['Expanding', 'Rolling']:
        plot_imp(q, d, 'A (leaky)', f'step14_{q}_{d}_permutation_importance_setA_leaky.png')
""")

md("## Step 15: robustness (Set B, expanding design only; MAIN pipeline settings)")
code("""
# Variant runner: tercile labels (Q2) and complete-case (Q1 and Q2); Set B, expanding folds, full settings, log1p
ROB_DIR = f'{RESULTS_DIR}/robustness_runs'
os.makedirs(ROB_DIR, exist_ok=True)
FEAT_BCC = [f for f in FEAT_B if f != 'nuclear_cons_change_pct']
print('complete-case feature list (Set B minus nuclear_cons_change_pct):', len(FEAT_BCC), 'features')

def rob_sets(variant, q, fold):
    st = (SETUP_Q1 if q == 'Q1' else SETUP_Q2)['Expanding'][fold - 1]
    tr, te = q1_fold(q1, *st) if q == 'Q1' else q2_fold(q2, *st)
    feats = FEAT_B
    if variant == 'tercile':
        tr = tr[tr['label_tercile'].notna()].assign(label=lambda d: d['label_tercile'].astype(int))
        te = te[te['label_tercile'].notna()].assign(label=lambda d: d['label_tercile'].astype(int))
    if variant == 'cc':
        feats = FEAT_BCC
        tr, te = tr.dropna(subset=feats), te.dropna(subset=feats)
    return tr, te, feats

def run_rob(variant, q, fold, model, seed):
    stem = f'{ROB_DIR}/{variant}_{q}_f{fold}_{model}_s{seed}'
    if os.path.exists(stem + '.json'):
        return
    tr, te, feats = rob_sets(variant, q, fold)
    out, preds = (fit_eval_q1 if q == 'Q1' else fit_eval_q2)(tr, te, feats, model, seed, log1p=True)
    preds.assign(variant=variant, q=q, fold=fold, model=model, seed=seed).to_csv(stem + '_preds.csv', index=False)
    json.dump(dict(variant=variant, q=q, fold=fold, model=model, seed=seed, n_train=len(tr), n_test=len(te), **out), open(stem + '.json', 'w'))
""")
code("""
# Fold row counts per variant: full vs tercile-labeled vs complete-case, plus strict complete-case (all 11 Set B features, and all 15 Set A features)
rows = []
for q, data, fn in [('Q1', q1, q1_fold), ('Q2', q2, q2_fold)]:
    for fold, st in enumerate((SETUP_Q1 if q == 'Q1' else SETUP_Q2)['Expanding'], 1):
        tr, te = fn(data, *st)
        r = dict(Q=q, fold=fold, train_full=len(tr), test_full=len(te), train_cc10=int(tr[FEAT_BCC].notna().all(axis=1).sum()), test_cc10=int(te[FEAT_BCC].notna().all(axis=1).sum()),
                 train_strict11=int(tr[FEAT_B].notna().all(axis=1).sum()), test_strict11=int(te[FEAT_B].notna().all(axis=1).sum()),
                 train_strictA15=int(tr[FEAT_A].notna().all(axis=1).sum()), test_strictA15=int(te[FEAT_A].notna().all(axis=1).sum()))
        if q == 'Q2':
            r.update(train_tercile=int(tr['label_tercile'].notna().sum()), test_tercile=int(te['label_tercile'].notna().sum()))
        rows.append(r)
rob_counts = pd.DataFrame(rows)
rob_counts.to_csv(f'{RESULTS_DIR}/step15_row_counts_per_fold.csv', index=False)
print(rob_counts.to_string(index=False))
for q, data in [('Q1', q1), ('Q2', q2)]:
    print(q, 'all rows:', len(data), '| complete-case on 10 features (no nuclear_cons_change_pct):', int(data[FEAT_BCC].notna().all(axis=1).sum()),
          '| strict complete-case Set B (11):', int(data[FEAT_B].notna().all(axis=1).sum()), '| strict Set A (15):', int(data[FEAT_A].notna().all(axis=1).sum()))
""")
code("""
# Run robustness variants (resumable)
t_all = time.time()
for variant, q, lin in [('tercile', 'Q2', 'Logit'), ('cc', 'Q1', 'Ridge'), ('cc', 'Q2', 'Logit')]:
    for fold in range(1, 5):
        for m in [lin, 'RF', 'XGB']:
            for seed in ([42] if m == lin else SEEDS):
                run_rob(variant, q, fold, m, seed)
        print(variant, q, 'fold', fold, 'done, elapsed min:', round((time.time() - t_all) / 60, 1))
rob_runs = load_runs(ROB_DIR)
print(len(rob_runs), 'robustness runs (expected 3 x 4 folds x 11 = 132)')
""")
md("### Step 15a: tercile labels (Q2): top third = 1, bottom third = 0, middle dropped; persistence on the same rows")
code("""
# Tercile Q2: per fold models (seed mean, from saved predictions) next to persistence and the always-1 reference on the same rows
RP = load_preds(ROB_DIR)
def pred_metrics(P, keys):
    rows = []
    for k, g in P.groupby(keys):
        y, p = g['actual'], g['predicted']
        d = dict(zip(keys, k)); d.update(Acc=accuracy_score(y, p), F1=f1_score(y, p, zero_division=0), BalAcc=balanced_accuracy_score(y, p), pct_pred1=p.mean(), pct_true1=y.mean(), n=len(g))
        if 'proba' in g and y.nunique() > 1: d['AUC'] = roc_auc_score(y, g['proba'])
        rows.append(d)
    return pd.DataFrame(rows)
tm = pred_metrics(RP[RP.variant == 'tercile'], ['fold', 'model', 'seed'])
tf = tm.groupby(['fold', 'model'])[['n', 'Acc', 'F1', 'BalAcc', 'AUC', 'pct_pred1', 'pct_true1']].mean().reset_index()
pr = []
for fold, st in enumerate(SETUP_Q2['Expanding'], 1):
    te = q2_fold(q2, *st)[1]; te = te[te['label_tercile'].notna()]; y = te['label_tercile'].astype(int); p = te['persist_pred']
    pr.append(dict(fold=fold, model='Persistence', n=len(te), Acc=accuracy_score(y, p), F1=f1_score(y, p), BalAcc=balanced_accuracy_score(y, p), AUC=roc_auc_score(y, p), pct_pred1=p.mean(), pct_true1=y.mean()))
tf = pd.concat([tf, pd.DataFrame(pr)], ignore_index=True)
tf.round(4).to_csv(f'{RESULTS_DIR}/step15_tercile_q2_per_fold.csv', index=False)
print(tf.pivot_table(index='fold', columns='model', values='Acc').round(3).to_string()); print()
print('F1:'); print(tf.pivot_table(index='fold', columns='model', values='F1').round(3).to_string()); print()
print('AUC:'); print(tf.pivot_table(index='fold', columns='model', values='AUC').round(3).to_string()); print()
print('test rows per fold, true class-1 share:'); print(tf[tf.model == 'Persistence'][['fold', 'n', 'pct_true1']].to_string(index=False))
""")
code("""
# Tercile vs binary labels (Set B, expanding): mean +/- SD across folds
bin_ = q2_pf2[(q2_pf2.design == 'Expanding') & (q2_pf2.Set.isin(['B', '-']))].rename(columns={'Acc': 'Acc', 'F1': 'F1'})
t_sum = tf.groupby('model')[['Acc', 'F1', 'BalAcc', 'AUC']].agg(['mean', 'std']).round(3)
b_sum = bin_.groupby('model')[['Acc', 'F1', 'BalAcc', 'AUC']].agg(['mean', 'std']).round(3)
print('TERCILE labels (top vs bottom third):'); print(t_sum.to_string()); print(); print('BINARY labels (main, same Set B, expanding):'); print(b_sum.to_string())
""")
md("### Step 15b: complete-case (Set B minus nuclear_cons_change_pct): rows with all 10 features present, in training and test")
code("""
# Complete-case Q1: three views on the SAME complete-case test rows (main imputation model, complete-case-trained model, baselines)
cc1 = set(zip(q1.loc[q1[FEAT_BCC].notna().all(axis=1), 'country'], q1.loc[q1[FEAT_BCC].notna().all(axis=1), 'year']))
key = lambda d: pd.Series(list(zip(d['country'], d['year'])), index=d.index).isin(cc1)
M1 = P1[(P1.design == 'Expanding') & (P1.Set.isin(['B', '-'])) & (P1.model != 'Training mean')]
M1 = M1[key(M1)].assign(view='imputation model (main, 11 features), CC test rows').drop(columns=['err'])
R1 = RP[RP.q == 'Q1'].assign(design='Expanding', Set='B CC', view='complete-case model (10 features), CC test rows')
allv = pd.concat([M1.assign(variant_label=M1.model), R1.assign(variant_label=R1.model + ' (CC-trained)')], ignore_index=True)
rows = []
for k, g in allv.groupby(['fold', 'variant_label', 'seed']):
    rows.append(dict(fold=k[0], model=k[1], seed=k[2], n=len(g), **reg_metrics(g['actual'], g['predicted'])))
cc1m = pd.DataFrame(rows).groupby(['fold', 'model'])[['n', 'RMSE', 'MAE', 'R2']].mean().reset_index()
cc1m.round(4).to_csv(f'{RESULTS_DIR}/step15_complete_case_q1_per_fold.csv', index=False)
print(cc1m.pivot_table(index='fold', columns='model', values='RMSE').round(2).to_string()); print()
print('test rows per fold (complete-case):', cc1m.groupby('fold')['n'].first().to_dict())
print(cc1m.groupby('model')[['RMSE', 'MAE', 'R2']].agg(['mean', 'std']).round(3).to_string())
""")
code("""
# Complete-case Q2: same three views on the complete-case test rows
cc2 = set(zip(q2.loc[q2[FEAT_BCC].notna().all(axis=1), 'country'], q2.loc[q2[FEAT_BCC].notna().all(axis=1), 'year']))
key2 = lambda d: pd.Series(list(zip(d['country'], d['year'])), index=d.index).isin(cc2)
M2 = P2[(P2.design == 'Expanding') & (P2.Set.isin(['B', '-']))]
M2 = M2[key2(M2)].assign(variant_label=lambda d: d['model'])
R2 = RP[(RP.q == 'Q2') & (RP.variant == 'cc')].assign(variant_label=lambda d: d['model'] + ' (CC-trained)')
allv2 = pd.concat([M2[['fold', 'seed', 'actual', 'predicted', 'variant_label', 'country', 'year']], R2[['fold', 'seed', 'actual', 'predicted', 'variant_label', 'country', 'year']]], ignore_index=True)
rows = []
for k, g in allv2.groupby(['fold', 'variant_label', 'seed']):
    rows.append(dict(fold=k[0], model=k[1], seed=k[2], n=len(g), Acc=accuracy_score(g['actual'], g['predicted']), F1=f1_score(g['actual'], g['predicted'], zero_division=0)))
cc2m = pd.DataFrame(rows).groupby(['fold', 'model'])[['n', 'Acc', 'F1']].mean().reset_index()
cc2m.round(4).to_csv(f'{RESULTS_DIR}/step15_complete_case_q2_per_fold.csv', index=False)
print(cc2m.pivot_table(index='fold', columns='model', values='Acc').round(3).to_string()); print()
print('test rows per fold (complete-case):', cc2m.groupby('fold')['n'].first().round(0).to_dict())
print(cc2m.groupby('model')[['Acc', 'F1']].agg(['mean', 'std']).round(3).to_string())
""")
md("### Step 15c: seed variation (no re-run): SD across seeds of the across-fold mean")
code("""
# Q1: per seed, mean RMSE and R2 across folds; then SD across the 5 seeds (Ridge/Logit deterministic)
s1 = q1_all[q1_all.pipeline == PIPE_MAIN].groupby(['design', 'Set', 'model', 'seed'])[['RMSE', 'R2']].mean().reset_index()
seed1 = s1.groupby(['design', 'Set', 'model']).agg(RMSE_mean=('RMSE', 'mean'), RMSE_sd_seeds=('RMSE', 'std'), R2_mean=('R2', 'mean'), R2_sd_seeds=('R2', 'std'), n_seeds=('seed', 'size')).round(3)
s2 = q2_rm.groupby(['design', 'Set', 'model', 'seed'])[['Acc', 'F1', 'AUC']].mean().reset_index()
seed2 = s2.groupby(['design', 'Set', 'model']).agg(Acc_mean=('Acc', 'mean'), Acc_sd_seeds=('Acc', 'std'), F1_mean=('F1', 'mean'), F1_sd_seeds=('F1', 'std'), AUC_mean=('AUC', 'mean'), AUC_sd_seeds=('AUC', 'std'), n_seeds=('seed', 'size')).round(3)
seed1.to_csv(f'{RESULTS_DIR}/step15_seed_variation_q1.csv'); seed2.to_csv(f'{RESULTS_DIR}/step15_seed_variation_q2.csv')
print('Q1:'); print(seed1.to_string()); print(); print('Q2:'); print(seed2.to_string())
""")
md("### Step 15d: Set A (leaky) vs Set B summary from existing MAIN results")
code("""
# Q1: RMSE and R2, mean +/- SD across folds, A (leaky) vs B
m1 = agg1.loc[PIPE_MAIN].reset_index()
a1 = m1.pivot_table(index=['design', 'model'], columns='Set', values=['RMSE_mean', 'RMSE_sd_folds', 'R2_mean']).round(3)
a1[('RMSE_mean', 'B - A')] = (a1[('RMSE_mean', 'B')] - a1[('RMSE_mean', 'A (leaky)')]).round(3)
a1.to_csv(f'{RESULTS_DIR}/step15_setA_vs_setB_q1.csv'); print(a1.to_string())
print('baselines (RMSE mean +/- SD across folds):'); print(base1[['RMSE_mean', 'RMSE_sd_folds', 'R2_mean']].to_string())
""")
code("""
# Q2: accuracy, F1, AUC across folds, A (leaky) vs B
m2 = q2_pf2[q2_pf2.model != 'Persistence'].groupby(['design', 'Set', 'model'])[['Acc', 'F1', 'AUC']].mean().reset_index()
a2 = m2.pivot_table(index=['design', 'model'], columns='Set', values=['Acc', 'F1', 'AUC']).round(3)
a2[('Acc', 'B - A')] = (a2[('Acc', 'B')] - a2[('Acc', 'A (leaky)')]).round(3)
a2.to_csv(f'{RESULTS_DIR}/step15_setA_vs_setB_q2.csv'); print(a2.to_string())
print('persistence (acc mean):', q2_pers.groupby('design')['Acc'].mean().round(3).to_dict())
""")
md("## Step 16: TabPFN (SUPPLEMENTARY, outside class methods; pretrained, not tuned on this project's data)")
code("""
# Check that TabPFN and its pretrained weights are available (gated Hugging Face model: needs network access to huggingface.co, accepted terms and a token)
TABPFN_OK, TABPFN_MSG = False, ''
try:
    from tabpfn import TabPFNRegressor
    _m = TabPFNRegressor(device='cpu'); _m.fit(np.random.rand(40, 3), np.random.rand(40)); _m.predict(np.random.rand(3, 3))
    TABPFN_OK = True
except Exception as e:
    TABPFN_MSG = f'{type(e).__name__}: {str(e)[:400]}'
print('TabPFN available:', TABPFN_OK)
if not TABPFN_OK:
    print('BLOCKED, TabPFN step skipped (no results mocked):', TABPFN_MSG)
open(f'{RESULTS_DIR}/step16_tabpfn_status.txt', 'w').write(f'available={TABPFN_OK}\\n{TABPFN_MSG}\\n')
""")
md("## Step 17: residuals by test year (signed = predicted - actual)")
code("""
# Q1 per test year: signed mean residual (bias), RMSE and MAE (seed-averaged); Set B primary, Set A leaky secondary
yy = q1_year[q1_year.model.isin(['Ridge', 'RF', 'XGB', 'Last known share'])]
for d in ['Expanding', 'Rolling']:
    t = yy[(yy.design == d) & (yy.Set.isin(['B', '-']))]
    print(f'Q1 {d}, Set B: signed mean residual by test year (positive = over-prediction)'); print(t.pivot_table(index='year', columns='model', values='Bias').round(2).to_string()); print()
""")
code("""
# Q1: signed bias and RMSE by year, mark only 2008-09 (Q1 test years end at 2018)
import matplotlib.pyplot as plt
def plot_resid_q1(setlabel, fname, title):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6), sharex='col')
    for j, d in enumerate(['Expanding', 'Rolling']):
        for i, (metric, yl) in enumerate([('Bias', 'Signed mean residual (pred - actual)'), ('RMSE', 'RMSE')]):
            ax = axes[i][j]
            for m in ['Ridge', 'RF', 'XGB']:
                t = yy[(yy.design == d) & (yy.Set == setlabel) & (yy.model == m)].sort_values('year')
                ax.plot(t['year'], t[metric], color=COL[m], marker='o', ms=4, lw=2, label=m)
            t = yy[(yy.design == d) & (yy.model == 'Last known share')].sort_values('year')
            ax.plot(t['year'], t[metric], color='#666666', ls=':', lw=2, label='Last known share')
            ax.axvspan(2007.5, 2009.5, color='#f2a600', alpha=0.18)
            if metric == 'Bias': ax.axhline(0, color='#999999', lw=1)
            ax.grid(axis='y', color='#e5e5e5', lw=0.8); ax.set_ylabel(yl if j == 0 else '')
            for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
            if i == 0: ax.set_title(f'{d} (shaded = 2008-09)', fontsize=10)
    axes[0][0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle(title, fontsize=11, x=0.01, ha='left'); plt.tight_layout(); plt.savefig(f'figures/{fname}', dpi=150, bbox_inches='tight'); plt.show()
plot_resid_q1('B', 'step17_q1_residuals_by_year_setB.png', 'Q1 residuals by test year, Set B')
plot_resid_q1('A (leaky)', 'step17_q1_residuals_by_year_setA_leaky.png', 'Q1 residuals by test year, Set A (LEAKY, secondary)')
""")
code("""
# Q2 per year: signed residual = mean(predicted class - actual class) = predicted class-1 rate minus true class-1 rate; error rate. Feature year t and target year t+5; seed-averaged
P2r = P2.copy(); P2r['resid'] = P2r['predicted'] - P2r['actual']; P2r['wrong'] = (P2r['predicted'] != P2r['actual']).astype(int)
def q2_res_table(by):
    g = P2r.groupby(['design', 'Set', 'model', by, 'seed']).agg(Bias=('resid', 'mean'), ErrRate=('wrong', 'mean'), n=('wrong', 'size')).reset_index()
    return g.groupby(['design', 'Set', 'model', by])[['Bias', 'ErrRate', 'n']].mean().reset_index()
q2_res_t5, q2_res_t = q2_res_table('label_year'), q2_res_table('year')
q2_res_t5.round(4).to_csv(f'{RESULTS_DIR}/step17_q2_residuals_by_target_year.csv', index=False); q2_res_t.round(4).to_csv(f'{RESULTS_DIR}/step17_q2_residuals_by_feature_year.csv', index=False)
for d in ['Expanding']:
    t = q2_res_t5[(q2_res_t5.design == d) & (q2_res_t5.Set.isin(['B', '-']))]
    print(f'Q2 {d}, Set B, by TARGET year t+5: signed bias (predicted - true class-1 rate)'); print(t.pivot_table(index='label_year', columns='model', values='Bias').round(2).to_string()); print()
    print('error rate:'); print(t.pivot_table(index='label_year', columns='model', values='ErrRate').round(2).to_string())
""")
code("""
# Q2 plots: target-year axis (marks 2008-09, 2020, 2022) and feature-year axis (2008-09 feature years; dotted = feature years whose targets are 2008-09, 2020, 2022)
def plot_resid_q2(d, setlabel, fname, title):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6))
    for j, (tab, xcol, xl) in enumerate([(q2_res_t5, 'label_year', 'Target year (t+5)'), (q2_res_t, 'year', 'Feature year t')]):
        for i, (metric, yl) in enumerate([('Bias', 'Signed bias (pred - true class-1 rate)'), ('ErrRate', 'Error rate')]):
            ax = axes[i][j]
            for m in ['Logit', 'RF', 'XGB']:
                t = tab[(tab.design == d) & (tab.Set == setlabel) & (tab.model == m)].sort_values(xcol)
                ax.plot(t[xcol], t[metric], color=COL[m], marker='o', ms=4, lw=2, label=m)
            t = tab[(tab.design == d) & (tab.model == 'Persistence')].sort_values(xcol)
            ax.plot(t[xcol], t[metric], color='#666666', ls=':', lw=2, label='Persistence')
            if j == 0:
                ax.axvspan(2007.5, 2009.5, color='#f2a600', alpha=0.18); ax.axvline(2020, color='#ec4647', lw=1, ls='--'); ax.axvline(2022, color='#ec4647', lw=1, ls='--')
            else:
                ax.axvspan(2007.5, 2009.5, color='#f2a600', alpha=0.18)
                ax.axvspan(2002.5, 2004.5, color='#f2a600', alpha=0.08); ax.axvline(2015, color='#ec4647', lw=1, ls=':'); ax.axvline(2017, color='#ec4647', lw=1, ls=':')
            if metric == 'Bias': ax.axhline(0, color='#999999', lw=1)
            ax.grid(axis='y', color='#e5e5e5', lw=0.8); ax.set_xlabel(xl); ax.set_ylabel(yl if j == 0 else '')
            for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
    axes[0][0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle(title + '  [left: target year, shaded 2008-09, dashed 2020 and 2022; right: feature year, shaded 2008-09, light 2003-04 = targets 2008-09, dotted 2015 and 2017 = targets 2020 and 2022]', fontsize=9, x=0.01, ha='left')
    plt.tight_layout(); plt.savefig(f'figures/{fname}', dpi=150, bbox_inches='tight'); plt.show()
for d in ['Expanding', 'Rolling']:
    plot_resid_q2(d, 'B', f'step17_q2_{d}_residuals_setB.png', f'Q2 {d}, Set B')
plot_resid_q2('Expanding', 'A (leaky)', 'step17_q2_Expanding_residuals_setA_leaky.png', 'Q2 Expanding, Set A (LEAKY, secondary)')
""")
md("### Step 17b: direct test of the tree extrapolation hypothesis (Q1)")
code("""
# Per test row: is the true share above the fold's training max, or any of the 4 level features outside its training min/max?
LEVEL = ['energy_per_capita', 'gdp', 'population', 'energy_per_gdp']
ex = []
for design in ['Expanding', 'Rolling']:
    for fold, st in enumerate(SETUP_Q1[design], 1):
        tr, te = q1_fold(q1, *st)
        mx = tr[TARGET].max(); lo, hi = tr[LEVEL].min(), tr[LEVEL].max()
        out_cols = ((te[LEVEL] < lo) | (te[LEVEL] > hi))
        ex.append(pd.DataFrame(dict(design=design, fold=fold, country=te['country'].values, year=te['year'].values, actual=te[TARGET].values, train_max=mx,
                                    share_above_max=(te[TARGET] > mx).values, feat_outside=out_cols.any(axis=1).values, n_feat_outside=out_cols.sum(axis=1).values)))
EX = pd.concat(ex, ignore_index=True)
EX['high_share_inside'] = (EX['actual'] >= 0.75 * EX['train_max']) & ~EX['share_above_max']
def grp(r):
    if r.share_above_max: return '1. true share above training max'
    if r.feat_outside: return '2. level feature outside training range (share inside)'
    if r.high_share_inside: return '3. CONTROL: high true share (>= 75% of train max), all inside range'
    return '4. inside range'
EX['group'] = EX.apply(grp, axis=1)
print(EX.groupby(['design', 'group']).agg(rows=('actual', 'size'), countries=('country', 'nunique'), mean_true_share=('actual', 'mean')).round(1).to_string())
print(); print(EX.groupby(['design', 'fold']).agg(train_max=('train_max', 'first'), test_max=('actual', 'max'), n_above_max=('share_above_max', 'sum'), n_feat_outside=('feat_outside', 'sum'), n=('actual', 'size')).round(1).to_string())
""")
code("""
# Signed residual (pred - actual, seed-averaged predictions) by group, trees on Set B (primary) and Ridge/trees on Set A (LEAKY, labeled)
PS = P1[P1.model.isin(['Ridge', 'RF', 'XGB'])].groupby(['design', 'fold', 'Set', 'model', 'country', 'year'], as_index=False).agg(pred=('predicted', 'mean'), actual_=('actual', 'first'))
PS = PS.merge(EX[['design', 'fold', 'country', 'year', 'group', 'share_above_max', 'feat_outside', 'train_max']], on=['design', 'fold', 'country', 'year'])
PS['resid'] = PS['pred'] - PS['actual_']
def resid_summary(d):
    return d.groupby(['design', 'Set', 'model', 'group'])['resid'].agg(n='size', mean='mean', median='median', se=lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan, share_negative=lambda x: (x < 0).mean()).round(2)
rs = resid_summary(PS); rs.to_csv(f'{RESULTS_DIR}/step17_extrapolation_residuals_by_group.csv')
print('Set B (trees primary; Ridge B is near-constant):'); print(rs.loc[(slice(None), 'B', ['RF', 'XGB', 'Ridge']), :].to_string())
""")
code("""
# Set A (LEAKY) comparison, labeled
print('Set A (LEAKY): Ridge vs trees'); print(rs.loc[(slice(None), 'A (leaky)', ['Ridge', 'RF', 'XGB']), :].to_string())
""")
code("""
# Do tree predictions top out near the training max? Max prediction per fold vs training max share and the test max
mp = PS.groupby(['design', 'fold', 'Set', 'model']).agg(max_pred=('pred', 'max'), train_max=('train_max', 'first'), test_max_true=('actual_', 'max')).round(1).reset_index()
mp['pred_minus_train_max'] = (mp['max_pred'] - mp['train_max']).round(1)
mp.to_csv(f'{RESULTS_DIR}/step17_max_prediction_vs_train_max.csv', index=False)
print(mp[(mp.Set == 'B')].pivot_table(index=['design', 'fold'], columns='model', values='max_pred').join(mp[(mp.Set == 'B') & (mp.model == 'RF')].set_index(['design', 'fold'])[['train_max', 'test_max_true']]).to_string())
""")
code("""
# Binned signed residual by true share (Set B trees, pooled over folds): regression-to-the-mean shows up inside the range too
bins = [0, 2, 5, 10, 20, 40, 60, 100]
PS['share_bin'] = pd.cut(PS['actual_'], bins, right=False)
bt = PS[(PS.Set == 'B') & PS.model.isin(['RF', 'XGB'])].groupby(['design', 'model', 'share_bin'], observed=True)['resid'].agg(n='size', mean='mean').round(1).unstack('model')
print(bt.to_string())
""")
code("""
# Plot: signed residual vs true share (Set B trees expanding; Set A Ridge leaky for comparison); points outside the training range highlighted
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
for ax, (stl, m, ttl) in zip(axes, [('B', 'RF', 'RF (Set B)'), ('B', 'XGB', 'XGB (Set B)'), ('A (leaky)', 'Ridge', 'Ridge (Set A, LEAKY)')]):
    t = PS[(PS.design == 'Expanding') & (PS.Set == stl) & (PS.model == m)]
    ins = t[~t.share_above_max & ~t.feat_outside]; fo = t[t.feat_outside & ~t.share_above_max]; so = t[t.share_above_max]
    ax.scatter(ins['actual_'], ins['resid'], s=10, color='#9c9c9c', alpha=0.6, label='inside range')
    ax.scatter(fo['actual_'], fo['resid'], s=22, color='#f47230', label='level feature outside range')
    ax.scatter(so['actual_'], so['resid'], s=50, color='#ec4647', marker='D', label='true share above train max')
    ax.axhline(0, color='#666666', lw=1); ax.set_title(ttl, fontsize=10); ax.set_xlabel('True renewables share'); ax.grid(color='#e5e5e5', lw=0.8)
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
axes[0].set_ylabel('Signed residual (pred - actual)'); axes[0].legend(frameon=False, fontsize=8)
fig.suptitle('Q1 Expanding: signed residual vs true share', fontsize=11, x=0.01, ha='left'); plt.tight_layout(); plt.savefig('figures/step17_extrapolation_residual_vs_share.png', dpi=150, bbox_inches='tight'); plt.show()
""")

nb['cells'] = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, '/home/user/mereu-cme-796-final-project/notebooks/CME796_Final_Project.ipynb')
