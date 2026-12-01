# Talk material, no fitting: (1) input-vs-target correlations, (2) hyperparameter summary for the slides. Reads the project data and the saved MAIN runs.
import sys, os, json, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts'); from step16_prep import prep
g = globals(); prep(g)
from scipy.stats import pearsonr, spearmanr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
R = RESULTS_DIR
# ---------------- 1. correlations: each input vs the Q1 target and the Q2 label (pooled modelling rows, log1p on level features, pairwise complete)
def tf(df): 
    d = df.copy()
    for c in LOG_COLS:
        if c in d.columns: d[c] = np.log1p(d[c])
    return d
rows = []
for tname, df, ycol in [('Q1: renewables_share_energy (same year)', q1, TARGET), ('Q2: label (share at t+5 above that year\'s median)', q2, 'label')]:
    X = tf(df)
    for f in FEAT_A:
        m = X[f].notna() & df[ycol].notna(); x, y = X.loc[m, f], df.loc[m, ycol]
        pr, pp = pearsonr(x, y); sr, sp = spearmanr(x, y)
        rows.append(dict(target=tname, feature=f, feature_set='B' if f in FEAT_B else 'A only (LEAKY)', transform='log1p' if f in LOG_COLS else 'none', n_rows=len(df), n_pairs=int(m.sum()),
                         share_non_missing=round(m.mean(), 3), pearson_r=pr, pearson_p=pp, spearman_rho=sr, spearman_p=sp))
cor = pd.DataFrame(rows); cor.round(4).to_csv(f'{R}/correlation_inputs_vs_targets.csv', index=False)
t1, t2 = cor.target.unique()
print('Correlation table saved: results/correlation_inputs_vs_targets.csv |', len(cor), 'rows')
wide = cor.pivot_table(index=['feature', 'feature_set'], columns='target', values=['spearman_rho', 'pearson_r']).round(3)
print(cor[cor.target == t1].sort_values('spearman_rho', key=abs, ascending=False)[['feature', 'feature_set', 'n_pairs', 'pearson_r', 'spearman_rho']].round(3).to_string(index=False))
print(cor[cor.target == t2].sort_values('spearman_rho', key=abs, ascending=False)[['feature', 'feature_set', 'n_pairs', 'pearson_r', 'spearman_rho']].round(3).to_string(index=False))
# figure: Spearman rho as bars, Pearson r as dots; Set B on top ordered by |rho| for Q1, Set A-only (leaky) below, hatched grey
INK, MUTED, POS, NEG, LEAK = '#222222', '#6b6b6b', '#257de0', '#f47230', '#9a9a9a'
b1 = cor[(cor.target == t1) & (cor.feature_set == 'B')].sort_values('spearman_rho', key=abs, ascending=False)
order_B = list(b1.feature); order_L = list(cor[(cor.target == t1) & (cor.feature_set != 'B')].sort_values('spearman_rho', key=abs, ascending=False).feature)
ypos = {f: i for i, f in enumerate(order_B)}; ypos.update({f: len(order_B) + 1 + i for i, f in enumerate(order_L)})
lim = float(np.ceil(cor[['pearson_r', 'spearman_rho']].abs().max().max() * 10) / 10) + 0.04
fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4), sharey=True)
for ax, (tname, ttl) in zip(axes, [(t1, 'Q1 target: renewables share of energy (same year)'), (t2, 'Q2 label: share 5 years ahead above that year\'s median')]):
    d = cor[cor.target == tname].set_index('feature')
    for f, y in ypos.items():
        r = d.loc[f]; leaky = r.feature_set != 'B'
        ax.barh(y, r.spearman_rho, height=0.55, color=LEAK if leaky else (POS if r.spearman_rho >= 0 else NEG), hatch='///' if leaky else None, edgecolor='white' if not leaky else '#6b6b6b', linewidth=0.6, zorder=2)
        ax.scatter(r.pearson_r, y, s=42, color=INK, edgecolor='white', linewidth=1.2, zorder=4)
        if abs(r.spearman_rho) >= 0.1: ax.text(min(r.spearman_rho, r.pearson_r) - 0.015, y, f'{r.spearman_rho:+.2f}', ha='right', va='center', fontsize=8.5, color=INK)
    ax.axvline(0, color='#999999', lw=1, zorder=1); ax.set_xlim(-lim, lim); ax.grid(axis='x', color='#e5e5e5', lw=0.8, zorder=0); ax.set_axisbelow(True)
    ax.axhline(len(order_B) + 0.5, color='#cccccc', lw=1, ls='--')
    ax.set_title(ttl, fontsize=11, loc='left', color=INK); ax.set_xlabel('correlation (Spearman bars, Pearson dots)', fontsize=9, color=MUTED)
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
axes[0].set_yticks(list(ypos.values())); axes[0].set_yticklabels([f if f in order_B else f'{f}  (Set A only, LEAKY)' for f in ypos], fontsize=9); axes[0].invert_yaxis()
handles = [Patch(color=POS, label='Spearman, positive'), Patch(color=NEG, label='Spearman, negative'), Line2D([], [], marker='o', ls='', color=INK, markeredgecolor='white', markersize=7, label='Pearson'), Patch(facecolor=LEAK, hatch='///', edgecolor='#6b6b6b', label='Set A only (leaky)')]
axes[0].legend(handles=handles, frameon=False, fontsize=8.5, loc='upper right')
mxB = cor[cor.feature_set == 'B'].spearman_rho.abs().max(); mxA = cor[cor.feature_set != 'B'].spearman_rho.abs().max()
fig.suptitle(f'Inputs vs targets: every single-feature correlation is weak (Set B: |Spearman| at most {mxB:.2f})', fontsize=13, x=0.01, ha='left', color=INK)
nm = cor[cor.feature == 'nuclear_cons_change_pct'].share_non_missing.mean()
fig.text(0.01, 0.005, f'Pooled modelling rows: Q1 1990-2018 (n={len(q1):,}), Q2 feature years 1990-2017 (n={len(q2):,}); log1p on level features; pairwise-complete rows (nuclear_cons_change_pct is {nm:.0%} non-missing). Set A is leaky through combinations of features (|Spearman| at most {mxA:.2f} alone), so the leak does not show here.', fontsize=8, color=MUTED)
plt.tight_layout(rect=(0, 0.03, 1, 0.96)); plt.savefig('figures/correlation_inputs_vs_targets.png', dpi=200, bbox_inches='tight'); plt.close()
print('Figure saved: figures/correlation_inputs_vs_targets.png')
# ---------------- 2. hyperparameter summary (Set B, expanding, MAIN pipeline)
def fmt_space(v):
    if isinstance(v, list): return '{' + ', '.join(str(x) for x in v) + '}'
    n, a = v.dist.name, v.args
    if n == 'loguniform': return f'log-uniform {a[0]:g} to {a[1]:g}'
    if n == 'uniform': return f'uniform {a[0]:g} to {a[0] + a[1]:g}'
    if n == 'randint': return f'integers {a[0]} to {a[1] - 1}'
    return str(v)
def load(d): return [json.load(open(f'{R}/{d}/{f}')) for f in sorted(os.listdir(f'{R}/{d}')) if f.endswith('.json')]
MEDIAN_KINDS = {'alpha', 'C', 'learning_rate', 'subsample', 'colsample_bytree', 'XGB:n_estimators'}
def show(v, name):
    if v is None or (isinstance(v, float) and np.isnan(v)): return 'None (unlimited)'
    if isinstance(v, float) and name != 'max_features': return f'{v:.4g}'
    return str(v)
out = []
for Q, d, spaces, models, score in [('Q1', 'q1_runs_log1p', SPACES, ['Ridge', 'RF', 'XGB'], 'RMSE'), ('Q2', 'q2_runs_log1p', SPACES_Q2, ['Logit', 'RF', 'XGB'], 'F1')]:
    runs = [r for r in load(d) if r['featset'] == 'B' and r['design'] == 'Expanding']
    last = max(r['fold'] for r in runs)
    for m in models:
        mr = [r for r in runs if r['model'] == m]; lr = [r for r in mr if r['fold'] == last]
        for key, space in spaces[m].items():
            hp = key.replace('est__', ''); kind = 'median' if (hp in MEDIAN_KINDS or f'{m}:{hp}' in MEDIAN_KINDS) else 'most common'
            allv = [r['best_params'][key] for r in mr]; lv = [r['best_params'][key] for r in lr]; s42 = [r['best_params'][key] for r in lr if r['seed'] == 42][0]
            if kind == 'median':
                lastall = 'single run' if len(lv) == 1 else f'median {np.median(lv):.4g} (range {min(lv):.4g} to {max(lv):.4g})'; typical = f'{np.median(allv):.4g}'
            else:
                from collections import Counter
                cl, ca = Counter(map(lambda v: show(v, hp), lv)), Counter(map(lambda v: show(v, hp), allv))
                lastall = 'single run' if len(lv) == 1 else '; '.join(f'{k} x{n}' for k, n in cl.most_common()); k, n = ca.most_common(1)[0]; typical = f'{k} ({n} of {len(allv)} runs)'
            out.append(dict(question=Q, model=m, hyperparameter=hp, search_space=fmt_space(space), last_expanding_fold=last, chosen_last_fold_seed42=show(s42, hp), chosen_last_fold_all_seeds=lastall,
                            typical_across_folds=typical, typical_basis=kind, n_runs=len(allv), tuning=f'{N_ITER} random draws; 5-fold country-grouped CV in the training window; score {score}'))
tun = pd.DataFrame(out); tun.to_csv(f'{R}/tuning_summary_for_slides.csv', index=False)
print('\nTuning table saved: results/tuning_summary_for_slides.csv |', len(tun), 'rows')
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
print(tun[['question', 'model', 'hyperparameter', 'search_space', 'chosen_last_fold_seed42', 'chosen_last_fold_all_seeds', 'typical_across_folds', 'typical_basis']].to_string(index=False))
