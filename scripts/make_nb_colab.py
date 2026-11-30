# Generates notebooks/CME796_Final_Project_Colab.ipynb from the (read-only) original notebook: same cells in the same order,
# with Colab setup cells on top, paths relative to one BASE_DIR, a RUN_FITS switch (default: cached results, no fitting),
# TabPFN token handling, and Stage 7 cells at the end. The original notebook and scripts/make_nb_stage1.py are never written.
import copy, re
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell as code, new_markdown_cell as md
ROOT = Path(__file__).resolve().parent.parent
SRC, DST = ROOT / 'notebooks' / 'CME796_Final_Project.ipynb', ROOT / 'notebooks' / 'CME796_Final_Project_Colab.ipynb'
orig = nbformat.read(SRC, as_version=4)
def strip(s): return s.strip('\n')

HOWTO = md(strip("""
# CME 796 Final Project: Google Colab version
Same analysis, cells and order as `CME796_Final_Project.ipynb` (steps 1-17, the MAIN / VARIANT / SENSITIVITY / SUPPLEMENTARY / leaky labels, and Stage 7). Two changes: setup cells at the top, and a `RUN_FITS` switch.

**How to run**
1. **Config cell (first code cell).** Set `SETUP_MODE`: `'clone'` (git clone the repo into `BASE_DIR`; for a private repo add a Colab Secret `GITHUB_TOKEN` with read access, then switch on *Notebook access* for it) or `'drive'` (the project folder is already in Google Drive; set `BASE_DIR` to it) or `'existing'` (folder already there, e.g. a local run). `BASE_DIR` is the only path in the notebook; `data/`, `results/`, `figures/` and `scripts/` are all relative to it.
2. **Secrets (optional).** `TABPFN_TOKEN` (Colab Secrets, or an environment variable) is only needed when `RUN_FITS = True` for the TabPFN step. It is never printed. Without it the TabPFN fit cells are skipped with a message; the cached TabPFN results are still shown.
3. **`RUN_FITS = False` (default).** Cache mode: loads the saved files in `results/` and rebuilds every table, figure and the Excel workbook with **no model fitting**. If a cached run is missing, the notebook stops with a clear message instead of fitting.
4. **`RUN_FITS = True`.** Fits any run whose cached file is missing (resumable: every run is saved as soon as it finishes, so you can continue after a disconnect). The full set of fits took about 4-5 hours of fit time on a 4-CPU machine; **free Colab has 2 CPUs and session limits (roughly 12 h, shorter when idle), so expect it to be slower and to need several sessions.** To force a complete re-fit, move the run folders in `results/` (`*_runs*`, `q1_importance`, `q2_importance`) out of the way first.

**Packages and versions.** Colab already has numpy, pandas, scikit-learn, scipy, statsmodels, xgboost, matplotlib, openpyxl and nbformat; only `tabpfn` is missing (installed when `RUN_FITS = True`). The saved results were produced with Python 3.13, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, xgboost 3.4.1, scipy 1.18.1, statsmodels 0.15.0, matplotlib 3.11.2, openpyxl 3.1.5, tabpfn 10.3.0. The version cell prints what Colab has and warns on differences; `PIN_VERSIONS = True` installs the pinned versions (best-effort, restart the runtime afterwards). Fit results can differ slightly across library versions; cache mode does not fit, so it is unaffected.
"""))

CFG = code(strip("""
# ===== Colab config (edit this cell) =====
SETUP_MODE = 'clone'    # 'clone' = git clone from GitHub | 'drive' = folder already in Google Drive | 'existing' = folder already present
BASE_DIR = '/content/Mereu-CME-796-Final-Project'   # for 'drive', e.g. '/content/drive/MyDrive/Mereu-CME-796-Final-Project'
GITHUB_REPO = 'mjmereu/Mereu-CME-796-Final-Project'; GIT_BRANCH = 'claude/cme796-analysis'   # used by 'clone'
RUN_FITS = False        # False = cache mode (load results/, rebuild tables/figures/workbook, no fitting); True = fit missing runs (slow)
INSTALL_TABPFN = RUN_FITS   # tabpfn is only imported when fits are on
PIN_VERSIONS = False    # True = pip-install the library versions used for the saved results (restart the runtime afterwards)
"""))

SETUP = code(strip("""
# Setup: get the project folder, cd into BASE_DIR, check the layout
import os, sys, subprocess
IN_COLAB = 'google.colab' in sys.modules
def get_secret(name):
    # Colab Secrets first, then the environment variable; the value is never printed
    try:
        from google.colab import userdata
        v = userdata.get(name)
        if v: return v
    except Exception:
        pass
    return os.environ.get(name)
if SETUP_MODE == 'drive':
    from google.colab import drive
    drive.mount('/content/drive')
elif SETUP_MODE == 'clone':
    if not os.path.isdir(os.path.join(BASE_DIR, '.git')):
        _tok = get_secret('GITHUB_TOKEN')
        _url = f'https://x-access-token:{_tok}@github.com/{GITHUB_REPO}.git' if _tok else f'https://github.com/{GITHUB_REPO}.git'
        _r = subprocess.run(['git', 'clone', '--branch', GIT_BRANCH, _url, BASE_DIR], capture_output=True, text=True)
        if _r.returncode:
            raise RuntimeError(('git clone failed (private repo? add a GITHUB_TOKEN secret with read access): ' + _r.stdout + _r.stderr).replace(_tok or '\\0', '***'))
        subprocess.run(['git', '-C', BASE_DIR, 'remote', 'set-url', 'origin', f'https://github.com/{GITHUB_REPO}.git'])   # keep the token out of .git/config
        del _tok, _url
    else:
        print('Repo already present at', BASE_DIR)
elif SETUP_MODE != 'existing':
    raise ValueError("SETUP_MODE must be 'clone', 'drive' or 'existing'")
assert os.path.isdir(BASE_DIR), f'BASE_DIR not found: {BASE_DIR}'
os.chdir(BASE_DIR)
for _p in ['data/World_Energy_Consumption.csv', 'notebooks/CME796_Final_Project.ipynb', 'scripts/step16_prep.py', 'results/fold_registry.csv']:
    assert os.path.exists(_p), f'missing {_p} under BASE_DIR; check SETUP_MODE / BASE_DIR'
CACHE_DIRS = ['q1_runs_raw', 'q1_runs_log1p', 'q1_runs_log1p_narrow', 'q2_runs_raw', 'q2_runs_log1p', 'q2_runs_log1p_narrow', 'q1_window_runs', 'q2_window_runs',
              'q1_importance', 'q2_importance', 'robustness_runs', 'step16_runs', 'forward_chaining_runs', 'hybrid_runs']
if not RUN_FITS:
    _missing = [d for d in CACHE_DIRS if not (os.path.isdir(f'results/{d}') and os.listdir(f'results/{d}'))]
    assert not _missing, f'cache mode needs the cached results; missing or empty: {_missing}. Restore results/ or set RUN_FITS = True'
print('BASE_DIR =', os.getcwd(), '| RUN_FITS =', RUN_FITS, '| in Colab:', IN_COLAB)
"""))

PIP = code(strip("""
# Packages Colab lacks (installed only if missing; Colab's own versions are kept)
import importlib.util
_pkgs = {'xgboost': 'xgboost', 'statsmodels': 'statsmodels', 'openpyxl': 'openpyxl', 'nbformat': 'nbformat', 'jinja2': 'jinja2'}
if INSTALL_TABPFN: _pkgs['tabpfn'] = 'tabpfn'
_need = [pip for mod, pip in _pkgs.items() if importlib.util.find_spec(mod) is None]
if _need:
    get_ipython().run_line_magic('pip', 'install -q ' + ' '.join(_need))
print('installed now:', _need or 'nothing (all present)')
"""))

VERS = code(strip("""
# Library versions: compare with those used for the saved results
import importlib.metadata as md_
USED = {'numpy': '2.5.3', 'pandas': '3.0.5', 'scikit-learn': '1.9.1', 'xgboost': '3.4.1', 'scipy': '1.18.1', 'statsmodels': '0.15.0', 'matplotlib': '3.11.2', 'openpyxl': '3.1.5', 'tabpfn': '10.3.0'}
def _ver(p):
    try: return md_.version(p)
    except Exception: return None
_diff = []
print('python', sys.version.split()[0], '(results used 3.13)')
for p, v in USED.items():
    cur = _ver(p); flag = '' if cur == v else ('  (not installed)' if cur is None else '  <- differs')
    print(f'{p:14s} installed {cur}  used {v}{flag}')
    if cur is not None and cur != v: _diff.append(p)
if _diff: print('Note: versions differ for', _diff, '. Cache mode does not fit, so results are unaffected; re-fits may differ slightly. Set PIN_VERSIONS = True to pin.')
if PIN_VERSIONS and _diff:
    get_ipython().run_line_magic('pip', 'install -q ' + ' '.join(f'{p}=={USED[p]}' for p in _diff if p != 'tabpfn'))
    print('Pinned versions installed: restart the runtime (Runtime > Restart session) and run again.')
"""))

TOK = code(strip("""
# TabPFN token: Colab Secrets (TABPFN_TOKEN) or environment variable; the value is never printed
_t = get_secret('TABPFN_TOKEN')
if _t: os.environ['TABPFN_TOKEN'] = _t
TABPFN_TOKEN_SET = bool(_t); del _t
print('TABPFN_TOKEN set:', TABPFN_TOKEN_SET)
if not TABPFN_TOKEN_SET: print('TABPFN_TOKEN is missing: TabPFN fit cells will be skipped (cached Step 16 results are still used). Add it under Colab Secrets (key TABPFN_TOKEN) to fit TabPFN.')
"""))

GUARD = code(strip("""
# RUN_FITS guard and script runner
import glob, json, matplotlib
if RUN_FITS:
    _sec = sum(json.load(open(f)).get('seconds', 0) for d in CACHE_DIRS for f in glob.glob(f'results/{d}/*.json') if os.path.basename(f)[0] != '_')
    print(f'RUN_FITS = True: missing runs will be FIT. The cached runs recorded about {_sec / 3600:.1f} h of fit time on a 4-CPU machine.')
    print('Free Colab has 2 CPUs and session limits, so a full re-fit is slower and needs several sessions; runs are saved as they finish (resumable).')
else:
    from sklearn.model_selection import RandomizedSearchCV
    from sklearn.pipeline import Pipeline
    def _no_fit(self, *a, **k):
        raise RuntimeError('RUN_FITS is False and a cached result is missing: restore the cached results/ files, or set RUN_FITS = True to fit (slow).')
    RandomizedSearchCV.fit = _no_fit; Pipeline.fit = _no_fit   # any attempt to fit stops here
    print('RUN_FITS = False: cache mode, no model is fitted.')
def run_script(path):
    # run a script from scripts/ in its OWN namespace (the scripts rebuild their own state; running them in the notebook namespace would overwrite
    # variables such as P1, P2, yy that the Step 17 cells use), then restore the plotting backend
    be = matplotlib.get_backend()
    try: exec(compile(open(path).read(), path, 'exec'), {'__name__': '__main__'})
    finally:
        try: matplotlib.use(be, force=True)
        except Exception: pass
def run_py(path):
    # run a Stage 7 script in a subprocess from BASE_DIR and show its output
    r = subprocess.run([sys.executable, path], capture_output=True, text=True)
    print(r.stdout[-6000:])
    if r.returncode: print(r.stderr[-3000:]); raise RuntimeError(f'{path} failed')
"""))

PATHS = code(strip("""
# Paths and constants (everything is relative to BASE_DIR, set in the config cell)
os.chdir(BASE_DIR)
DATA_PATH = 'data/World_Energy_Consumption.csv'
RESULTS_DIR = 'results'
os.makedirs(RESULTS_DIR, exist_ok=True); os.makedirs('figures', exist_ok=True)
SEED = 42
TARGET = 'renewables_share_energy'
HORIZON = 5
"""))

def indent_if(src, cond='RUN_FITS', msg=''):
    body = '\n'.join('    ' + l if l.strip() else l for l in src.split('\n'))
    return f"if {cond}:\n{body}\nelse:\n    print({msg!r})"

REPL = {}
REPL['# Paths and constants'] = PATHS
REPL['# Refit each saved Logit config'] = lambda s: code(indent_if(s, msg='Skipped in cache mode (this cell refits the saved Logit configs to count convergence warnings). Set RUN_FITS = True to run it.'))
REPL['# The three C ~ 32,147 configs'] = lambda s: code(indent_if(s, msg='Skipped in cache mode (refits the saved Logit configs). Set RUN_FITS = True to run it.'))
REPL['# Check that TabPFN and its pretrained weights'] = code(strip("""
# TabPFN availability (token from Colab Secrets or env var, never printed); the tiny test fit only runs when RUN_FITS = True
TABPFN_OK, TABPFN_MSG = False, ''
print('TABPFN_TOKEN set:', TABPFN_TOKEN_SET)
if RUN_FITS and TABPFN_TOKEN_SET:
    try:
        from tabpfn import TabPFNRegressor
        _m = TabPFNRegressor(device='cpu'); _m.fit(np.random.rand(40, 3), np.random.rand(40)); _m.predict(np.random.rand(3, 3))
        TABPFN_OK = True
    except Exception as e:
        TABPFN_MSG = f'{type(e).__name__}: {str(e)[:400]}'
    print('TabPFN available:', TABPFN_OK, TABPFN_MSG)
    open(f'{RESULTS_DIR}/step16_tabpfn_status.txt', 'w').write(f'available={TABPFN_OK}\\n{TABPFN_MSG}\\n')
else:
    print('TabPFN is not called (cache mode, or no TABPFN_TOKEN): the cached Step 16 results are used; results/step16_tabpfn_status.txt is left as saved.')
"""))
REPL['# Run TabPFN on all folds'] = code(strip("""
# Run TabPFN on all folds (resumable; skips saved runs)
if RUN_FITS and TABPFN_OK:
    run_script('scripts/step16_run.py')
else:
    print('Skipped: TabPFN fits need RUN_FITS = True and a working TABPFN_TOKEN. Cached runs in results/step16_runs are used below.')
"""))
REPL['# Per-fold and summary tables, separate Holm family'] = code(strip("""
# Per-fold and summary tables, separate Holm family (Step 13 style), residuals by year (Step 17 style), figures
run_script('scripts/step16_analysis.py')
"""))
REPL['# Run forward-chaining tuning'] = code(strip("""
# Run forward-chaining tuning (resumable)
if RUN_FITS:
    run_script('scripts/forward_chaining_run.py')
else:
    print('Skipped (cache mode): cached runs in results/forward_chaining_runs are used below.')
"""))
REPL['# Tables, edge flags, per-country MAE'] = code(strip("""
# Tables, edge flags, per-country MAE, hypothesis diagnostics, figures
run_script('scripts/forward_chaining_analysis.py')
"""))
REPL['# Run the hybrid fits'] = code(strip("""
# Run the hybrid fits (resumable: cached runs in results/hybrid_runs are skipped; leak-check assertions run first)
if RUN_FITS:
    run_script('scripts/hybrid_run.py')
else:
    print('Skipped (cache mode): cached runs in results/hybrid_runs are used below.')
"""))
REPL['# Per-fold and summary tables, energy-metric gain'] = code(strip("""
# Per-fold and summary tables, energy-metric gain, paired tests (three separate Holm families), residuals by year, figures
run_script('scripts/hybrid_analysis.py')
"""))
REPL['# Diagnostic (Q1, Ridge): which Set B features'] = code(strip("""
# Diagnostic (Q1, Ridge): which Set B features carry the gain once the lag is present
if RUN_FITS:
    run_script('scripts/hybrid_ablation.py')
else:
    _d = pd.read_csv('results/hybrid_ridge_feature_ablation.csv'); _t = _d.pivot_table(index='config', columns='fold', values='RMSE'); _t['mean'] = _t.mean(axis=1)
    print('(cached table; the ablation refits Ridge, so it only re-runs with RUN_FITS = True)'); print(_t.loc[list(_d.config.unique())].round(3).to_string())
"""))

cells = [HOWTO, CFG, SETUP, PIP, VERS, TOK, GUARD]
used = set()
for c in orig.cells:
    first = c.source.split('\n')[0]; new = c
    if c.cell_type == 'code':
        for pre, r in REPL.items():
            if first.startswith(pre):
                new = r(c.source) if callable(r) else r; used.add(pre); break
        else:
            new = copy.deepcopy(c)
        new.outputs = []; new.execution_count = None
    else:
        new = copy.deepcopy(c)
    cells.append(new)
assert used == set(REPL), set(REPL) - used
cells += [
 md(strip("""
## Stage 7: Excel workbook, final summary and consistency check (rebuilt from results/, no fitting)
Builds `results/CME796_all_results.xlsx` (README plus one sheet per results table, with MAIN / VARIANT / SENSITIVITY / SUPPLEMENTARY / leaky labels), `results/final_summary.md` (every number sourced from a table; Appendix A lists the sources) and `results/stage7_consistency_check.md`.
""")),
 code("# Build the workbook\nrun_py('scripts/stage7_workbook.py')"),
 code("# Build the final summary (numbers pulled from the tables through a lookup helper)\nrun_py('scripts/stage7_summary.py')"),
 code("# Consistency check: workbook vs tables, summary numbers replayed, notes and notebook outputs\nrun_py('scripts/stage7_check.py')"),
]
nb = nbformat.v4.new_notebook(); nb.cells = cells
nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}, 'colab': {'provenance': []}}
ids = [c.id for c in nb.cells]; assert len(ids) == len(set(ids)), 'duplicate cell ids'
nbformat.validate(nb)
nbformat.write(nb, DST)
print('wrote', DST.relative_to(ROOT), len(nb.cells), 'cells (original has', len(orig.cells), ')')
