# Generates notebooks/CME796_Final_Project_Standalone_Updated.ipynb: the standalone notebook, updated to also run in a local Jupyter (not only Colab). It needs only the dataset
# (uploaded in Colab, or placed in the working folder locally) and, optionally, a results cache zip. It reads the original notebook and the analysis scripts at generation time, inlines the script code as
# cells, and writes ONE .ipynb. The generated notebook has no imports of, or references to, any repo file. Existing notebooks and generators are only read.
import ast, copy, io, json, re, tokenize
from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell as code, new_markdown_cell as md
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'notebooks' / 'CME796_Final_Project.ipynb'
DST = ROOT / 'notebooks' / 'CME796_Final_Project_Standalone_Updated.ipynb'
orig = nbformat.read(SRC, as_version=4)
def strip(s): return s.strip('\n')

# ---------------------------------------------------------------- inlining scripts as cells
PLUMBING = ["sys.path.insert(0, 'scripts'); from step16_prep import prep\n", "g = globals(); prep(g)\n"]
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
def _stores(nodes):
    # names bound directly in a scope (not inside nested scopes)
    out = set()
    def go(n):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store): out.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)): out.add(n.name); return
        elif isinstance(n, SCOPES): return
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names: out.add((a.asname or a.name).split('.')[0])
        elif isinstance(n, ast.ExceptHandler) and n.name: out.add(n.name)
        for c in ast.iter_child_nodes(n): go(c)
    for n in nodes: go(n)
    return out
def _params(a):
    return {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs} | ({a.vararg.arg} if a.vararg else set()) | ({a.kwarg.arg} if a.kwarg else set())
class Analyzer:
    def __init__(self, tree):
        self.refs = []            # (Name node, resolved_at_module, kind('L'|'S'), position of the binding/use)
        self.top_fn = []          # module-level FunctionDef nodes
        self.imports = set()
        self.tree = tree
        for st in tree.body: self.stmt(st, [])
    def resolve(self, name, stack):
        for loc in reversed(stack):
            if name in loc: return False
        return True
    def stmt(self, st, stack):
        mod = not stack
        if isinstance(st, ast.Assign):
            self.expr(st.value, stack); pos = (st.value.end_lineno, st.value.end_col_offset)
            for t in st.targets: self.target(t, stack, pos)
        elif isinstance(st, ast.AugAssign):
            self.expr(st.value, stack); self.expr_load_target(st.target, stack); self.target(st.target, stack, (st.value.end_lineno, st.value.end_col_offset))
        elif isinstance(st, ast.AnnAssign):
            if st.value: self.expr(st.value, stack)
            self.target(st.target, stack, (st.end_lineno, st.end_col_offset))
        elif isinstance(st, ast.For):
            self.expr(st.iter, stack); self.target(st.target, stack, (st.iter.end_lineno, st.iter.end_col_offset))
            for b in st.body + st.orelse: self.stmt(b, stack)
        elif isinstance(st, ast.With):
            for it in st.items:
                self.expr(it.context_expr, stack)
                if it.optional_vars is not None: self.target(it.optional_vars, stack, (it.context_expr.end_lineno, it.context_expr.end_col_offset))
            for b in st.body: self.stmt(b, stack)
        elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in st.decorator_list + st.args.defaults + [x for x in st.args.kw_defaults if x]: self.expr(d, stack)
            if mod: self.top_fn.append(st)
            self.bind_name(st.name, stack, (st.lineno, st.col_offset), None)
            loc = _params(st.args) | _stores(st.body); inner = stack + [loc]
            for b in st.body: self.stmt(b, inner)
        elif isinstance(st, (ast.Import, ast.ImportFrom)):
            if mod:
                for a in st.names: self.imports.add((a.asname or a.name).split('.')[0])
        elif isinstance(st, ast.Try):
            for b in st.body + st.orelse + st.finalbody: self.stmt(b, stack)
            for h in st.handlers:
                if h.type: self.expr(h.type, stack)
                for b in h.body: self.stmt(b, stack)
        else:
            for c in ast.iter_child_nodes(st):
                if isinstance(c, ast.stmt): self.stmt(c, stack)
                elif isinstance(c, ast.expr): self.expr(c, stack)
    def bind_name(self, name, stack, pos, node):
        if not stack: self.refs.append((node, True, 'S', pos, name))
    def target(self, t, stack, pos):
        if isinstance(t, ast.Name):
            if self.resolve(t.id, stack) and not stack: self.refs.append((t, True, 'S', pos, t.id))
            elif self.resolve(t.id, stack): self.refs.append((t, True, 'S', pos, t.id))
        elif isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts: self.target(e, stack, pos)
        elif isinstance(t, ast.Starred): self.target(t.value, stack, pos)
        else: self.expr(t, stack)      # attribute / subscript targets read their base
    def expr_load_target(self, t, stack):
        if isinstance(t, ast.Name) and self.resolve(t.id, stack): self.refs.append((t, True, 'L', (t.lineno, t.col_offset), t.id))
    def expr(self, e, stack):
        if isinstance(e, ast.Name):
            if self.resolve(e.id, stack): self.refs.append((e, True, ('L' if stack == [] else 'l') if isinstance(e.ctx, ast.Load) else 'S', (e.lineno, e.col_offset), e.id))
        elif isinstance(e, ast.Lambda):
            for d in e.args.defaults + [x for x in e.args.kw_defaults if x]: self.expr(d, stack)
            self.expr(e.body, stack + [_params(e.args)])
        elif isinstance(e, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            gens = e.generators; self.expr(gens[0].iter, stack)
            loc = set()
            for g in gens:
                for n in ast.walk(g.target):
                    if isinstance(n, ast.Name): loc.add(n.id)
            inner = stack + [loc]
            for i, g in enumerate(gens):
                if i: self.expr(g.iter, inner)
                for c in g.ifs: self.expr(c, inner)
            if isinstance(e, ast.DictComp): self.expr(e.key, inner); self.expr(e.value, inner)
            else: self.expr(e.elt, inner)
        else:
            for c in ast.iter_child_nodes(e):
                if isinstance(c, ast.expr): self.expr(c, stack)
                elif isinstance(c, (ast.comprehension, ast.keyword, ast.arguments)): self.generic(c, stack)
    def generic(self, n, stack):
        for c in ast.iter_child_nodes(n):
            if isinstance(c, ast.expr): self.expr(c, stack)
            else: self.generic(c, stack)
def rename_script(src, prefix):
    for line in PLUMBING:
        assert src.count(line) == 1, line
        src = src.replace(line, '')
    assert src.count("import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt") <= 1
    src = src.replace("import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt", "import matplotlib.pyplot as plt").replace('plt.close()', 'plt.show()')
    tree = ast.parse(src); an = Analyzer(tree)
    first_load, first_store, stored = {}, {}, set()
    for node, mod, kind, pos, name in an.refs:
        if kind == 'S': stored.add(name); first_store[name] = min(first_store.get(name, pos), pos)
        elif kind == 'L': first_load[name] = min(first_load.get(name, pos), pos)    # loads inside function bodies ('l') run at call time, so they do not count
    S = stored - an.imports
    F = {n for n in S if n in first_load and first_load[n] < first_store[n]}     # read before assigned: notebook state, left untouched
    R = S - F
    edits = []     # (lineno, col, end_col, new)
    for node, mod, kind, pos, name in an.refs:
        if node is not None and name in R and isinstance(node, ast.Name): edits.append((node.lineno, node.col_offset, node.end_col_offset, prefix + name))
    for fn in an.top_fn:
        if fn.name in R: edits.append((fn.lineno, fn.col_offset + 4, fn.col_offset + 4 + len(fn.name), prefix + fn.name))
    lines = src.split('\n'); blines = [l.encode() for l in lines]
    for ln, c0, c1, new in sorted(set(edits), reverse=True):
        b = blines[ln - 1]; blines[ln - 1] = b[:c0] + new.encode() + b[c1:]
    out = '\n'.join(b.decode() for b in blines)
    compile(out, 'inlined', 'exec')
    return out, sorted(R), sorted(F)
def segment(src, tag):
    # split a script into small cells at banner comments, loops and function-definition groups
    tree = ast.parse(src); lines = src.split('\n'); body = tree.body
    starts = []
    for i, st in enumerate(body):
        s = min([st.lineno] + [d.lineno for d in getattr(st, 'decorator_list', [])])
        prev_end = body[i - 1].end_lineno if i else 0
        j = s - 1
        while j > prev_end and lines[j - 1].strip().startswith('#'): j -= 1
        starts.append(j + 1 if j > prev_end else s)
    groups, cur = [], []
    for i, st in enumerate(body):
        lo = starts[i]; hi = (starts[i + 1] - 1) if i + 1 < len(body) else len(lines)
        banner = any(re.match(r'\s*# (={3,}|-{3,})', l) for l in lines[lo - 1: st.lineno - 1])
        newcell = bool(cur) and (banner or isinstance(st, (ast.For, ast.While, ast.If, ast.With)) or (isinstance(st, ast.FunctionDef) and not isinstance(cur[-1][0], ast.FunctionDef)))
        same_line = bool(cur) and cur[-1][0].end_lineno >= st.lineno
        if newcell and not same_line: groups.append(cur); cur = []
        cur.append((st, lo, hi))
    if cur: groups.append(cur)
    cells = []
    for g in groups:
        text = '\n'.join(lines[g[0][1] - 1: g[-1][2]]).strip('\n')
        cells.append(text)
    # keep each figure block in ONE cell: the inline backend closes open figures at the end of a cell
    fixed = []
    for t in cells:
        if fixed and (('plt.subplots(' in fixed[-1] or 'plt.figure(' in fixed[-1]) and fixed[-1].count('plt.show()') < max(fixed[-1].count('plt.subplots('), fixed[-1].count('plt.figure('), 1)):
            fixed[-1] += '\n' + t
        else: fixed.append(t)
    cells = fixed
    merged = []
    for t in cells:     # merge tiny cells into the following one (unless it starts with a banner)
        if merged and len(merged[-1].split('\n')) < 6 and not re.match(r'\s*# (={3,}|-{3,})', t): merged[-1] += '\n' + t
        else: merged.append(t)
    return merged
def wrap_if(text, cond, msg=None):
    body = '\n'.join(('    ' + l) if l.strip() else l for l in text.split('\n'))
    return f"if {cond}:\n{body}" + (f"\nelse:\n    print({msg!r})" if msg else '')
def script_cells(name, prefix, cond=None, skip_msg=None):
    src = (ROOT / 'scripts' / name).read_text()
    out, R, F = rename_script(src, prefix)
    cells = segment(out, prefix)
    res = []
    for k, t in enumerate(cells):
        if cond: t = wrap_if(t, cond, skip_msg if k == 0 else None)
        res.append(code(t))
    info.append((name, len(R), F, len(cells)))
    return res
info = []

# ---------------------------------------------------------------- setup cells
import json as _json, glob as _glob, os as _os
_sec = 0.0
for _f in _glob.glob(str(ROOT / 'results' / '*' / '*.json')):
    try: _sec += _json.load(open(_f)).get('seconds', 0)
    except Exception: pass
FIT_HOURS = round(_sec / 3600, 1)

HOWTO = md(strip(f"""
# CME 796 Final Project: standalone Google Colab version
Self-contained notebook: it needs only what you upload by hand in the cells below.

**What to upload**
1. **The dataset (required):** `World_Energy_Consumption.csv` (22,012 rows x 129 columns), in the first upload cell.
2. **A results cache zip (optional):** a zip of the saved `results/` folder (for example made with `zip -r results_cache.zip results`), in the second upload cell.

**Two ways to run**
- **With the cache zip (default if you upload it): cache mode.** The notebook unzips it, loads the saved results and rebuilds every table and figure with **no model fitting** (a few minutes). If a cached run is missing it stops with a message instead of fitting.
- **Without the cache zip: from-scratch mode.** It fits every model from the CSV alone, as the original analysis did, and writes each run to disk as soon as it finishes, so re-running a cell resumes from the files already in this session. **Runtime warning: the original fits took about {FIT_HOURS} hours of model-fit time on a 4-CPU machine, plus the permutation-importance step. Free Colab has 2 CPUs and session limits (roughly 12 hours, less when idle), so expect many hours and possibly several sessions; saved files disappear when a session is recycled.**

**TabPFN (supplementary).** Only needed in from-scratch mode. It reads `TABPFN_TOKEN` from Colab Secrets (or the environment), or asks for it with a hidden prompt. The value is never printed or stored in a cell. Without a token the TabPFN cells (and the steps that compare against TabPFN) are skipped with a message; `tabpfn` is installed only when it is used.

**Running locally in Jupyter (not Colab).** Start Jupyter in the folder that holds this notebook; it creates `cme796_work/` next to it (`/content/work` is used only when Colab is detected). Put `World_Energy_Consumption.csv` in `cme796_work/` (or in `cme796_work/data/`) and, optionally, one results cache zip in `cme796_work/`. There are no upload dialogs and no prompts: the TabPFN token is read from the `TABPFN_TOKEN` environment variable, so set it before starting Jupyter (or leave it unset to skip TabPFN). For an unattended overnight run, execute this notebook with `jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output executed <this notebook file>`. Locally the fits use all CPU cores. To match the saved results use Python 3.13 and the versions below.

**Versions.** Colab already has numpy, pandas, scikit-learn, scipy, statsmodels, xgboost and matplotlib. The saved results were produced with Python 3.13, numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, xgboost 3.4.1, scipy 1.18.1, statsmodels 0.15.0, matplotlib 3.11.2 (tabpfn 10.3.0 for the TabPFN step). The version cell prints what Colab has and notes any difference. Cache mode does not fit, so it is not affected; re-fits can differ slightly across versions.

**Layout.** Everything happens in one working folder (`/content/work` in Colab; `cme796_work` next to where Jupyter was started when run locally); printed paths are relative to it: `data/`, `results/`, `figures/`. The content and order follow the original analysis notebook (all steps, with the MAIN / VARIANT / SENSITIVITY / SUPPLEMENTARY / leaky labels). Not included: the Excel workbook, the written summary and the consistency-check steps.

**Code note.** The Step 16, forward-chaining and hybrid cells carry the code of the analysis scripts, cut into small cells; their variable names start with a short prefix (for example `s16a_`) so they cannot overwrite variables that other cells use.
"""))
CFG = code(strip("""
# Config (edit here)
import os
try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
START_DIR = globals().get('START_DIR') or os.getcwd()     # where Jupyter was started (kept if this cell is re-run)
WORK_DIR = '/content/work' if IN_COLAB else os.path.join(START_DIR, 'cme796_work')   # Colab: /content/work | local: a folder next to where Jupyter runs
UPLOAD_CACHE = True          # True = look for / ask for the optional results cache zip; False = skip it and fit from scratch
USE_TABPFN = True            # False = never use TabPFN
PROMPT_FOR_TOKEN = IN_COLAB  # local or unattended runs: set the TABPFN_TOKEN environment variable instead of typing it
"""))
ENV = code(strip("""
# Working folder and helpers
import os, sys, shutil, zipfile, importlib.util
try:
    from google.colab import files
    IN_COLAB = True
except ImportError:
    files, IN_COLAB = None, False
os.makedirs(WORK_DIR, exist_ok=True)
os.chdir(WORK_DIR)
for _d in ('data', 'results', 'figures'): os.makedirs(_d, exist_ok=True)
print('Working folder ready (paths below are relative to it). Running in Colab:', IN_COLAB)
"""))
PIP = code(strip("""
# Packages: install only what is missing (Colab's own versions are kept)
_pkgs = {'numpy': 'numpy', 'pandas': 'pandas', 'sklearn': 'scikit-learn', 'scipy': 'scipy', 'statsmodels': 'statsmodels', 'xgboost': 'xgboost', 'matplotlib': 'matplotlib'}
_need = [pip for mod, pip in _pkgs.items() if importlib.util.find_spec(mod) is None]
if _need: get_ipython().run_line_magic('pip', 'install -q ' + ' '.join(_need))
print('installed now:', _need or 'nothing (all present)')
"""))
VERS = code(strip("""
# Library versions: compare with those used for the saved results
import importlib.metadata as md_
USED = {'numpy': '2.5.3', 'pandas': '3.0.5', 'scikit-learn': '1.9.1', 'xgboost': '3.4.1', 'scipy': '1.18.1', 'statsmodels': '0.15.0', 'matplotlib': '3.11.2'}
print('python', sys.version.split()[0], '(results used 3.13)')
_diff = []
for p, v in USED.items():
    try: cur = md_.version(p)
    except Exception: cur = None
    print(f'{p:14s} installed {cur}  used {v}' + ('' if cur == v else '  <- differs'))
    if cur != v: _diff.append(p)
if _diff: print('Note: versions differ for', _diff, '. Cache mode does not fit, so results are unaffected; re-fits may differ slightly.')
"""))
UPLOAD_DATA = code(strip("""
# Upload the dataset (World_Energy_Consumption.csv) and check it
import pandas as pd
DATA_FILE = 'data/World_Energy_Consumption.csv'
if not os.path.exists(DATA_FILE):
    if IN_COLAB:
        print('Choose World_Energy_Consumption.csv in the upload dialog.')
        _up = files.upload()                       # files land in the working folder
        _csv = [n for n in _up if n.lower().endswith('.csv')]
    else:                                          # outside Colab: put the CSV in the working folder
        _csv = [n for n in os.listdir('.') if n.lower().endswith('.csv')]
        _csv = [n for n in _csv if 'world_energy' in n.lower()] or _csv
    if not _csv:
        raise FileNotFoundError('No CSV was provided. Run this cell again and choose World_Energy_Consumption.csv.' if IN_COLAB else
                                'World_Energy_Consumption.csv was not found. Put it in the cme796_work folder (next to where Jupyter was started; the folder is created automatically) and run this cell again.')
    shutil.move(_csv[0], DATA_FILE)
_shape = pd.read_csv(DATA_FILE).shape
if _shape != (22012, 129):
    os.remove(DATA_FILE)
    raise ValueError(f'Unexpected dataset shape {_shape}; expected (22012, 129). Run this cell again with the original World_Energy_Consumption.csv' + (' (upload it).' if IN_COLAB else ' placed in the cme796_work folder.'))
print('Dataset OK:', DATA_FILE, _shape)
"""))
UPLOAD_CACHE = code(strip("""
# Optional: upload a results cache zip. With it: cache mode (no fitting). Without it: from-scratch mode.
CACHE_DIRS = ['q1_runs_raw', 'q1_runs_log1p', 'q1_runs_log1p_narrow', 'q2_runs_raw', 'q2_runs_log1p', 'q2_runs_log1p_narrow', 'q1_window_runs', 'q2_window_runs',
              'q1_importance', 'q2_importance', 'robustness_runs', 'step16_runs', 'forward_chaining_runs', 'hybrid_runs']
def unpack_cache(zpath):
    # extract the saved results/ files from a zip (the zip may hold results/ at its top or inside a folder)
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if not n.endswith('/')]
        assert all(not n.startswith('/') and '..' not in n.split('/') for n in names), 'unsafe path in the zip'
        marks = sorted([n for n in names if n.endswith('fold_registry.csv')], key=len)
        if not marks: raise ValueError('This zip does not look like a results/ cache (fold_registry.csv not found).')
        prefix = marks[0][:-len('fold_registry.csv')]
        for n in names:
            if n.startswith(prefix):
                dest = os.path.join('results', n[len(prefix):]); os.makedirs(os.path.dirname(dest), exist_ok=True)
                with z.open(n) as s, open(dest, 'wb') as o: shutil.copyfileobj(s, o)
_zips = []
if UPLOAD_CACHE:
    if IN_COLAB:
        print('Optional: choose the results cache zip, or cancel the dialog to fit from scratch.')
        _up = files.upload(); _zips = [n for n in _up if n.lower().endswith('.zip')]
    else:
        _zips = [n for n in os.listdir('.') if n.lower().endswith('.zip')]
if _zips:
    unpack_cache(_zips[0]); open('results/.unpacked_from_cache_zip', 'w').write('1')
    print('Unpacked the cache zip into results/')
CACHE_MODE = os.path.exists('results/.unpacked_from_cache_zip')
if CACHE_MODE:
    _missing = [d for d in CACHE_DIRS if not (os.path.isdir(f'results/{d}') and os.listdir(f'results/{d}'))]
    if _missing: raise ValueError(f'The cache zip is incomplete (missing or empty: {_missing}). Upload the full results/ zip, or restart and skip this upload to fit from scratch.')
RUN_FITS = not CACHE_MODE
print('MODE:', 'cache (load saved results, no fitting)' if CACHE_MODE else 'from scratch (fits every model)')
"""))
RUNTIME = code(strip(f"""
# Runtime notice and fit guard
import glob, json, matplotlib
if RUN_FITS:
    print('FROM-SCRATCH MODE: the original fits took about {FIT_HOURS} hours of model-fit time on a 4-CPU machine, plus the permutation-importance step.')
    print('Free Colab has 2 CPUs and session limits (roughly 12 hours, less when idle): expect many hours, possibly several sessions.' if IN_COLAB else 'Locally the fits use all CPU cores; the time depends on your machine. Runs are kept in the work folder, so a stopped run can resume.')
    print('Each run is written to disk as it finishes; re-running a cell resumes from the files already in this session. Progress lines show after every fold.')
else:
    from sklearn.model_selection import RandomizedSearchCV
    from sklearn.pipeline import Pipeline
    def _no_fit(self, *a, **k):
        raise RuntimeError('Cache mode and a cached result is missing: upload the full results/ cache zip, or restart and skip the zip upload to fit from scratch.')
    RandomizedSearchCV.fit = _no_fit; Pipeline.fit = _no_fit   # any attempt to fit stops here
    print('CACHE MODE: no model is fitted.')
"""))
TOK = code(strip("""
# TabPFN token (needed only for from-scratch fits): Colab Secrets, environment variable, or a hidden prompt; never printed or stored
TABPFN_TOKEN_SET = False
if RUN_FITS and USE_TABPFN:
    _t = None
    try:
        from google.colab import userdata
        _t = userdata.get('TABPFN_TOKEN')
    except Exception:
        pass
    _t = _t or os.environ.get('TABPFN_TOKEN')
    if not _t and PROMPT_FOR_TOKEN:
        try:
            import getpass
            _t = getpass.getpass('TabPFN token (press Enter to skip TabPFN): ').strip() or None
        except Exception:
            _t = None
    if _t: os.environ['TABPFN_TOKEN'] = _t
    TABPFN_TOKEN_SET = bool(_t); del _t
DO_TABPFN = RUN_FITS and USE_TABPFN and TABPFN_TOKEN_SET
print('TabPFN fits enabled:', DO_TABPFN)
if RUN_FITS and USE_TABPFN and not TABPFN_TOKEN_SET: print('No TabPFN token: the TabPFN cells, and the cells that compare with TabPFN, will be skipped. ' + ('Re-run this cell with a token to enable them.' if IN_COLAB else 'To enable them, set the TABPFN_TOKEN environment variable before starting Jupyter and run this cell again.'))
if DO_TABPFN and importlib.util.find_spec('tabpfn') is None:
    get_ipython().run_line_magic('pip', 'install -q tabpfn jinja2')
"""))
PATHS = code(strip("""
# Paths and constants (relative to the working folder)
DATA_PATH = 'data/World_Energy_Consumption.csv'
RESULTS_DIR = 'results'
os.makedirs(RESULTS_DIR, exist_ok=True)
SEED = 42
TARGET = 'renewables_share_energy'
HORIZON = 5
"""))

def indent_if(src, cond, msg):
    body = '\n'.join('    ' + l if l.strip() else l for l in src.split('\n'))
    return f"if {cond}:\n{body}\nelse:\n    print({msg!r})"


NARROW_MD = md(strip("""
**From-scratch note (this notebook only).** The narrow-range VARIANT runs used in the next cells (log1p features, Ridge / Logit search range 1e-3..1e3) were made at an earlier stage of the analysis. In from-scratch mode the next cell regenerates them with the same run functions, search ranges and seeds, so every later step has its inputs; in cache mode they are loaded from the cache.
"""))
NARROW_CODE = code(strip("""
# VARIANT runs, narrow linear range 1e-3..1e3 (log1p): Q1 Ridge all folds + trees on expanding fold 1; Q2 fold 1. Written to the *_narrow folders.
if RUN_FITS:
    _main_dirs = (RUNS_DIR_LOG, RUNS_DIR_Q2_LOG, SPACES['Ridge'], SPACES_Q2['Logit'])
    SPACES['Ridge'] = {'est__alpha': loguniform(1e-3, 1e3)}; SPACES_Q2['Logit'] = {'est__C': loguniform(1e-3, 1e3)}
    RUNS_DIR_LOG, RUNS_DIR_Q2_LOG = RUNS_DIR_LOG_NARROW, RUNS_DIR_Q2_LOG_NARROW
    try:
        for design, setups in [('Expanding', Q1_EXP), ('Rolling', Q1_ROLL)]:
            for fold in range(1, len(setups) + 1):
                for fs in FEATSETS: run_q1(design, fold, fs, 'Ridge', 42, variant='log1p')
        for fs in FEATSETS:
            for m in ['RF', 'XGB']:
                for seed in SEEDS: run_q1('Expanding', 1, fs, m, seed, variant='log1p')
        print('narrow-range Q1 runs done')
        for fs in FEATSETS:
            for m in ['Logit', 'RF', 'XGB']:
                for seed in ([42] if m == 'Logit' else SEEDS): run_q2('Expanding', 1, fs, m, seed, variant='log1p')
        print('narrow-range Q2 fold 1 runs done')
    finally:
        RUNS_DIR_LOG, RUNS_DIR_Q2_LOG, SPACES['Ridge'], SPACES_Q2['Logit'] = _main_dirs
else:
    print('Cache mode: the narrow-range runs are loaded from the cache below.')
"""))
# ---------------------------------------------------------------- build
cells = [HOWTO, CFG, ENV, PIP, VERS, UPLOAD_DATA, UPLOAD_CACHE, RUNTIME, TOK]
MD_FIX = {
 "(see Stage 5b, 'Q1 per-fold table', and sheets MAIN_q1_* in results/CME796_all_results.xlsx)": "(see Stage 5b, 'Q1 per-fold table')",
 "(see the per-fold and summary tables from the Q2 extended-metrics section onward; sheet MAIN_q2_* in results/CME796_all_results.xlsx)": "(see the per-fold and summary tables from the Q2 extended-metrics section onward)",
 " Run (resumable, ~13 min of fit time on 4 CPU cores) and analysis live in scripts/step16_run.py and scripts/step16_analysis.py (they rebuild data/folds from this notebook's own cells via scripts/step16_prep.py).": " The run cells are resumable (about 13 min of fit time on 4 CPU cores); the analysis cells follow.",
 " Code: scripts/forward_chaining_run.py and scripts/forward_chaining_analysis.py; outputs results/forward_chaining_*.csv, figures/forward_chaining_*.png.": " Outputs: results/forward_chaining_*.csv, figures/forward_chaining_*.png.",
 "**Caution (see limitations notes and final summary):**": "**Caution:**",
 " Code: scripts/hybrid_run.py, hybrid_analysis.py, hybrid_ablation.py; outputs results/hybrid_*.csv, figures/hybrid_*.png.": " Outputs: results/hybrid_*.csv, figures/hybrid_*.png.",
}
STEP16_INTRO_DONE = set()
TAB = ("results/step16_runs", "results/step16_q1_per_fold.csv")
def run_step(first, builder):
    return builder
REPL = {
 '# Paths and constants': lambda c: [PATHS],
 '# Refit each saved Logit config': lambda c: [code(indent_if(c.source, 'RUN_FITS', 'Skipped in cache mode (this cell refits the saved Logit configs to count convergence warnings).'))],
 '# The three C ~ 32,147 configs': lambda c: [code(indent_if(c.source, 'RUN_FITS', 'Skipped in cache mode (refits the saved Logit configs).'))],
 '# Check that TabPFN and its pretrained weights': lambda c: [code(strip("""
# TabPFN availability: the tiny test fit runs only in from-scratch mode with a token
TABPFN_OK, TABPFN_MSG = False, ''
if DO_TABPFN:
    try:
        from tabpfn import TabPFNRegressor
        _m = TabPFNRegressor(device='cpu'); _m.fit(np.random.rand(40, 3), np.random.rand(40)); _m.predict(np.random.rand(3, 3))
        TABPFN_OK = True
    except Exception as e:
        TABPFN_MSG = f'{type(e).__name__}: {str(e)[:400]}'
    print('TabPFN available:', TABPFN_OK, TABPFN_MSG)
    open(f'{RESULTS_DIR}/step16_tabpfn_status.txt', 'w').write(f'available={TABPFN_OK}\\n{TABPFN_MSG}\\n')
else:
    print('TabPFN is not called (cache mode, no token, or USE_TABPFN = False). Cached Step 16 results are used when present.')
"""))],
 '# Run TabPFN on all folds': lambda c: script_cells('step16_run.py', 's16r_', 'RUN_FITS and DO_TABPFN and TABPFN_OK', 'Skipped: TabPFN fits need from-scratch mode and a working TabPFN token.'),
 '# Per-fold and summary tables, separate Holm family': lambda c: script_cells('step16_analysis.py', 's16a_', "os.path.isdir('results/step16_runs') and bool(os.listdir('results/step16_runs'))", 'Skipped: no TabPFN runs available (needs the cache zip, or a TabPFN token in from-scratch mode).'),
 '# Run forward-chaining tuning': lambda c: script_cells('forward_chaining_run.py', 'fcr_', 'RUN_FITS', 'Skipped (cache mode): cached forward-chaining runs are used below.'),
 '# Tables, edge flags, per-country MAE': lambda c: script_cells('forward_chaining_analysis.py', 'fca_', "os.path.exists('results/step16_q1_per_fold.csv') and os.path.isdir('results/forward_chaining_runs') and bool(os.listdir('results/forward_chaining_runs'))", 'Skipped: needs the forward-chaining runs and the TabPFN results (Step 16).'),
 '# Run the hybrid fits': lambda c: script_cells('hybrid_run.py', 'hyr_', 'RUN_FITS', 'Skipped (cache mode): cached hybrid runs are used below.'),
 '# Per-fold and summary tables, energy-metric gain': lambda c: script_cells('hybrid_analysis.py', 'hya_', "os.path.isdir('results/hybrid_runs') and bool(os.listdir('results/hybrid_runs'))", 'Skipped: no hybrid runs available.'),
 '# Diagnostic (Q1, Ridge): which Set B features': lambda c: script_cells('hybrid_ablation.py', 'hyb_', 'RUN_FITS', None) + [code(strip("""
# Cache mode: show the cached ablation table (the ablation refits Ridge, so it only re-runs in from-scratch mode)
if not RUN_FITS:
    _d = pd.read_csv('results/hybrid_ridge_feature_ablation.csv'); _t = _d.pivot_table(index='config', columns='fold', values='RMSE'); _t['mean'] = _t.mean(axis=1)
    print(_t.loc[list(_d.config.unique())].round(3).to_string())
"""))],
}
used = set()
for c in orig.cells:
    first = c.source.split('\n')[0]
    if c.cell_type == 'code' and first.startswith('# Load the saved log1p Q1 runs made with the NARROW'):
        cells += [NARROW_MD, NARROW_CODE]
    if c.cell_type == 'code':
        hit = [p for p in REPL if first.startswith(p)]
        if hit: used.add(hit[0]); cells += REPL[hit[0]](c)
        else:
            n = copy.deepcopy(c); n.outputs = []; n.execution_count = None; cells.append(n)
    else:
        n = copy.deepcopy(c)
        for a, b in MD_FIX.items(): n.source = n.source.replace(a, b)
        cells.append(n)
assert used == set(REPL), set(REPL) - used
for a in MD_FIX: assert any(a in c.source for c in orig.cells if c.cell_type == 'markdown'), a
nb = nbformat.v4.new_notebook(); nb.cells = cells
nb.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}, 'colab': {'provenance': []}}
for c in nb.cells:
    if c.cell_type == 'code': c.outputs = []; c.execution_count = None
ids = [c.id for c in nb.cells]; assert len(ids) == len(set(ids)), 'duplicate cell ids'
# ---- generation-time scrub: no repo files, no drive/github, no absolute user paths
BAD = [r'scripts/', r'\.py\b', r'github', r'mydrive', r'content/drive', r'drive\.mount', r'git clone', r'/home/', r'/tmp/', r'\.ipynb', r'https?://', r'@[A-Za-z0-9_.-]+\.(com|org|edu)', r'step16_prep', r'stage7']
for i, c in enumerate(nb.cells):
    for pat in BAD:
        m = re.search(pat, c.source, flags=re.I)
        assert not m, f'cell {i}: forbidden pattern {pat!r}: ...{c.source[max(0, m.start() - 40): m.end() + 40]}...'
for i, c in enumerate(nb.cells):
    if c.cell_type == 'code': ast.parse(c.source)
nbformat.validate(nb)
nbformat.write(nb, DST)
print('wrote', DST.relative_to(ROOT), len(nb.cells), 'cells (original', len(orig.cells), ')')
for name, nr, F, nc in info: print(f'  inlined {name}: {nc} cells, {nr} names prefixed, read-before-assigned (left as notebook state): {F}')
