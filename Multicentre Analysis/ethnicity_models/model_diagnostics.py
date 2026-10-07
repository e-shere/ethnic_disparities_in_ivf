#!/usr/bin/env python3
"""
Diagnostics for the main ethnicity models (fresh and frozen, no partner
restriction, AFC), on the pipelines' own cohorts and imputations.

Per outcome:
  1. collinearity: GVIF^(1/(2 df)), max across imputations, flagged above sqrt(5)
  2. non-linearity: each continuous covariate in turn gets a 4-knot RCS (or level
     indicators if < 10 distinct values), pooled D1 Wald test of the added terms;
     plus one model with all expanded, for adjusted ethnicity estimates
  3. model-specific: Poisson dispersion and quasi-Poisson SEs; linear Breusch-Pagan
     and HC3 SEs; logistic Hosmer-Lemeshow; ordinal proportional odds checked
     informally against separate logistic fits for >= partial and full implantation
Estimates are Rubin-pooled; unpoolable test p-values are given as the median.

    python analysis/ethnicity_models/model_diagnostics.py   # ~30-40 min
"""

import io
import os
import sys
import time
import contextlib
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.diagnostic import het_breuschpagan
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ANALYSIS)

import mice_common as mc  # noqa: E402
from sensitivity_year_interaction import d1_test  # noqa: E402

warnings.filterwarnings('ignore')

os.environ.setdefault('IVF_DATA_PATH', '/home/eshere/ai4ivf/data/UK_First_Fresh_04082026.pkl')
os.environ.setdefault('FROZEN_DATA_PATH', '/home/eshere/ai4ivf/data/Frozen_AllClinics_04082026.pkl')
os.environ['INCLUDE_PARTNER_ETHNICITY'] = '0'
os.environ['OVARIAN_RESERVE_MARKER'] = 'afc'

FROZEN = os.path.join(ANALYSIS, 'frozen_ethnicity_models')
PIPES = [
    ('fresh', os.path.join(HERE, 'MICE_pipeline_poi.py'), 'poisson',
     ['No. Eggs Collected', 'No. Mature Eggs', 'No. 2PNs', 'No. Suitable Blastocysts']),
    ('fresh', os.path.join(HERE, 'MICE_pipeline_lr_rates.py'), 'linear',
     ['mat_rate', 'blast_rate', 'fert_rate_icsi', 'fert_rate_ivf']),
    ('fresh', os.path.join(HERE, 'MICE_pipeline_lr.py'), 'logistic',
     ['biochem_preg', 'clinical_preg', 'miscarriage', 'live_birth']),
    ('fresh', os.path.join(HERE, 'MICE_pipeline_implant.py'), 'ordinal', ['implant_cat']),
    ('frozen', os.path.join(FROZEN, 'MICE_pipeline_lr_adj.py'), 'logistic',
     ['biochem_preg', 'clinical_preg', 'miscarriage', 'live_birth']),
    ('frozen', os.path.join(FROZEN, 'MICE_pipeline_lr_rates_adj.py'), 'linear', ['implant_rate']),
    ('frozen', os.path.join(FROZEN, 'MICE_pipeline_implant_adj.py'), 'ordinal', ['implant_cat']),
]
ETHNICITY = {'fresh': 'Ethnicity HFEA', 'frozen': 'ethnicity_hfea'}
GROUPS = ['Black', 'East/Other Asian', 'South Asian']
GVIF_FLAG = np.sqrt(5)

DATE = datetime.now().strftime('%d%m%Y')
OUTPUT_ROOT = f'analysis/Results_Diagnostics_{DATE}'


# ---------------------------------------------------------------- loading and imputation

def load(cycle, script):
    """Cohort, covariates and auxiliaries as the pipeline defines them."""
    src = open(script).read()
    cut = '\nn_imputations = 5' if cycle == 'fresh' else '# ========== Main Pipeline'
    src = src[:src.index(cut)].replace('os.makedirs(', '(lambda *a, **k: None)(')
    ns = {'__file__': script, '__name__': 'pipeline_diag'}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src, script, 'exec'), ns)
        if cycle == 'fresh':
            return ns['df_filtered'], list(ns['input_vars']), list(ns['AUXILIARY_VARS'])
        return ns['load_and_filter_data'](ns['DATA_FILE']), list(ns['INPUT_VARS']), []


def impute(cycle, df, input_vars, auxiliary, outcome):
    if cycle == 'fresh':
        input_vars = mc.drop_constant_inputs(df, input_vars, outcome)
    prepared = mc.prepare_data_for_mice(df, input_vars, outcome, auxiliary_vars=auxiliary)
    with contextlib.redirect_stdout(io.StringIO()):
        imputed = mc.perform_mice(prepared, auxiliary_vars=auxiliary)
        if cycle == 'fresh':
            mc.check_and_correct_illegal_protocol_trigger_combinations(imputed)
    return imputed, input_vars


# ---------------------------------------------------------------- models

def fit(kind, X, y, variant=None):
    """The pipelines' model for each kind; variant selects the diagnostic refit."""
    if kind == 'ordinal':
        return OrderedModel(y.round().astype(int), X, distr='logit').fit(
            method='bfgs', disp=False, **({'maxiter': 2000} if variant == 'long' else {}))
    Xc = sm.add_constant(X, has_constant='add')
    if kind == 'logistic' or variant in ('ge_partial', 'full'):
        return sm.GLM(y, Xc, family=sm.families.Binomial()).fit()
    if kind == 'poisson':
        return sm.GLM(y, Xc, family=sm.families.Poisson()).fit(scale='X2' if variant == 'quasi' else None)
    if kind == 'linear':
        return sm.OLS(y, Xc).fit(cov_type='HC3' if variant == 'hc3' else 'nonrobust')
    raise ValueError(kind)


def pooled(fits, term, ratio):
    q, _, lo, hi, p = mc.pool_scalar([f.params[term] for f in fits], [f.bse[term] for f in fits])
    if ratio:
        est = f'{np.exp(q):.2f} [{np.exp(lo):.2f}, {np.exp(hi):.2f}]'
    else:
        est = f'{q:.3f} [{lo:.3f}, {hi:.3f}]'
    return est, ('<0.001' if p < 0.001 else f'{p:.3f}')


# ---------------------------------------------------------------- collinearity

def covariate_columns(X, input_vars):
    """Map each covariate to its design-matrix columns (dummies for categoricals)."""
    groups = {}
    for v in input_vars:
        if v in mc.REFERENCE_GROUPS:
            cols = [c for c in X.columns if c.startswith(v + '_')]
        else:
            cols = [v] if v in X.columns else []
        if cols:
            groups[v] = cols
    return groups


def gvif(X, groups):
    """GVIF^(1/(2 df)) per covariate from the predictor correlation matrix."""
    X = X.loc[:, X.std() > 0]
    R = np.corrcoef(X.values, rowvar=False)
    cols = list(X.columns)
    _, logdet_all = np.linalg.slogdet(R)
    out = {}
    for v, gcols in groups.items():
        idx = [cols.index(c) for c in gcols if c in cols]
        rest = [i for i in range(len(cols)) if i not in idx]
        if not idx:
            continue
        _, l11 = np.linalg.slogdet(R[np.ix_(idx, idx)])
        _, l22 = np.linalg.slogdet(R[np.ix_(rest, rest)])
        g = np.exp(l11 + l22 - logdet_all)
        out[v] = g ** (1 / (2 * len(idx)))
    return out


# ---------------------------------------------------------------- non-linearity

def rcs_nonlinear(x, knots):
    """Non-linear columns of Harrell's restricted cubic spline, scaled by (t_k - t_1)^2."""
    t = knots
    k = len(t)
    pos = lambda u: np.clip(u, 0, None) ** 3  # noqa: E731
    cols = []
    for j in range(k - 2):
        c = (pos(x - t[j]) - pos(x - t[k - 2]) * (t[k - 1] - t[j]) / (t[k - 1] - t[k - 2])
             + pos(x - t[k - 1]) * (t[k - 2] - t[j]) / (t[k - 1] - t[k - 2]))
        cols.append(c / (t[k - 1] - t[0]) ** 2)
    return np.column_stack(cols)


def nonlinear_spec(x):
    """Expansion for one continuous covariate, chosen from the first imputation."""
    levels = np.unique(x[~np.isnan(x)])
    if len(levels) >= 10:
        knots = np.unique(np.quantile(x, [0.05, 0.35, 0.65, 0.95]))
        if len(knots) >= 3:
            return ('rcs', knots)
    if len(levels) >= 3:
        return ('levels', levels[2:])  # with the linear term this saturates the levels
    return None


def expand(X, var, spec):
    x = X[var].values.astype(float)
    kind, arg = spec
    if kind == 'rcs':
        cols = rcs_nonlinear(x, arg)
        names = [f'{var}__nl{j + 1}' for j in range(cols.shape[1])]
        return pd.DataFrame(cols, index=X.index, columns=names)
    return pd.DataFrame({f'{var}__lvl{lv:g}': (x == lv).astype(float) for lv in arg}, index=X.index)


# ---------------------------------------------------------------- goodness of fit

def hosmer_lemeshow(y, p, groups=10):
    d = pd.DataFrame({'y': y, 'p': p})
    d['g'] = pd.qcut(d['p'], groups, labels=False, duplicates='drop')
    agg = d.groupby('g').agg(obs=('y', 'sum'), exp=('p', 'sum'), n=('y', 'size'))
    stat = (((agg.obs - agg.exp) ** 2) / (agg.exp * (1 - agg.exp / agg.n))).sum()
    return float(stats.chi2.sf(stat, len(agg) - 2))


# ---------------------------------------------------------------- per outcome

def run_outcome(cycle, kind, outcome, df, input_vars, auxiliary, results):
    t0 = time.time()
    eth = ETHNICITY[cycle]
    terms = [f'{eth}_{g}' for g in GROUPS]
    ratio = kind in ('logistic', 'poisson', 'ordinal')
    imputed, used_vars = impute(cycle, df, input_vars, auxiliary, outcome)
    Xs = [imp.drop(columns=[outcome]) for imp in imputed]
    ys = [imp[outcome] for imp in imputed]
    n = len(ys[0])
    print(f'  {cycle}/{outcome} ({kind}): n={n}', flush=True)

    base = [fit(kind, X, y) for X, y in zip(Xs, ys)]

    groups = covariate_columns(Xs[0], used_vars)
    per_imp = [gvif(X, groups) for X in Xs]
    for v in groups:
        vals = [g[v] for g in per_imp if v in g]
        results['gvif'].append({'Cycle': cycle, 'Outcome': outcome, 'Covariate': v, 'df': len(groups[v]),
                                'GVIF^(1/2df) max': round(max(vals), 3),
                                'Flag (> sqrt 5)': 'yes' if max(vals) > GVIF_FLAG else ''})

    continuous = [v for v, cols in groups.items() if cols == [v]]
    specs = {v: nonlinear_spec(Xs[0][v].values.astype(float)) for v in continuous}
    specs = {v: s for v, s in specs.items() if s is not None}
    long = 'long' if kind == 'ordinal' else None
    for v, spec in specs.items():
        fits, added = [], None
        for X, y in zip(Xs, ys):
            extra = expand(X, v, spec)
            added = list(extra.columns)
            fits.append(fit(kind, pd.concat([X, extra], axis=1), y, long))
        d1, dfd, p = d1_test([f.params[added].values for f in fits],
                             [f.cov_params().loc[added, added].values for f in fits])
        results['nonlin'].append({'Cycle': cycle, 'Outcome': outcome, 'Covariate': v,
                                  'Expansion': 'RCS, 4 knots' if spec[0] == 'rcs' else 'level indicators',
                                  'Added terms': len(added),
                                  'p non-linearity': '<0.001' if p < 0.001 else f'{p:.3f}'})
    all_fits = []
    for X, y in zip(Xs, ys):
        extra = pd.concat([expand(X, v, s) for v, s in specs.items()], axis=1) if specs else None
        all_fits.append(fit(kind, pd.concat([X, extra], axis=1) if extra is not None else X, y, long))

    check = {'Cycle': cycle, 'Outcome': outcome, 'Model': kind, 'n': n}
    variant_label, variant_fits = None, None
    if kind == 'poisson':
        disp = [f.pearson_chi2 / f.df_resid for f in base]
        check['Dispersion (Pearson chi2/df)'] = round(float(np.mean(disp)), 2)
        variant_label, variant_fits = 'Quasi-Poisson', [fit(kind, X, y, 'quasi') for X, y in zip(Xs, ys)]
    elif kind == 'linear':
        bp = [het_breuschpagan(f.resid, f.model.exog)[1] for f in base]
        check['Breusch-Pagan p (median)'] = f'{np.median(bp):.3g}'
        variant_label, variant_fits = 'HC3 robust SE', [fit(kind, X, y, 'hc3') for X, y in zip(Xs, ys)]
    elif kind == 'logistic':
        hl = [hosmer_lemeshow(y.values, f.fittedvalues.values) for f, y in zip(base, ys)]
        check['Hosmer-Lemeshow p (median)'] = f'{np.median(hl):.3g}'
        check['Events'] = int(ys[0].sum())
    elif kind == 'ordinal':
        ge = [fit(kind, X, (y.round() >= 1).astype(float), 'ge_partial') for X, y in zip(Xs, ys)]
        full = [fit(kind, X, (y.round() >= 2).astype(float), 'full') for X, y in zip(Xs, ys)]
    results['checks'].append(check)

    for g, term in zip(GROUPS, terms):
        row = {'Cycle': cycle, 'Outcome': outcome, 'Model': kind, 'Ethnicity': g}
        row['Main model'], row['p main'] = pooled(base, term, ratio)
        row['All continuous covariates non-linear'], row['p non-linear'] = pooled(all_fits, term, ratio)
        if variant_fits is not None:
            row['Alternative'] = variant_label
            row['Alternative estimate'], row['p alternative'] = pooled(variant_fits, term, ratio)
        if kind == 'ordinal':
            row['Logistic: >= partial implantation'], row['p >= partial'] = pooled(ge, term, True)
            row['Logistic: full implantation'], row['p full'] = pooled(full, term, True)
        results['ethnicity'].append(row)
    print(f'    done in {time.time() - t0:.0f}s', flush=True)


def write(results):
    names = {'ethnicity': 'Ethnicity', 'nonlin': 'Nonlinearity', 'gvif': 'GVIF', 'checks': 'ModelChecks'}
    for key, rows in results.items():
        if rows:
            pd.DataFrame(rows).to_csv(os.path.join(OUTPUT_ROOT, f'ModelDiagnostics{names[key]}{DATE}.csv'), index=False)


def main():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    print(f'Output: {OUTPUT_ROOT}', flush=True)
    results = {'ethnicity': [], 'nonlin': [], 'gvif': [], 'checks': []}
    for cycle, script, kind, outcomes in PIPES:
        print(f'\n{os.path.basename(script)}', flush=True)
        df, input_vars, auxiliary = load(cycle, script)
        for outcome in outcomes:
            try:
                run_outcome(cycle, kind, outcome, df, input_vars, auxiliary, results)
            except Exception as e:
                print(f'    FAILED: {type(e).__name__}: {e}', flush=True)
            write(results)  # keep partial results if interrupted
    print('\nAll done.')
    for key in ('checks', 'nonlin'):
        with pd.option_context('display.width', 250, 'display.max_rows', 200):
            print(f'\n== {key}\n', pd.DataFrame(results[key]).to_string(index=False))


if __name__ == '__main__':
    main()
