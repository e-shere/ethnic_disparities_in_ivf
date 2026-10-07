#!/usr/bin/env python3
"""
Clinic-level hierarchical model for live birth (reviewer response).

Primary-specification models (patient ethnicity, no partner ethnicity, AFC for
fresh), fresh and frozen, fitted three ways on the same imputations:
  a  no clinic term
  b  clinic random intercept, lme4::glmer in R (fit_glmer_clinic.R)
  c  clinic fixed effects
each pooled with Rubin's rules. Imputation is the main pipeline's with Clinic
added as a predictor; cohort and covariates are taken by executing the pipeline
source up to its main loop. For b, continuous covariates are standardised and
risk differences are for an average clinic (random effect = 0).

--england-only drops BELF and GCRM and writes *_England_* outputs.

    python analysis/ethnicity_models/hierarchical_clinic_live_birth.py [--england-only]
"""

import io
import os
import sys
import contextlib
import subprocess
from datetime import datetime

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
sys.path.insert(0, ANALYSIS)

import mice_common as mc  # noqa: E402

# primary specification: no partner restriction, AFC
os.environ.setdefault('IVF_DATA_PATH', '/home/eshere/ai4ivf/data/UK_First_Fresh_04082026.pkl')
os.environ.setdefault('FROZEN_DATA_PATH', '/home/eshere/ai4ivf/data/Frozen_AllClinics_04082026.pkl')
os.environ['INCLUDE_PARTNER_ETHNICITY'] = '0'
os.environ['OVARIAN_RESERVE_MARKER'] = 'afc'

RSCRIPT = os.environ.get('RSCRIPT', os.path.expanduser('~/miniconda3/envs/r_lme4/bin/Rscript'))
R_SCRIPT = os.path.join(HERE, 'fit_glmer_clinic.R')

OUTCOME = 'live_birth'
CLINIC = 'Clinic'
CLINIC_REFERENCE = 'OXFD'   # largest clinic present in both fresh and frozen; any would do
ETHNICITY_GROUPS = ['Black', 'East/Other Asian', 'South Asian']

NON_ENGLAND_CLINICS = ['BELF', 'GCRM']   # Northern Ireland, Scotland

DATE = datetime.now().strftime('%d%m%Y')
ENGLAND_ONLY = False
SCOPE = ''
OUTPUT_ROOT = f'analysis/Results_Hierarchical_Clinic_{DATE}'

CYCLES = {
    'fresh': {
        'script': os.path.join(HERE, 'MICE_pipeline_lr.py'),
        'cut': '\nn_imputations = 5',
        'ethnicity': 'Ethnicity HFEA',
        'published': 'analysis/Results_Adjusted_Fresh_26082026_afc_nopartner',
    },
    'frozen': {
        'script': os.path.join(ANALYSIS, 'frozen_ethnicity_models', 'MICE_pipeline_lr_adj.py'),
        'cut': '# ========== Main Pipeline',
        'ethnicity': 'ethnicity_hfea',
        'published': 'analysis/Results_Adjusted_Frozen_26082026_nopartner',
    },
}


# ---------------------------------------------------------------- data

def load_cycle(cycle):
    """Cohort and covariates as the pipeline defines them.
    Returns (df, input_vars, auxiliary_vars, namespace)."""
    cfg = CYCLES[cycle]
    src = open(cfg['script']).read()
    src = src[:src.index(cfg['cut'])].replace('os.makedirs(', '(lambda *a, **k: None)(')
    ns = {'__file__': cfg['script'], '__name__': f'pipeline_{cycle}'}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src, cfg['script'], 'exec'), ns)
        if cycle == 'fresh':
            df = ns['df_filtered']
            # as in the fresh pipeline
            input_vars = mc.drop_constant_inputs(df, ns['input_vars'], OUTCOME)
            auxiliary = list(ns['AUXILIARY_VARS'])
        else:
            df = ns['load_and_filter_data'](ns['DATA_FILE'])
            input_vars = list(ns['INPUT_VARS'])
            auxiliary = []
    if cfg['ethnicity'] not in input_vars or any('artner' in v for v in input_vars):
        raise RuntimeError(f'{cycle}: unexpected covariates {input_vars}')
    if cycle == 'frozen':
        df = label_wfc_frozen(df)
    if df[CLINIC].isna().any():
        raise RuntimeError(f'{cycle}: missing clinic labels')
    if ENGLAND_ONLY:
        keep = ~df[CLINIC].isin(NON_ENGLAND_CLINICS)
        print(f'England only: dropping {int((~keep).sum())} cycles from {NON_ENGLAND_CLINICS}')
        df = df[keep].copy()
    return df, input_vars, auxiliary, ns


def label_wfc_frozen(df):
    """Label WFC frozen cycles, which arrive with Clinic = NaN (the HH frame has no
    Clinic column). Identified by 'tx' cycle ids plus a system_cycle_id."""
    df = df.copy()
    missing = df[CLINIC].isna()
    hh = df['cycle_id'].astype(str).str.startswith('tx') & df['system_cycle_id'].notna()
    if (missing & ~hh).any() or (hh & ~missing).any():
        raise RuntimeError('frozen: unlabelled clinics do not match the WFC signature')
    df.loc[missing, CLINIC] = 'WFC'
    print(f'Frozen: {int(missing.sum())} unlabelled cycles identified as WFC')
    return df


def impute(cycle, df, input_vars, auxiliary, out_dir):
    """Main-pipeline imputation with Clinic as an extra predictor."""
    reference_groups = dict(mc.REFERENCE_GROUPS)
    reference_groups[CLINIC] = CLINIC_REFERENCE
    df_prepared = mc.prepare_data_for_mice(df, input_vars + [CLINIC], OUTCOME,
                                           reference_groups=reference_groups,
                                           auxiliary_vars=auxiliary)
    print(f'Prepared data shape: {df_prepared.shape}')
    imputed = mc.perform_mice(df_prepared, reference_groups=reference_groups,
                              auxiliary_vars=auxiliary,
                              diagnostics_dir=out_dir, diagnostics_prefix=OUTCOME)
    if cycle == 'fresh':
        # as in the fresh pipeline
        with contextlib.redirect_stdout(io.StringIO()):
            mc.check_and_correct_illegal_protocol_trigger_combinations(imputed)
    return imputed


# ---------------------------------------------------------------- models

def fit_logistic(ns, X, y):
    import statsmodels.api as sm
    return sm.GLM(y, sm.add_constant(X, has_constant='add'), family=sm.families.Binomial()).fit()


def standardise_continuous(X):
    """z-score non-binary columns (helps glmer converge)."""
    X = X.copy()
    for c in X.columns:
        values = pd.unique(X[c].dropna())
        if not set(values) <= {0.0, 1.0}:
            X[c] = (X[c] - X[c].mean()) / X[c].std()
    return X


class _GlmerFit:
    """Just enough of a statsmodels result for mice_common.marginal_differences."""

    class _Model:
        @staticmethod
        def predict(beta, exog):
            return 1.0 / (1.0 + np.exp(-(np.asarray(exog, dtype=float) @ beta)))

    def __init__(self, params, cov):
        self.params = np.asarray(params, dtype=float)
        self._cov = np.asarray(cov, dtype=float)
        self.model = self._Model()

    def cov_params(self):
        return self._cov


def run_glmer(imputed, clinic_labels, clinic_cols, out_dir):
    """Fit glmer in R on each imputed dataset via CSV."""
    glmer_dir = os.path.join(out_dir, 'glmer')
    os.makedirs(glmer_dir, exist_ok=True)
    designs, paths = [], []
    for i, imp in enumerate(imputed):
        X = standardise_continuous(imp.drop(columns=clinic_cols + [OUTCOME]))
        names = {c: f'x{j + 1}' for j, c in enumerate(X.columns)}
        frame = X.rename(columns=names)
        frame.insert(0, 'clinic', clinic_labels.loc[imp.index].values)
        frame.insert(0, 'y', imp[OUTCOME].values)
        path = os.path.join(glmer_dir, f'imp{i + 1}.csv')
        frame.to_csv(path, index=False)
        designs.append(X)
        paths.append(path)

    proc = subprocess.run([RSCRIPT, R_SCRIPT] + paths, capture_output=True, text=True)
    print(proc.stdout)
    if proc.returncode != 0:
        raise RuntimeError(f'glmer failed:\n{proc.stderr}')

    fits = []
    for X, path in zip(designs, paths):
        stem = path[:-4]
        fixef = pd.read_csv(f'{stem}_fixef.csv')
        vcov = pd.read_csv(f'{stem}_vcov.csv', index_col=0)
        meta = pd.read_csv(f'{stem}_meta.csv').iloc[0]
        expected = ['(Intercept)'] + [f'x{j + 1}' for j in range(X.shape[1])]
        if list(fixef['term']) != expected:
            # glmer drops rank-deficient columns; the mapping would then be wrong
            raise RuntimeError(f'{stem}: fixed-effect terms do not match the design')
        fits.append({'X': X, 'params': fixef['estimate'].values,
                     'cov': vcov.values, 'meta': meta})
    return fits


# ---------------------------------------------------------------- pooling

def pool_logistic(ns, results_list, contrast_list):
    return mc.attach_marginal_differences(ns['combine_mi_results'](results_list), contrast_list)


def pool_glmer(fits, contrast_list):
    """Rubin-pool glmer fixed effects into the pipelines' results layout."""
    terms = ['const'] + list(fits[0]['X'].columns)
    rows = {}
    for j, term in enumerate(terms):
        est = [f['params'][j] for f in fits]
        se = [np.sqrt(f['cov'][j, j]) for f in fits]
        q, s, lo, hi, p = mc.pool_scalar(est, se)
        rows[term] = {'Coefficient': q, 'Std_Error': s, 'CI_Lower': lo, 'CI_Upper': hi,
                      'P_value': p, 'Odds_Ratio': np.exp(q),
                      'Odds_Ratio_CI_Lower': np.exp(lo), 'Odds_Ratio_CI_Upper': np.exp(hi)}
    return mc.attach_marginal_differences(pd.DataFrame.from_dict(rows, orient='index'),
                                          contrast_list)


def clinic_statistics(fits):
    """Clinic variance, ICC and median odds ratio, averaged across imputations."""
    var = np.array([f['meta']['clinic_variance'] for f in fits], dtype=float)
    icc = var / (var + np.pi ** 2 / 3)
    mor = np.exp(np.sqrt(2 * var) * 0.6745)
    messages = sorted({str(f['meta']['messages']) for f in fits
                       if isinstance(f['meta']['messages'], str) and f['meta']['messages']})
    return {
        'clinic_variance': var.mean(), 'clinic_variance_min': var.min(), 'clinic_variance_max': var.max(),
        'icc': icc.mean(), 'icc_min': icc.min(), 'icc_max': icc.max(),
        'median_or': mor.mean(), 'median_or_min': mor.min(), 'median_or_max': mor.max(),
        'n': int(fits[0]['meta']['n']), 'n_clinics': int(fits[0]['meta']['n_clinics']),
        'any_singular': bool(any(str(f['meta']['singular']).upper() == 'TRUE' for f in fits)),
        'glmer_messages': ' | '.join(messages),
    }


# ---------------------------------------------------------------- driver

def run_cycle(cycle):
    cfg = CYCLES[cycle]
    ethnicity = cfg['ethnicity']
    out_dir = os.path.join(OUTPUT_ROOT, cycle)
    os.makedirs(out_dir, exist_ok=True)
    print(f'\n{"=" * 80}\n{cycle.upper()}: live birth\n{"=" * 80}')

    df, input_vars, auxiliary, ns = load_cycle(cycle)
    print(f'Cohort: {len(df)} cycles; with outcome: {df[OUTCOME].notna().sum()}')
    print(f'Covariates: {input_vars}  (+ {CLINIC} in the imputation)')
    print(pd.crosstab(df.loc[df[OUTCOME].notna(), CLINIC],
                      df.loc[df[OUTCOME].notna(), ethnicity]).to_string())

    imputed = impute(cycle, df, input_vars, auxiliary, out_dir)
    clinic_cols = [c for c in imputed[0].columns if c.startswith(CLINIC + '_')]
    clinic_labels = df[CLINIC].astype(str)

    import statsmodels.api as sm
    res = {'a': ([], []), 'c': ([], [])}
    for imp in imputed:
        y = imp[OUTCOME]
        for key, X in (('a', imp.drop(columns=clinic_cols + [OUTCOME])),
                       ('c', imp.drop(columns=[OUTCOME]))):
            fit = fit_logistic(ns, X, y)
            res[key][0].append(fit)
            res[key][1].append(mc.marginal_differences(
                fit, sm.add_constant(X, has_constant='add'), ethnicity))

    fits = run_glmer(imputed, clinic_labels, clinic_cols, out_dir)
    contrasts_b = [mc.marginal_differences(_GlmerFit(f['params'], f['cov']),
                                           sm.add_constant(f['X'], has_constant='add'),
                                           ethnicity) for f in fits]

    pooled = {
        'a_no_clinic': pool_logistic(ns, *res['a']),
        'b_clinic_random_intercept': pool_glmer(fits, contrasts_b),
        'c_clinic_fixed_effects': pool_logistic(ns, *res['c']),
    }
    for name, table in pooled.items():
        table.to_csv(os.path.join(out_dir, f'{name}_{OUTCOME}.csv'))
    stats = clinic_statistics(fits)
    pd.Series(stats).to_csv(os.path.join(out_dir, 'clinic_random_effect.csv'), header=['value'])

    published_path = os.path.join(cfg['published'], f'LR_results_no_interactions_{OUTCOME}.csv')
    published = pd.read_csv(published_path, index_col=0) if os.path.exists(published_path) else None
    return pooled, stats, published


def fmt_or(r):
    p = '<0.001' if r['P_value'] < 0.001 else f"{r['P_value']:.3f}"
    return (f"{np.exp(r['Coefficient']):.2f} [{np.exp(r['CI_Lower']):.2f}, "
            f"{np.exp(r['CI_Upper']):.2f}] p={p}")


def fmt_rd(r):
    md = r.get('Marginal_Difference', np.nan)
    if pd.isna(md):
        return ''
    return f"{md:.3f} [{r['Marginal_Diff_CI_Lower']:.3f}, {r['Marginal_Diff_CI_Upper']:.3f}]"


def summary_table(all_results):
    rows = []
    published_label = 'Published (26 Aug, all UK)' if ENGLAND_ONLY else 'Published (26 Aug)'
    columns = [(published_label, 'published'), ('a: no clinic', 'a_no_clinic'),
               ('b: clinic random intercept', 'b_clinic_random_intercept'),
               ('c: clinic fixed effects', 'c_clinic_fixed_effects')]
    for cycle, (pooled, stats, published) in all_results.items():
        ethnicity = CYCLES[cycle]['ethnicity']
        tables = dict(pooled, published=published)
        for group in ETHNICITY_GROUPS:
            term = f'{ethnicity}_{group}'
            row = {'Cycle': cycle, 'Row': group}
            for label, key in columns:
                t = tables.get(key)
                ok = t is not None and term in t.index
                row[f'{label} OR [95% CI]'] = fmt_or(t.loc[term]) if ok else ''
                row[f'{label} RD [95% CI]'] = fmt_rd(t.loc[term]) if ok else ''
            rows.append(row)
        ref = pooled['b_clinic_random_intercept']
        white = ref['Reference_Value'].dropna()
        rows.append({'Cycle': cycle, 'Row': 'Clinic variance (mean [min, max] over imputations)',
                     'b: clinic random intercept OR [95% CI]':
                         f"{stats['clinic_variance']:.4f} [{stats['clinic_variance_min']:.4f}, {stats['clinic_variance_max']:.4f}]"})
        rows.append({'Cycle': cycle, 'Row': 'ICC',
                     'b: clinic random intercept OR [95% CI]':
                         f"{stats['icc']:.4f} [{stats['icc_min']:.4f}, {stats['icc_max']:.4f}]"})
        rows.append({'Cycle': cycle, 'Row': 'Median odds ratio',
                     'b: clinic random intercept OR [95% CI]':
                         f"{stats['median_or']:.3f} [{stats['median_or_min']:.3f}, {stats['median_or_max']:.3f}]"})
        rows.append({'Cycle': cycle, 'Row': f"N / clinics",
                     'b: clinic random intercept OR [95% CI]': f"{stats['n']} / {stats['n_clinics']}"})
        if len(white):
            rows.append({'Cycle': cycle, 'Row': 'White live-birth probability, average clinic',
                         'b: clinic random intercept OR [95% CI]':
                             f"{white.iloc[0]:.3f} [{ref['Reference_CI_Lower'].dropna().iloc[0]:.3f}, "
                             f"{ref['Reference_CI_Upper'].dropna().iloc[0]:.3f}]"})
        if stats['any_singular'] or stats['glmer_messages']:
            rows.append({'Cycle': cycle, 'Row': 'glmer notes',
                         'b: clinic random intercept OR [95% CI]':
                             f"singular={stats['any_singular']} {stats['glmer_messages']}"})
    table = pd.DataFrame(rows).fillna('')
    out = f'ClinicHierarchicalLiveBirth{SCOPE}{DATE}.csv'
    table.to_csv(out, index=False)
    print(f'\nSummary table written to: {out}')
    with pd.option_context('display.width', 250, 'display.max_colwidth', 45):
        print(table.to_string(index=False))


def main():
    global ENGLAND_ONLY, SCOPE, OUTPUT_ROOT
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument('--england-only', action='store_true',
                        help=f'drop the clinics outside England: {NON_ENGLAND_CLINICS}')
    args = parser.parse_args()
    if args.england_only:
        ENGLAND_ONLY, SCOPE = True, 'England'
        OUTPUT_ROOT = f'analysis/Results_Hierarchical_Clinic_England_{DATE}'

    if not os.path.exists(RSCRIPT):
        raise SystemExit(f'Rscript not found at {RSCRIPT}; set RSCRIPT')
    print(f'Output: {OUTPUT_ROOT}')
    all_results = {cycle: run_cycle(cycle) for cycle in CYCLES}
    summary_table(all_results)


if __name__ == '__main__':
    main()
