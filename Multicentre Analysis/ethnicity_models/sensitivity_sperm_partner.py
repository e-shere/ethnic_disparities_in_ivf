#!/usr/bin/env python3
"""
Sensitivity analysis S2: partner-ethnicity models additionally adjusted for semen quality.

Fresh partner run (INCLUDE_PARTNER_ETHNICITY=1, AFC), no-interaction models, plus
log total motile count z-scored within data source (total count as an imputation
auxiliary). Standardised within source because WFC records the raw ejaculate
(total count median ~114 M) and TFP the prepared sample (~7-15 M). 'Sperm Motility %'
is not used: for WFC it holds motile concentration (M/ml).

Pipelines are executed from source up to their main loop. Writes per-outcome
results and a comparison with the main partner run.

    python analysis/ethnicity_models/sensitivity_sperm_partner.py
"""

import io
import os
import sys
import contextlib
from datetime import datetime

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# as the 26 Aug partner run
os.environ.setdefault('IVF_DATA_PATH', '/home/eshere/ai4ivf/data/UK_First_Fresh_04082026.pkl')
os.environ['INCLUDE_PARTNER_ETHNICITY'] = '1'
os.environ['OVARIAN_RESERVE_MARKER'] = 'afc'

OUTPUT_DIR = 'analysis/Results_Sensitivity_Sperm_Fresh_{}_afc_partner'.format(
    datetime.now().strftime("%d%m%Y"))

MAIN_PARTNER_DIR = 'analysis/Results_Adjusted_Fresh_26082026_afc_partner'

SPERM_COVARIATE = 'sperm_tmc_z'
SPERM_AUXILIARY = 'sperm_tsc_z'     # imputation only

EXPOSURE = 'Partner Ethnicity HFEA'

# outcome -> (source pipeline, regression function name, model kind)
OUTCOMES = {
    'fert_rate_ivf':  ('MICE_pipeline_lr_rates.py', 'linear_regression', 'linear'),
    'fert_rate_icsi': ('MICE_pipeline_lr_rates.py', 'linear_regression', 'linear'),
    'implant_cat':    ('MICE_pipeline_implant.py', 'ordinal_logistic_regression', 'ordinal'),
    'live_birth':     ('MICE_pipeline_lr.py', 'logistic_regression', 'logistic'),
}


def load_pipeline(script):
    """Execute a fresh pipeline up to its main loop and return its namespace."""
    path = os.path.join(HERE, script)
    src = open(path).read()
    cut = src.index('\nn_imputations = 5')
    src = src[:cut].replace('os.makedirs(', '(lambda *a, **k: None)(')
    ns = {'__file__': path, '__name__': 'pipeline_' + script}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src, path, 'exec'), ns)
    for name in ('df_filtered', 'input_vars', 'AUXILIARY_VARS', 'combine_mi_results',
                 'prepare_data_for_mice', 'perform_mice', 'drop_constant_inputs',
                 'check_and_correct_illegal_protocol_trigger_combinations',
                 'marginal_differences', 'attach_marginal_differences'):
        if name not in ns:
            raise RuntimeError(f'{script}: expected {name!r} before the main loop')
    if EXPOSURE not in ns['input_vars']:
        raise RuntimeError(f'{script}: partner ethnicity is not a covariate; check the flags')
    return ns


def add_sperm_covariates(df):
    """log1p(count), z-scored within source; log1p because zero counts are real.
    Returns (df copy, source)."""
    df = df.copy()
    source = np.where(df['Clinic'] == 'WFC', 'WFC', 'TFP')
    for raw, new in (('Sperm Motility', SPERM_COVARIATE), ('Sperm Total Count', SPERM_AUXILIARY)):
        x = pd.to_numeric(df[raw], errors='coerce')
        x = x.where(x >= 0)                            # -1 = missing
        logx = np.log1p(x)
        grp = logx.groupby(source)
        df[new] = (logx - grp.transform('mean')) / grp.transform('std')
    return df, source


def describe_sperm(df, source):
    """Print sperm covariate coverage by source and partner ethnicity."""
    t = pd.DataFrame({'source': source, 'partner': df[EXPOSURE],
                      'tmc': df[SPERM_COVARIATE].notna(), 'tsc': df[SPERM_AUXILIARY].notna()})
    summary = t.groupby(['source', 'partner']).agg(
        cycles=('tmc', 'size'), with_motile_count=('tmc', 'sum'), with_total_count=('tsc', 'sum'))
    print('Sperm data coverage (missing values are imputed):')
    print(summary.to_string())


def run_outcome(outcome, ns, regression_name, kind):
    """No-interaction model for one outcome, with the sperm covariate added."""
    df = ns['df_filtered']
    input_vars = ns['input_vars'] + [SPERM_COVARIATE]
    auxiliary = list(ns['AUXILIARY_VARS']) + [SPERM_AUXILIARY]
    regression = ns[regression_name]

    df_prepared = ns['prepare_data_for_mice'](
        df, ns['drop_constant_inputs'](df, input_vars, outcome),
        outcome, auxiliary_vars=auxiliary)
    print(f'Prepared data shape: {df_prepared.shape}')

    imputed_datasets = ns['perform_mice'](df_prepared, auxiliary_vars=auxiliary,
                                          diagnostics_dir=OUTPUT_DIR,
                                          diagnostics_prefix=outcome)
    ns['check_and_correct_illegal_protocol_trigger_combinations'](imputed_datasets)

    sm = ns['sm']
    results_list, contrast_list = [], []
    for i, imputed_df in enumerate(imputed_datasets):
        try:
            results = regression(imputed_df, outcome)
            results_list.append(results)
            X = imputed_df[[c for c in imputed_df.columns if c != outcome]]
            try:
                if kind == 'ordinal':
                    # OrderedModel has no constant; P(full implant) as in the main pipeline
                    contrast_list.append(ns['marginal_differences'](
                        results, X, EXPOSURE, summary=lambda p: p[:, 2]))
                else:
                    contrast_list.append(ns['marginal_differences'](
                        results, sm.add_constant(X), EXPOSURE))
            except Exception as e:
                print(f'  Imputation {i+1}: marginal difference failed - {e}')
            print(f'  Imputation {i+1}: Success')
        except Exception as e:
            print(f'  Imputation {i+1}: Failed - {e}')

    if not results_list:
        print('No successful regressions.')
        return None

    combined = ns['attach_marginal_differences'](
        ns['combine_mi_results'](results_list), contrast_list)
    csv_name = os.path.join(OUTPUT_DIR, f'LR_results_no_interactions_{outcome}.csv')
    combined.to_csv(csv_name, index=True)
    print(f'Results exported to: {csv_name}')
    return combined


def comparison_table(results):
    """Partner-ethnicity estimates with and without sperm adjustment, plus the sperm term."""
    rows = []
    for outcome, (_, _, kind) in OUTCOMES.items():
        sens = results.get(outcome)
        main_file = os.path.join(MAIN_PARTNER_DIR, f'LR_results_no_interactions_{outcome}.csv')
        main = pd.read_csv(main_file, index_col=0) if os.path.exists(main_file) else None
        ratio = kind != 'linear'
        terms = [t for t in (sens.index if sens is not None else []) if t.startswith(EXPOSURE + '_')]
        for term in terms + [SPERM_COVARIATE]:
            row = {'Outcome': outcome, 'Term': term.replace(EXPOSURE + '_', 'Partner ')}
            for label, frame in (('Main', main), ('Sperm-adjusted', sens)):
                if frame is None or term not in frame.index:
                    row[f'{label} estimate [95% CI]'] = ''
                    row[f'{label} p'] = ''
                    row[f'{label} marginal diff [95% CI]'] = ''
                    continue
                r = frame.loc[term]
                f = np.exp if ratio else (lambda v: v)
                d = 2 if ratio else 3
                row[f'{label} estimate [95% CI]'] = (
                    f"{f(r['Coefficient']):.{d}f} [{f(r['CI_Lower']):.{d}f}, {f(r['CI_Upper']):.{d}f}]")
                row[f'{label} p'] = '<0.001' if r['P_value'] < 0.001 else f"{r['P_value']:.3f}"
                md = r.get('Marginal_Difference', np.nan)
                row[f'{label} marginal diff [95% CI]'] = '' if pd.isna(md) else (
                    f"{md:.3f} [{r['Marginal_Diff_CI_Lower']:.3f}, {r['Marginal_Diff_CI_Upper']:.3f}]")
            rows.append(row)
    table = pd.DataFrame(rows)
    out = f"PartnerEthnicitySpermSensitivity{datetime.now().strftime('%d%m%Y')}_afc_partner.csv"
    table.to_csv(out, index=False)
    print(f'\nComparison table written to: {out}')
    print(table.to_string(index=False))


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f'Output: {OUTPUT_DIR}')
    print(f'Dataset: {os.environ["IVF_DATA_PATH"]}')

    pipelines, results = {}, {}
    for outcome, (script, regression_name, kind) in OUTCOMES.items():
        if script not in pipelines:
            ns = load_pipeline(script)
            ns['df_filtered'], source = add_sperm_covariates(ns['df_filtered'])
            print(f'\nLoaded {script}: cohort {len(ns["df_filtered"])} cycles')
            describe_sperm(ns['df_filtered'], source)
            pipelines[script] = ns
        print(f'\n{"=" * 80}\nOUTCOME: {outcome}  ({kind}, from {script})\n{"=" * 80}')
        results[outcome] = run_outcome(outcome, pipelines[script], regression_name, kind)

    comparison_table(results)


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(HERE))
    main()
