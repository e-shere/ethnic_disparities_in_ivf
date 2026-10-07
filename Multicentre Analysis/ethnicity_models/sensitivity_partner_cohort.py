#!/usr/bin/env python3
"""
Sensitivity analysis D: partner-restricted cohort, *without* partner ethnicity in the model.

Separates cohort restriction from partner adjustment (fresh, no-interaction models):
  A  full cohort,    no partner covariate        (main models)
  D  partner cohort, no partner covariate        (this script)
  B  partner cohort, partner covariate           (INCLUDE_PARTNER_ETHNICITY=1)
  C  partner cohort, partner covariate + sperm   (sensitivity_sperm_partner.py)
Pipelines loaded via sensitivity_sperm_partner.load_pipeline. Writes per-outcome
results and a comparison table across A, D, B, C.

    python analysis/ethnicity_models/sensitivity_partner_cohort.py
"""

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

# import sets the partner-run flags (partner cohort, AFC) and dataset path
from sensitivity_sperm_partner import load_pipeline, OUTCOMES  # noqa: E402

PARTNER = 'Partner Ethnicity HFEA'
EXPOSURE = 'Ethnicity HFEA'

OUTPUT_DIR = 'analysis/Results_Sensitivity_PartnerCohort_Fresh_{}_afc_partner'.format(
    datetime.now().strftime("%d%m%Y"))

COMPARISON_RUNS = {
    'A original': 'analysis/Results_Adjusted_Fresh_26082026_afc_nopartner',
    'D partner cohort': OUTPUT_DIR,
    'B + partner': 'analysis/Results_Adjusted_Fresh_26082026_afc_partner',
    'C + partner + sperm': 'analysis/Results_Sensitivity_Sperm_Fresh_29092026_afc_partner',
}


def run_outcome(outcome, ns, regression_name, kind):
    """No-interaction model for one outcome, without partner ethnicity."""
    df = ns['df_filtered']
    input_vars = [v for v in ns['input_vars'] if v != PARTNER]
    auxiliary = list(ns['AUXILIARY_VARS'])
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


def comparison_table():
    """Patient-ethnicity estimates across runs A, D, B, C."""
    rows = []
    for outcome, (_, _, kind) in OUTCOMES.items():
        ratio = kind != 'linear'
        f = np.exp if ratio else (lambda v: v)
        d = 2 if ratio else 3
        for group in ['Black', 'East/Other Asian', 'South Asian']:
            term = f'{EXPOSURE}_{group}'
            row = {'Outcome': outcome, 'Patient': group}
            for label, run_dir in COMPARISON_RUNS.items():
                path = os.path.join(run_dir, f'LR_results_no_interactions_{outcome}.csv')
                if not os.path.exists(path):
                    row[label] = ''
                    continue
                frame = pd.read_csv(path, index_col=0)
                if term not in frame.index:
                    row[label] = ''
                    continue
                r = frame.loc[term]
                p = '<0.001' if r['P_value'] < 0.001 else f"{r['P_value']:.3f}"
                row[label] = (f"{f(r['Coefficient']):.{d}f} "
                              f"[{f(r['CI_Lower']):.{d}f}, {f(r['CI_Upper']):.{d}f}] p={p}")
                md = r.get('Marginal_Difference', np.nan)
                row[f'{label} marginal diff'] = '' if pd.isna(md) else (
                    f"{md:.3f} [{r['Marginal_Diff_CI_Lower']:.3f}, {r['Marginal_Diff_CI_Upper']:.3f}]")
            rows.append(row)
    table = pd.DataFrame(rows)
    out = f"PatientEthnicityPartnerCohortSensitivity{datetime.now().strftime('%d%m%Y')}_afc.csv"
    table.to_csv(out, index=False)
    print(f'\nComparison table written to: {out}')
    print(table[['Outcome', 'Patient'] + list(COMPARISON_RUNS)].to_string(index=False))


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f'Output: {OUTPUT_DIR}')
    print(f'Dataset: {os.environ["IVF_DATA_PATH"]}')

    pipelines = {}
    for outcome, (script, regression_name, kind) in OUTCOMES.items():
        if script not in pipelines:
            pipelines[script] = load_pipeline(script)
            print(f'\nLoaded {script}: cohort {len(pipelines[script]["df_filtered"])} cycles')
        print(f'\n{"=" * 80}\nOUTCOME: {outcome}  ({kind}, from {script})\n{"=" * 80}')
        run_outcome(outcome, pipelines[script], regression_name, kind)

    comparison_table()


if __name__ == '__main__':
    main()
