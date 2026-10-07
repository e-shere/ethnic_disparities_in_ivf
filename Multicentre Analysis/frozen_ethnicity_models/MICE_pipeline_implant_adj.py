#!/usr/bin/env python3
"""
Frozen cycles: ethnicity and implantation category, adjusted ordinal logistic
regression on MICE-imputed data.

Outcome: implant_cat (0 = no implantation, 1 = partial, 2 = full).
Covariates: age, BMI category, IMD decile, treatment year, protocol type, cause
of infertility, financing, embryos transferred, and partner ethnicity when
INCLUDE_PARTNER_ETHNICITY=1. Reference ethnicity: White. Also refitted with
each ethnicity x covariate interaction in turn.
Run via run_all_pipelines.sh.
"""

import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.multitest import multipletests
import warnings
from scipy.stats import t
import os
from datetime import datetime

warnings.filterwarnings('ignore')

# shared MICE and pooling helpers (analysis/mice_common.py)
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mice_common import (  # noqa: E402
    perform_mice,
    prepare_data_for_mice,
    apply_interactions,
    marginal_differences,
    attach_marginal_differences,
)

# ========== Configuration ==========
N_IMPUTATIONS = 5
# set by run_all_pipelines.sh
DATA_FILE = os.environ['FROZEN_DATA_PATH']

# 1 = restrict to couples whose partner ethnicity is one of the four groups and,
# in adjusted models, add it as a covariate
INCLUDE_PARTNER_ETHNICITY = os.environ['INCLUDE_PARTNER_ETHNICITY'].strip().lower() in ('1', 'true', 'yes')
print(f"Loading data from: {DATA_FILE}")
print(f"Include partner ethnicity: {INCLUDE_PARTNER_ETHNICITY}")
OUTPUT_DIR = 'analysis/Results_Adjusted_Frozen_{}_{}'.format(
    datetime.now().strftime("%d%m%Y"),
    'partner' if INCLUDE_PARTNER_ETHNICITY else 'nopartner'
)

ETHNICITIES_TO_KEEP = ["White", "Black", "South Asian", "East/Other Asian"]

INPUT_VARS = [
    'age',
    'bmi_cat',
    'imd_decile',
    'treat_year_adj',
    'protocol_type',
    'Inf Diagnosis New',
    'financing_method',
    'ethnicity_hfea',
    'embryos_transferred'
]

if INCLUDE_PARTNER_ETHNICITY:
    INPUT_VARS.append('partner_ethnicity_hfea')

OUTCOME_VAR = 'implant_cat'

INTERACTION_CONFIGS = [
    {'name': 'no_interactions', 'interactions': []},
    {'name': 'ethnicity_x_age', 'interactions': ['age']},
    {'name': 'ethnicity_x_bmi', 'interactions': ['bmi_cat']},
    {'name': 'ethnicity_x_imd', 'interactions': ['imd_decile']},
    {'name': 'ethnicity_x_protocol', 'interactions': ['protocol_type']},
    {'name': 'ethnicity_x_infdiag', 'interactions': ['Inf Diagnosis New']},
    {'name': 'ethnicity_x_financing', 'interactions': ['financing_method']},
    {'name': 'ethnicity_x_embryos', 'interactions': ['embryos_transferred']}
]


# ========== Helper Functions ==========

def load_and_filter_data(data_file):
    """Load frozen cycles, restrict to the analysis cohort, clean covariates and derive implant_cat."""
    print(f"Loading data from {data_file}...")
    df = pd.read_pickle(data_file)

    df_filtered = df[
        (df['ethnicity_hfea'].isin(ETHNICITIES_TO_KEEP)) &
        (df['age'] >= 18)
    ].copy()

    if INCLUDE_PARTNER_ETHNICITY:
        df_filtered = df_filtered[df_filtered['partner_ethnicity_hfea'].isin(ETHNICITIES_TO_KEEP)].copy()

    # years since 2005
    df_filtered['treat_year_adj'] = pd.to_datetime(df_filtered['start_date']).dt.year - 2005

    # implausible or unexpected values become missing and are left to MICE
    df_filtered.loc[df_filtered['bmi'] < 18, 'bmi'] = np.nan
    df_filtered.loc[df_filtered['bmi'] > 50, 'bmi'] = np.nan

    df_filtered['imd_decile'] = pd.to_numeric(df_filtered['imd_decile'], errors='coerce')

    df_filtered.loc[~df_filtered['financing_method'].isin(['NHS', 'Private']), 'financing_method'] = np.nan

    valid_protocols = ['HRT', 'HRT with Downregulation', 'Natural']
    df_filtered.loc[~df_filtered['protocol_type'].isin(valid_protocols), 'protocol_type'] = np.nan

    df_filtered.loc[df_filtered['embryos_transferred'] < 1, 'embryos_transferred'] = np.nan

    # -1 is the missing code in outcomes and coded predictors
    df_filtered = df_filtered.replace(-1, np.nan)

    def categorize_implant(row):
        if pd.isnull(row['implant_rate']):
            return np.nan
        elif row['implant_rate'] == 0:
            return 0  # no implant
        elif row['implant_rate'] < 1:
            return 1  # partial implant
        else:
            return 2  # full implant

    df_filtered['implant_cat'] = df_filtered.apply(categorize_implant, axis=1)

    print(f"Original shape: {df.shape}")
    print(f"Filtered shape: {df_filtered.shape}")
    print(f"\nEthnicity distribution:")
    print(df_filtered['ethnicity_hfea'].value_counts())
    print(f"\nPartner Ethnicity distribution:")
    print(df_filtered['partner_ethnicity_hfea'].value_counts())
    print(f"\nImplant category distribution:")
    print(df_filtered['implant_cat'].value_counts().sort_index())
    print(f"\nMissing values in key variables:")
    print(df_filtered[INPUT_VARS].isnull().sum())

    print(f"\nMissingness % in key variables (should be <50%):")
    for col in INPUT_VARS + [OUTCOME_VAR]:
        pct = df_filtered[col].isnull().mean() * 100
        print(f"{col}: {pct:.2f}%")

    return df_filtered


def ordinal_logistic_regression(df_imputed, outcome_var):
    """Fit a proportional-odds logit model to one imputed dataset.

    No constant: the thresholds act as intercepts.
    """
    X_vars = [col for col in df_imputed.columns if col != outcome_var]
    X = df_imputed[X_vars]
    y = df_imputed[outcome_var].round().astype(int)

    model = OrderedModel(y, X, distr='logit')
    results = model.fit(method='bfgs', disp=False)
    return results


def combine_mi_results(results_list):
    """Pool fits across imputations with Rubin's rules and Holm-adjust the p-values."""

    def format_p(p):
        return "<0.0001" if p < 0.0001 else f"{p:.4f}"

    n_imputations = len(results_list)
    coefs = [r.params for r in results_list]
    ses = [r.bse for r in results_list]

    coefs_df = pd.DataFrame(coefs)
    ses_df = pd.DataFrame(ses)

    Q_bar = coefs_df.mean()
    U_bar = (ses_df ** 2).mean()
    B = coefs_df.var(ddof=1)
    T_var = U_bar + (1 + 1/n_imputations) * B
    SE = np.sqrt(T_var)

    # Rubin (1987) df; B = 0 gives infinite df, stored as 1e6
    df_num = (1 + 1/n_imputations) * B
    df_denom = U_bar
    with np.errstate(divide='ignore', invalid='ignore'):
        df_values = (n_imputations - 1) * ((1 + df_denom / df_num) ** 2)
    df_values = df_values.replace([np.inf, -np.inf], np.nan).fillna(1e6)

    t_stats = Q_bar / SE
    p_values = 2 * (1 - t.cdf(np.abs(t_stats), df_values))

    # Holm over all coefficients except the thresholds (named like '0/1')
    p_values = pd.Series(p_values, index=Q_bar.index)
    threshold_params = [col for col in p_values.index if '/' in col]
    p_values_no_thresholds = p_values.drop(threshold_params, errors='ignore')

    if len(p_values_no_thresholds) > 0:
        _, p_corrected, _, _ = multipletests(p_values_no_thresholds, method='holm')
        p_values_corrected = pd.Series(p_corrected, index=p_values_no_thresholds.index)
        for param in threshold_params:
            if param in p_values.index:
                p_values_corrected = pd.concat([p_values_corrected, pd.Series([p_values[param]], index=[param])])
    else:
        p_values_corrected = p_values

    t_critical = t.ppf(0.975, df_values)
    ci_lower = Q_bar - t_critical * SE
    ci_upper = Q_bar + t_critical * SE

    odds_ratio = np.exp(Q_bar)
    odds_ratio_ci_lower = np.exp(ci_lower)
    odds_ratio_ci_upper = np.exp(ci_upper)

    # stars use the Holm-corrected p-values
    significance = []
    for idx in Q_bar.index:
        p = p_values_corrected.get(idx, 1.0)
        if p < 0.001:
            significance.append('***')
        elif p < 0.01:
            significance.append('**')
        elif p < 0.05:
            significance.append('*')
        else:
            significance.append('')

    p_values_fmt = p_values.apply(format_p)
    p_values_corrected_fmt = p_values_corrected.reindex(Q_bar.index).apply(format_p)

    results_df = pd.DataFrame({
        'Coefficient': Q_bar,
        'Std_Error': SE,
        'CI_Lower': ci_lower,
        'CI_Upper': ci_upper,
        'T_statistic': t_stats,
        'DF': df_values,
        'P_value': p_values,
        'P_value_formatted': p_values_fmt,
        'P_value_corrected': p_values_corrected.reindex(Q_bar.index),
        'P_value_corrected_formatted': p_values_corrected_fmt,
        'Odds_Ratio': odds_ratio,
        'Odds_Ratio_CI_Lower': odds_ratio_ci_lower,
        'Odds_Ratio_CI_Upper': odds_ratio_ci_upper,
        'Significance': significance
    })

    return results_df


# ========== Main Pipeline ==========

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Output directory: {OUTPUT_DIR}")

    df_filtered = load_and_filter_data(DATA_FILE)

    print(f'\n{"="*100}')
    print(f'ANALYZING OUTCOME: {OUTCOME_VAR}')
    print(f'{"="*100}')

    for config in INTERACTION_CONFIGS:
        print(f'\n{"-"*80}')
        print(f'MODEL: {config["name"]} for {OUTCOME_VAR}')
        print(f'{"-"*80}')

        df_prepared = prepare_data_for_mice(df_filtered, INPUT_VARS, OUTCOME_VAR)
        print(f'Prepared data shape: {df_prepared.shape}')

        imputed_datasets = perform_mice(df_prepared, n_imputations=N_IMPUTATIONS,
                                        diagnostics_dir=OUTPUT_DIR if config['name'] == 'no_interactions' else None,
                                        diagnostics_prefix=OUTCOME_VAR)
        print(f'MICE completed: {len(imputed_datasets)} datasets')

        if config['interactions']:
            imputed_datasets = apply_interactions(
                imputed_datasets, base='ethnicity_hfea',
                others=config['interactions'])
            print(f'Shape after adding interactions with {config["interactions"]}: {imputed_datasets[0].shape}')
        else:
            print('No interactions added')

        results_list = []
        contrast_list = []
        for i, imputed_df in enumerate(imputed_datasets):
            try:
                results = ordinal_logistic_regression(imputed_df, OUTCOME_VAR)
                results_list.append(results)
                if config['name'] == 'no_interactions':
                    try:
                        contrast_list.append(marginal_differences(
                            results,
                            imputed_df[[c for c in imputed_df.columns if c != OUTCOME_VAR]],
                            'ethnicity_hfea',
                            summary=lambda p: p[:, 2]))   # P(full implant)
                    except Exception as e:
                        print(f'  Imputation {i+1}: marginal difference failed - {str(e)}')
                print(f'  Imputation {i+1}: Success')
            except Exception as e:
                print(f'  Imputation {i+1}: Failed - {str(e)}')

        if len(results_list) == 0:
            print('No successful regressions. Skipping this configuration.')
            continue

        combined_results = attach_marginal_differences(
            combine_mi_results(results_list), contrast_list)
        print(combined_results.round(4))

        csv_name = os.path.join(OUTPUT_DIR, f'LR_results_{config["name"]}_{OUTCOME_VAR}.csv')
        combined_results.to_csv(csv_name, index=True)
        print(f'Results exported to: {csv_name}')

    print(f'\n{"="*100}')
    print(f'COMPLETED ALL MODELS FOR: {OUTCOME_VAR}')
    print(f'{"="*100}')

    print("\n\nOrdinal Logistic Regression Analysis Complete (Adjusted)!")
    print("\nModels run:")
    for i, config in enumerate(INTERACTION_CONFIGS, 1):
        if config['interactions']:
            desc = "ethnicity_hfea x " + ", ".join(config['interactions'])
        else:
            desc = "Baseline adjusted model"
        print(f"{i}. {config['name']} - {desc}")
    print(f"\nTotal: {len(INTERACTION_CONFIGS)} models generated")
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
