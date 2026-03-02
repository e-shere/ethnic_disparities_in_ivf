#!/usr/bin/env python3
"""
MICE Pipeline - Ordinal Logistic Regression (Unadjusted) for Frozen Cycles
Analyzes ethnicity effects on implantation category without adjustment covariates.

Outcome: implant_cat (ordinal: no implant=0, partial implant=1, full implant=2)
Predictor: Ethnicity HFEA only (reference: White)
"""

import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.multitest import multipletests
import warnings
from scipy.stats import t
import os
from datetime import datetime

warnings.filterwarnings('ignore')

# ========== Configuration ==========
N_IMPUTATIONS = 5
DATA_FILE = 'data/Frozen_AllClinics_27012026.pkl'
OUTPUT_DIR = 'analysis/Results_Unadjusted_Frozen_{}'.format(datetime.now().strftime("%d%m%Y"))

# Ethnicities to keep for analysis
ETHNICITIES_TO_KEEP = ["White", "Black", "South Asian", "East/Other Asian"]

# Input variables (unadjusted - ethnicity only)
INPUT_VARS = [
    'ethnicity_hfea',
]

# Outcome variable
OUTCOME_VAR = 'implant_cat'

# Reference groups for categorical variables
REFERENCE_GROUPS = {
    'ethnicity_hfea': 'White',
}


# ========== Helper Functions ==========

def load_and_filter_data(data_file):
    """Load frozen data and filter for analysis"""
    print(f"Loading data from {data_file}...")
    df = pd.read_pickle(data_file)

    # Filter for specific ethnicities and valid age
    df_filtered = df[
        (df['ethnicity_hfea'].isin(ETHNICITIES_TO_KEEP)) &
        (df['age'] >= 18)
    ].copy()

    # General cleaning: Replace -1 with NaN (handles missing outcomes and missing codes in predictors)
    df_filtered = df_filtered.replace(-1, np.nan)

    # Create implant_cat from implant_rate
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
    print(f"\nImplant category distribution:")
    print(df_filtered['implant_cat'].value_counts().sort_index())

    return df_filtered


def prepare_data_for_mice(df, input_vars, outcome_var):
    """Prepare data for MICE imputation with dummy encoding"""
    df_subset = df[input_vars + [outcome_var]].copy()

    for cat_var, ref_group in REFERENCE_GROUPS.items():
        if cat_var in df_subset.columns:
            dummies = pd.get_dummies(df_subset[cat_var], prefix=cat_var)
            ref_col = f'{cat_var}_{ref_group}'
            if ref_col in dummies.columns:
                dummies = dummies.drop(ref_col, axis=1)
            df_subset = pd.concat([df_subset.drop(cat_var, axis=1), dummies], axis=1)
            print(f'Reference group for {cat_var}: {ref_group}')

    for col in df_subset.columns:
        if col != outcome_var and df_subset[col].dtype == 'object':
            df_subset[col] = pd.to_numeric(df_subset[col], errors='coerce')

    df_subset = df_subset.dropna(subset=[outcome_var])
    return df_subset


def perform_mice(df_prepared, outcome_var, n_imputations=5):
    """Perform MICE imputation on predictors only, preserving outcome"""
    mice = IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        max_iter=10,
        random_state=42,
        skip_complete=True
    )

    X = df_prepared.drop(columns=[outcome_var])
    y = df_prepared[outcome_var]

    imputed_datasets = []
    for i in range(n_imputations):
        np.random.seed(42 + i)
        mice.random_state = 42 + i
        imputed_X = mice.fit_transform(X)
        imputed_df = pd.DataFrame(imputed_X, columns=X.columns, index=X.index)
        imputed_df[outcome_var] = y.values
        imputed_datasets.append(imputed_df)
    return imputed_datasets


def ordinal_logistic_regression(df_imputed, outcome_var):
    """Run ordinal logistic regression on imputed dataset"""
    X_vars = [col for col in df_imputed.columns if col != outcome_var]
    X = df_imputed[X_vars]
    y = df_imputed[outcome_var].round().astype(int)

    model = OrderedModel(y, X, distr='logit')
    results = model.fit(method='bfgs', disp=False)
    return results


def combine_mi_results(results_list):
    """Combine results from multiple imputations using Rubin's rules"""

    def format_p(p):
        return "<0.0001" if p < 0.0001 else f"{p:.4f}"

    n_imputations = len(results_list)
    coefs = [r.params for r in results_list]
    ses = [r.bse for r in results_list]

    coefs_df = pd.DataFrame(coefs)
    ses_df = pd.DataFrame(ses)

    # Rubin's Rules
    Q_bar = coefs_df.mean()
    U_bar = (ses_df ** 2).mean()
    B = coefs_df.var(ddof=1)
    T_var = U_bar + (1 + 1/n_imputations) * B
    SE = np.sqrt(T_var)

    # Degrees of freedom
    df_num = (1 + 1/n_imputations) * B
    df_denom = U_bar
    with np.errstate(divide='ignore', invalid='ignore'):
        df_values = (n_imputations - 1) * ((1 + df_denom / df_num) ** 2)
    df_values = df_values.replace([np.inf, -np.inf], np.nan).fillna(1e6)

    # t-statistic and p-values
    t_stats = Q_bar / SE
    p_values = 2 * (1 - t.cdf(np.abs(t_stats), df_values))

    # Holm-Bonferroni correction (excluding threshold parameters)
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

    # Confidence intervals
    t_critical = t.ppf(0.975, df_values)
    ci_lower = Q_bar - t_critical * SE
    ci_upper = Q_bar + t_critical * SE

    # Odds ratios
    odds_ratio = np.exp(Q_bar)
    odds_ratio_ci_lower = np.exp(ci_lower)
    odds_ratio_ci_upper = np.exp(ci_upper)

    # Significance stars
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
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Output directory: {OUTPUT_DIR}")

    # Load and filter data
    df_filtered = load_and_filter_data(DATA_FILE)

    print(f'\n{"="*100}')
    print(f'ANALYZING OUTCOME: {OUTCOME_VAR}')
    print(f'{"="*100}')

    print(f'\n{"-"*80}')
    print(f'MODEL: no_interactions (unadjusted) for {OUTCOME_VAR}')
    print(f'{"-"*80}')

    # Prepare data
    df_prepared = prepare_data_for_mice(df_filtered, INPUT_VARS, OUTCOME_VAR)
    print(f'Prepared data shape: {df_prepared.shape}')

    # Perform MICE imputation
    imputed_datasets = perform_mice(df_prepared, OUTCOME_VAR, n_imputations=N_IMPUTATIONS)
    print(f'MICE completed: {len(imputed_datasets)} datasets')

    # Run ordinal logistic regression on each imputed dataset
    results_list = []
    for i, imputed_df in enumerate(imputed_datasets):
        try:
            results = ordinal_logistic_regression(imputed_df, OUTCOME_VAR)
            results_list.append(results)
            print(f'  Imputation {i+1}: Success')
        except Exception as e:
            print(f'  Imputation {i+1}: Failed - {str(e)}')

    if len(results_list) == 0:
        print('No successful regressions.')
        return

    # Combine results
    combined_results = combine_mi_results(results_list)
    print(combined_results.round(4))

    # Export results
    csv_name = os.path.join(OUTPUT_DIR, f'LR_results_no_interactions_{OUTCOME_VAR}.csv')
    combined_results.to_csv(csv_name, index=True)
    print(f'Results exported to: {csv_name}')

    print(f'\n{"="*100}')
    print(f'COMPLETED: {OUTCOME_VAR}')
    print(f'{"="*100}')

    print("\n\nOrdinal Logistic Regression Analysis Complete (Unadjusted)!")
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
