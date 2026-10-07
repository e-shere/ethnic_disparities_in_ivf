#!/usr/bin/env python
"""
Adjusted logistic regression of fresh-cycle pregnancy outcomes (biochemical,
clinical, miscarriage, live birth) on ethnicity. Covariates are multiply
imputed (MICE) and estimates pooled with Rubin's rules; the baseline model is
refitted with ethnicity x covariate interactions.

Launched by run_all_pipelines.sh, which sets IVF_DATA_PATH,
INCLUDE_PARTNER_ETHNICITY and OVARIAN_RESERVE_MARKER.
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime

# restricts the cohort to couples whose partner is also in the four groups;
# adjusted models also add partner ethnicity as a covariate
INCLUDE_PARTNER_ETHNICITY = os.environ['INCLUDE_PARTNER_ETHNICITY'].strip().lower() in ('1', 'true', 'yes')
print(f"Include partner ethnicity: {INCLUDE_PARTNER_ETHNICITY}")

# ovarian reserve marker: 'afc' (final_afc_total) or 'amh' (adj_amh)
OVARIAN_RESERVE_MARKER = os.environ['OVARIAN_RESERVE_MARKER'].strip().lower()
if OVARIAN_RESERVE_MARKER not in ('afc', 'amh'):
    raise ValueError(f"OVARIAN_RESERVE_MARKER must be 'afc' or 'amh', got {OVARIAN_RESERVE_MARKER!r}")
RESERVE_VAR = 'final_afc_total' if OVARIAN_RESERVE_MARKER == 'afc' else 'adj_amh'
# the unused reserve marker still helps impute the other (r ~0.64, and AMH is
# recorded for a quarter of cycles missing AFC); imputation only, perform_mice
# drops it before the regression
AUXILIARY_VARS = ['adj_amh'] if OVARIAN_RESERVE_MARKER == 'afc' else ['final_afc_total']
print(f"Ovarian reserve marker: {OVARIAN_RESERVE_MARKER} ({RESERVE_VAR})")

OUTPUT_DIR = 'analysis/Results_Adjusted_Fresh_{}_{}_{}'.format(
    datetime.now().strftime("%d%m%Y"),
    OVARIAN_RESERVE_MARKER,
    'partner' if INCLUDE_PARTNER_ETHNICITY else 'nopartner'
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Libraries imported successfully!")
print(f"Pandas version: {pd.__version__}")
print(f"NumPy version: {np.__version__}")


import sys
import numpy
print("Python executable:", sys.executable)
print("NumPy version:", numpy.__version__)


import pickle
import warnings


DATA_PATH = os.environ['IVF_DATA_PATH']
print(f"Loading data from: {DATA_PATH}")
df = pd.read_pickle(DATA_PATH)
print("Data loaded successfully using pd.read_pickle!")


# cohort: the four ethnic groups, age 18+
ethnicities_to_keep = ["White", "Black", "South Asian", "East/Other Asian"]
df_filtered = df[
    (df['Ethnicity HFEA'].isin(ethnicities_to_keep)) & 
    (df['Age at Egg Collection'] >= 18)
]

if INCLUDE_PARTNER_ETHNICITY:
    df_filtered = df_filtered[df_filtered['Partner Ethnicity HFEA'].isin(ethnicities_to_keep)].copy()
else:
    df_filtered = df_filtered.copy()

print("Filtered dataset shape:", df_filtered.shape)
print("\nEthnicity distribution:")
print(df_filtered['Ethnicity HFEA'].value_counts())
if INCLUDE_PARTNER_ETHNICITY:
    print(f"\nPartner Ethnicity distribution:")
    print(df_filtered['Partner Ethnicity HFEA'].value_counts())
print("\nAge at Egg Collection summary:")
print(df_filtered['Age at Egg Collection'].describe())


# implausible values to missing
df_filtered.loc[df_filtered['BMI'] < 18, 'BMI'] = np.nan
df_filtered.loc[df_filtered['BMI'] > 50, 'BMI'] = np.nan

# AFC valid at >= 1, AMH at >= 0; both are cleaned as the unused one is an
# imputation auxiliary
df_filtered.loc[df_filtered['final_afc_total'] < 1, 'final_afc_total'] = np.nan
df_filtered.loc[df_filtered['adj_amh'] < 0, 'adj_amh'] = np.nan

df_filtered.loc[df_filtered['os_init_dose'] < 75, 'os_init_dose'] = np.nan
df_filtered.loc[df_filtered['os_init_dose'] > 450, 'os_init_dose'] = np.nan

# NONE / EXCLUDE codes mean missing
df_filtered.loc[df_filtered['protocol_map'] == 'NONE', 'protocol_map'] = np.nan
df_filtered.loc[df_filtered['protocol_map'] == 'EXCLUDE', 'protocol_map'] = np.nan
df_filtered.loc[df_filtered['trigger_map'] == 'NONE', 'trigger_map'] = np.nan

df_filtered.loc[~df_filtered['Financing Method'].isin(['NHS', 'Private']), 'Financing Method'] = np.nan

# non-integer IMD deciles to missing
df_filtered['imd_decile'] = pd.to_numeric(df_filtered['imd_decile'], errors='coerce').apply(lambda x: int(x) if pd.notnull(x) and float(x).is_integer() else np.nan)
print("Dataset shape after filtering:", df_filtered.shape)
print("\nMissing values after filtering:")
print(df_filtered[['BMI', 'final_afc_total', 'imd_decile', 'os_init_dose', 'protocol_map', 'trigger_map', 'Financing Method', 'Year of Treatment', 'Inf Diagnosis New', 'adj_amh', 'single_transfer_embryo_quality']].isnull().sum())


# -1 is the HFEA missing-value code
df_filtered = df_filtered.replace(-1, np.nan)


# years since 2005
df_filtered['treat_year_adj'] = df_filtered['Year of Treatment'] - 2005;


print(df_filtered['best_transfer_quality'].value_counts())
print(df_filtered['best_transfer_quality'].unique())


print('Total columns in df_filtered:', len(df_filtered.columns))
print('\nAll column names:')
for i, col in enumerate(df_filtered.columns, 1):
    print(f'{i:3d}. {col}')


print("Examining 'No. Eggs Collected' data:")
print(f"Min value: {df_filtered['No. Eggs Collected'].min()}")
print(f"Max value: {df_filtered['No. Eggs Collected'].max()}")
print(f"Number of zero values: {(df_filtered['No. Eggs Collected'] == 0).sum()}")
print(f"Number of NaN values: {df_filtered['No. Eggs Collected'].isna().sum()}")

# +1 because some cycles collect zero eggs
df_filtered['log_eggs_collected'] = np.log(df_filtered['No. Eggs Collected'] + 1)

print(f"\nLog transformation created:")
print(f"Min log value: {df_filtered['log_eggs_collected'].min()}")
print(f"Max log value: {df_filtered['log_eggs_collected'].max()}")
print(f"Number of NaN values in log: {df_filtered['log_eggs_collected'].isna().sum()}")


import pandas as pd
import numpy as np

input_vars = [
    'Age at Egg Collection',
    'BMI_Category',
    RESERVE_VAR,
    'Ethnicity HFEA',
    'Inf Diagnosis New',
    'imd_decile',
    'Financing Method',
    'protocol_map',
    'treat_year_adj',
    'treatment_mapping',
    'trigger_map',
    'best_transfer_quality',
    'No. Embryos Transferred',
    'log_eggs_collected'
]

if INCLUDE_PARTNER_ETHNICITY:
    input_vars.append('Partner Ethnicity HFEA')
print(f"Model covariates ({len(input_vars)}): {input_vars}")

outcome_vars = [
    'biochem_preg',
    'clinical_preg',
    'miscarriage',
    'live_birth',
]


import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import warnings
from scipy.stats import t

warnings.filterwarnings('ignore')

# shared MICE and pooling helpers (analysis/mice_common.py)
import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mice_common import (  # noqa: E402
    perform_mice,
    prepare_data_for_mice,
    apply_interactions,
    check_and_correct_illegal_protocol_trigger_combinations,
    drop_constant_inputs,
    marginal_differences,
    attach_marginal_differences,
)


# ---- helpers


def logistic_regression(df_imputed, outcome_var):
    X_vars = [col for col in df_imputed.columns if col != outcome_var]
    X = sm.add_constant(df_imputed[X_vars])
    y = df_imputed[outcome_var]
    model = sm.GLM(y, X, family=sm.families.Binomial())
    results = model.fit()
    return results

def combine_mi_results(results_list):
    """
    Pool per-imputation fits with Rubin's rules into one results table.

    P-values and 95% CIs are t-based on Rubin's df; Holm adjustment is across all
    non-intercept terms. For log_eggs_collected the OR per extra egg is reported
    at a baseline of 10 eggs.
    """
    def format_p(p):
        return "<0.0001" if p < 0.0001 else f"{p:.4f}"

    n_imputations = len(results_list)
    coefs = [r.params for r in results_list]
    ses = [r.bse for r in results_list]

    coefs_df = pd.DataFrame(coefs)
    ses_df = pd.DataFrame(ses)

    # Rubin's rules: U_bar within-, B between-imputation variance
    Q_bar = coefs_df.mean()
    U_bar = (ses_df ** 2).mean()
    B = coefs_df.var(ddof=1)
    T_var = U_bar + (1 + 1/n_imputations) * B
    SE = np.sqrt(T_var)

    # Rubin's df; infinite when B == 0, so fall back to a large value
    df_num = (1 + 1/n_imputations) * B
    df_denom = U_bar
    with np.errstate(divide='ignore', invalid='ignore'):
        df_values = (n_imputations - 1) * ((1 + df_denom / df_num) ** 2)

    df_values = df_values.replace([np.inf, -np.inf], np.nan).fillna(1e6)

    t_stats = Q_bar / SE
    p_values = 2 * (1 - t.cdf(np.abs(t_stats), df_values))

    # Holm across all non-intercept terms
    p_values = pd.Series(p_values, index=Q_bar.index)
    p_values_no_intercept = p_values[p_values.index != 'const']

    if len(p_values_no_intercept) > 0:
        _, p_corrected, _, _ = multipletests(p_values_no_intercept, method='holm')
        p_values_corrected = pd.Series(p_corrected, index=p_values_no_intercept.index)
        p_values_corrected = pd.concat([pd.Series([p_values['const']], index=['const']), p_values_corrected])
    else:
        p_values_corrected = p_values

    t_critical = t.ppf(0.975, df_values)
    ci_lower = Q_bar - t_critical * SE
    ci_upper = Q_bar + t_critical * SE

    odds_ratio = np.exp(Q_bar)
    odds_ratio_ci_lower = np.exp(ci_lower)
    odds_ratio_ci_upper = np.exp(ci_upper)

    log_eggs_effect_1_egg = pd.Series(index=Q_bar.index, dtype=float)
    log_eggs_effect_1_egg_ci_lower = pd.Series(index=Q_bar.index, dtype=float)
    log_eggs_effect_1_egg_ci_upper = pd.Series(index=Q_bar.index, dtype=float)
    
    if 'log_eggs_collected' in Q_bar.index:
        # OR for one extra egg depends on the baseline count since the covariate is
        # log(eggs + 1); evaluated at 10 eggs, an assumed typical value
        reference_eggs = 10
        log_change_1_egg = np.log((reference_eggs + 1 + 1) / (reference_eggs + 1))
        
        coef_log_eggs = Q_bar['log_eggs_collected']
        se_log_eggs = SE['log_eggs_collected']
        df_log_eggs = df_values['log_eggs_collected']
        t_crit_log_eggs = t.ppf(0.975, df_log_eggs)
        
        log_eggs_effect_1_egg['log_eggs_collected'] = np.exp(coef_log_eggs * log_change_1_egg)
        
        ci_lower_1_egg = (coef_log_eggs - t_crit_log_eggs * se_log_eggs) * log_change_1_egg
        ci_upper_1_egg = (coef_log_eggs + t_crit_log_eggs * se_log_eggs) * log_change_1_egg
        log_eggs_effect_1_egg_ci_lower['log_eggs_collected'] = np.exp(ci_lower_1_egg)
        log_eggs_effect_1_egg_ci_upper['log_eggs_collected'] = np.exp(ci_upper_1_egg)

    # stars use the Holm-adjusted p-values
    significance = []
    for p in p_values_corrected:
        if p < 0.001:
            significance.append('***')
        elif p < 0.01:
            significance.append('**')
        elif p < 0.05:
            significance.append('*')
        else:
            significance.append('')

    p_values_fmt = p_values.apply(format_p)
    p_values_corrected_fmt = p_values_corrected.apply(format_p)

    results_df = pd.DataFrame({
        'Coefficient': Q_bar,
        'Std_Error': SE,
        'CI_Lower': ci_lower,
        'CI_Upper': ci_upper,
        'T_statistic': t_stats,
        'DF': df_values,
        'P_value': p_values,
        'P_value_formatted': p_values_fmt,
        'P_value_corrected': p_values_corrected,
        'P_value_corrected_formatted': p_values_corrected_fmt,
        'Odds_Ratio': odds_ratio,
        'Odds_Ratio_CI_Lower': odds_ratio_ci_lower,
        'Odds_Ratio_CI_Upper': odds_ratio_ci_upper,
        'Odds_Ratio_per_1_Egg_Increase': log_eggs_effect_1_egg,
        'OR_1_Egg_CI_Lower': log_eggs_effect_1_egg_ci_lower,
        'OR_1_Egg_CI_Upper': log_eggs_effect_1_egg_ci_upper,
        'Significance': significance
    })

    return results_df


# ---- main pipeline
n_imputations = 5

# each interaction model adds ethnicity x one covariate to the baseline
interaction_configs = [
    {'name': 'no_interactions', 'interactions': []},
    {'name': 'ethnicity_x_age', 'interactions': ['Age at Egg Collection']},
    {'name': 'ethnicity_x_bmi', 'interactions': ['BMI_Category']},
    {'name': 'ethnicity_x_imd', 'interactions': ['imd_decile']},
    {'name': 'ethnicity_x_trigger', 'interactions': ['trigger_map']},
    {'name': 'ethnicity_x_infdiag', 'interactions': ['Inf Diagnosis New']},
    {'name': 'ethnicity_x_financing', 'interactions': ['Financing Method']}
]

for outcome in outcome_vars:
    print(f'\n{"="*100}')
    print(f'ANALYZING OUTCOME: {outcome}')
    print(f'{"="*100}')
    
    if outcome not in df_filtered.columns:
        print(f'Outcome {outcome} not found in data. Skipping...')
        continue
    
    for config in interaction_configs:
        print(f'\n{"-"*80}')
        print(f'MODEL: {config["name"]} for {outcome}')
        print(f'{"-"*80}')
        
        df_prepared = prepare_data_for_mice(
            df_filtered, drop_constant_inputs(df_filtered, input_vars, outcome),
            outcome, auxiliary_vars=AUXILIARY_VARS)

        print(f'Prepared data shape: {df_prepared.shape}')

        # MICE diagnostics are written once per outcome, from the baseline model
        imputed_datasets = perform_mice(df_prepared, n_imputations=n_imputations,
                                        auxiliary_vars=AUXILIARY_VARS,
                                        diagnostics_dir=OUTPUT_DIR if config['name'] == 'no_interactions' else None,
                                        diagnostics_prefix=outcome)
        print(f'MICE completed: {len(imputed_datasets)} datasets')

        # a long protocol cannot use a GnRH trigger; imputed ones are recoded to hCG
        check_and_correct_illegal_protocol_trigger_combinations(imputed_datasets)

        if config['interactions']:
            imputed_datasets = apply_interactions(
                imputed_datasets, base='Ethnicity HFEA',
                others=config['interactions'])
            print(f'Shape after adding interactions with {config["interactions"]}: {imputed_datasets[0].shape}')
        else:
            print('No interactions added')
        
        results_list = []
        contrast_list = []
        for i, imputed_df in enumerate(imputed_datasets):
            try:
                results = logistic_regression(imputed_df, outcome)
                results_list.append(results)
                if config['name'] == 'no_interactions':
                    try:
                        contrast_list.append(marginal_differences(
                            results,
                            sm.add_constant(imputed_df[[c for c in imputed_df.columns if c != outcome]]),
                            'Ethnicity HFEA'))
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
        
        outcome_clean = outcome.replace(" ", "_").replace(".", "")
        csv_name = os.path.join(OUTPUT_DIR, f'LR_results_{config["name"]}_{outcome_clean}.csv')
        combined_results.to_csv(csv_name, index=True)
        print(f'Results exported to: {csv_name}')
        
    print(f'\n{"="*100}')
    print(f'COMPLETED ALL MODELS FOR: {outcome}')
    print(f'{"="*100}')

print("Logistic Regression Analysis Complete!")
print("\nLogistic regression models run for each binary outcome:")
for i, config in enumerate(interaction_configs, 1):
    base_var = config.get('base', 'Ethnicity HFEA')
    if config['interactions']:
        desc = f"{base_var} × " + ", ".join(config['interactions'])
    else:
        desc = "Baseline model with no interactions"
    print(f"{i}. {config['name']} - {desc}")
print(f"\nTotal: {len(interaction_configs)} models × {len(outcome_vars)} outcomes = {len(interaction_configs) * len(outcome_vars)} CSV files generated")
print("Results include odds ratios and 95% confidence intervals for binary outcomes")

print("All logistic regression models completed successfully!")

