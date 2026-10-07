#!/usr/bin/env python
"""
Fresh cycles: ordinal logistic regression of implantation (none / partial / full) on
ethnicity, adjusted for patient and treatment covariates, pooled over MICE imputations.

Launched by analysis/ethnicity_models/run_all_pipelines.sh, which sets IVF_DATA_PATH,
INCLUDE_PARTNER_ETHNICITY and OVARIAN_RESERVE_MARKER. Results are written to
analysis/Results_Adjusted_Fresh_<DDMMYYYY>_<marker>_<partner|nopartner>/.
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime

# If set, keep only couples whose partner is also in one of the four groups and, in
# the adjusted models, add partner ethnicity as a covariate.
INCLUDE_PARTNER_ETHNICITY = os.environ['INCLUDE_PARTNER_ETHNICITY'].strip().lower() in ('1', 'true', 'yes')
print(f"Include partner ethnicity: {INCLUDE_PARTNER_ETHNICITY}")

# 'afc' (final_afc_total) or 'amh' (adj_amh)
OVARIAN_RESERVE_MARKER = os.environ['OVARIAN_RESERVE_MARKER'].strip().lower()
if OVARIAN_RESERVE_MARKER not in ('afc', 'amh'):
    raise ValueError(f"OVARIAN_RESERVE_MARKER must be 'afc' or 'amh', got {OVARIAN_RESERVE_MARKER!r}")
RESERVE_VAR = 'final_afc_total' if OVARIAN_RESERVE_MARKER == 'afc' else 'adj_amh'
# The other marker is an imputation auxiliary only (r ~0.64 with the chosen one; AMH is
# recorded for a quarter of cycles missing AFC). perform_mice drops it before fitting.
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


# four ethnic groups, adults only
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
print("\nAge at Egg Collection summary:")
print(df_filtered['Age at Egg Collection'].describe())

if INCLUDE_PARTNER_ETHNICITY:
    print(f"\nPartner Ethnicity distribution:")
    print(df_filtered['Partner Ethnicity HFEA'].value_counts())


# implausible values set to missing
df_filtered.loc[df_filtered['BMI'] < 18, 'BMI'] = np.nan
df_filtered.loc[df_filtered['BMI'] > 50, 'BMI'] = np.nan

# AFC valid at >= 1, AMH at >= 0. Both are cleaned because the unused marker is an
# imputation auxiliary.
df_filtered.loc[df_filtered['final_afc_total'] < 1, 'final_afc_total'] = np.nan
df_filtered.loc[df_filtered['adj_amh'] < 0, 'adj_amh'] = np.nan


# starting gonadotrophin dose, IU
df_filtered.loc[df_filtered['os_init_dose'] < 75, 'os_init_dose'] = np.nan
df_filtered.loc[df_filtered['os_init_dose'] > 450, 'os_init_dose'] = np.nan


df_filtered.loc[df_filtered['protocol_map'] == 'NONE', 'protocol_map'] = np.nan

df_filtered.loc[df_filtered['protocol_map'] == 'EXCLUDE', 'protocol_map'] = np.nan

# trigger_map NONE = not recorded
df_filtered.loc[df_filtered['trigger_map'] == 'NONE', 'trigger_map'] = np.nan

df_filtered.loc[~df_filtered['Financing Method'].isin(['NHS', 'Private']), 'Financing Method'] = np.nan


df_filtered['imd_decile'] = pd.to_numeric(df_filtered['imd_decile'], errors='coerce').apply(lambda x: int(x) if pd.notnull(x) and float(x).is_integer() else np.nan)
print("Dataset shape after filtering:", df_filtered.shape)
print("\nMissing values after filtering:")
print(df_filtered[['BMI', 'final_afc_total', 'imd_decile', 'os_init_dose', 'protocol_map', 'trigger_map', 'Financing Method', 'Year of Treatment', 'Inf Diagnosis New', 'adj_amh', 'single_transfer_embryo_quality']].isnull().sum())


# -1 is the HFEA missing-value code
df_filtered = df_filtered.replace(-1, np.nan)


import pandas as pd
import numpy as np

def categorize_implant(row):
    if pd.isnull(row['implant_rate']):
        return np.nan
    elif row['implant_rate'] == 0:
        return 'no implant'
    elif row['implant_rate'] < 1:
        return 'partial implant'
    else:
        return 'full implant'

implant_cat_series = df_filtered.apply(categorize_implant, axis=1)
df_filtered['implant_cat'] = pd.Categorical(
    implant_cat_series,
    categories=['no implant', 'partial implant', 'full implant'],
    ordered=True
)


# years since 2005
df_filtered['treat_year_adj'] = df_filtered['Year of Treatment'] - 2005


print('Total columns in df_filtered:', len(df_filtered.columns))
print('\nAll column names:')
for i, col in enumerate(df_filtered.columns, 1):
    print(f'{i:3d}. {col}')


print("Examining 'No. Eggs Collected' data:")
print(f"Min value: {df_filtered['No. Eggs Collected'].min()}")
print(f"Max value: {df_filtered['No. Eggs Collected'].max()}")
print(f"Number of zero values: {(df_filtered['No. Eggs Collected'] == 0).sum()}")
print(f"Number of NaN values: {df_filtered['No. Eggs Collected'].isna().sum()}")

# +1 for cycles with no eggs collected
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
    'implant_cat',

]


import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import warnings
from scipy.stats import t
from statsmodels.miscmodels.ordinal_model import OrderedModel

warnings.filterwarnings('ignore')

# shared MICE helpers: analysis/mice_common.py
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


# Model fitting and pooling


def ordinal_logistic_regression(df_imputed, outcome_var):
    X_vars = [col for col in df_imputed.columns if col != outcome_var]
    X = df_imputed[X_vars]
    y = df_imputed[outcome_var]
    
    y = y.round().astype(int)

    # no constant: the ordinal thresholds act as intercepts
    model = OrderedModel(y, X, distr='logit')
    results = model.fit(method='bfgs', disp=False)
    return results

def combine_mi_results(results_list):
    """
    Pool OrderedModel fits across imputations with Rubin's rules (t-based CIs and p-values,
    Holm correction). Also gives the OR per one-egg increase for log_eggs_collected.
    """

    def format_p(p):
        return "<0.0001" if p < 0.0001 else f"{p:.4f}"

    n_imputations = len(results_list)
    coefs = [r.params for r in results_list]
    ses = [r.bse for r in results_list]

    coefs_df = pd.DataFrame(coefs)
    ses_df = pd.DataFrame(ses)

    # Rubin's rules
    Q_bar = coefs_df.mean()
    U_bar = (ses_df ** 2).mean()
    B = coefs_df.var(ddof=1)
    T_var = U_bar + (1 + 1/n_imputations) * B
    SE = np.sqrt(T_var)

    # Rubin (1987) degrees of freedom
    df_num = (1 + 1/n_imputations) * B
    df_denom = U_bar
    with np.errstate(divide='ignore', invalid='ignore'):
        df_values = (n_imputations - 1) * ((1 + df_denom / df_num) ** 2)

    df_values = df_values.replace([np.inf, -np.inf], np.nan).fillna(1e6)  # B = 0: normal reference

    t_stats = Q_bar / SE
    p_values = 2 * (1 - t.cdf(np.abs(t_stats), df_values))

    # Holm correction over non-constant terms; OrderedModel names its thresholds '0/1', '1/2', so they are included
    p_values = pd.Series(p_values, index=Q_bar.index)
    threshold_params = [col for col in p_values.index if col.startswith('const') or 'threshold' in col.lower()]
    p_values_no_thresholds = p_values.drop(threshold_params, errors='ignore')

    if len(p_values_no_thresholds) > 0:
        _, p_corrected, _, _ = multipletests(p_values_no_thresholds, method='holm')
        p_values_corrected = pd.Series(p_corrected, index=p_values_no_thresholds.index)
        # thresholds keep their uncorrected p-values
        for param in threshold_params:
            if param in p_values.index:
                p_values_corrected = pd.concat([p_values_corrected, pd.Series([p_values[param]], index=[param])])
    else:
        p_values_corrected = p_values

    # 95% CI on the same t reference as the p-values
    t_critical = t.ppf(0.975, df_values)
    ci_lower = Q_bar - t_critical * SE
    ci_upper = Q_bar + t_critical * SE

    odds_ratio = np.exp(Q_bar)
    odds_ratio_ci_lower = np.exp(ci_lower)
    odds_ratio_ci_upper = np.exp(ci_upper)

    # OR for one extra egg. On the log(eggs + 1) scale this depends on the baseline
    # count, so it is evaluated going from 10 to 11 eggs.
    log_eggs_effect_1_egg = pd.Series(index=Q_bar.index, dtype=float)
    log_eggs_effect_1_egg_ci_lower = pd.Series(index=Q_bar.index, dtype=float)
    log_eggs_effect_1_egg_ci_upper = pd.Series(index=Q_bar.index, dtype=float)
    
    if 'log_eggs_collected' in Q_bar.index:
        # 10 is an approximate typical count, not computed from this cohort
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

    # stars use the Holm-corrected p-values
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

print("Updated helper functions loaded successfully!")
print("Key changes:")
print("1. prepare_data_for_mice now properly handles categorical outcome variables")
print("2. ordinal_logistic_regression ensures outcome is integer")
print("3. combine_mi_results handles ordinal regression thresholds properly")


# Main pipeline, first pass: ethnicity interactions plus age x embryos transferred.
# CSVs go to the working directory.
n_imputations = 5

interaction_configs = [
    {'name': 'no_interactions', 'interactions': []},
    {'name': 'ethnicity_x_age', 'interactions': ['Age at Egg Collection']},
    {'name': 'ethnicity_x_bmi', 'interactions': ['BMI_Category']},
    {'name': 'ethnicity_x_imd', 'interactions': ['imd_decile']},
    {'name': 'ethnicity_x_trigger', 'interactions': ['trigger_map']},
    {'name': 'ethnicity_x_infdiag', 'interactions': ['Inf Diagnosis New']},
    {'name': 'ethnicity_x_financing', 'interactions': ['Financing Method']},
    {'name': 'age_x_embryos', 'interactions': ['No. Embryos Transferred'], 'base': 'Age at Egg Collection'}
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

        # The outcome stays in the imputation model: leaving it out biases the
        # covariate-outcome associations towards the null.
        imputed_datasets = perform_mice(df_prepared, n_imputations=n_imputations,
                                        auxiliary_vars=AUXILIARY_VARS,
                                        diagnostics_dir=OUTPUT_DIR if config['name'] == 'no_interactions' else None,
                                        diagnostics_prefix=outcome)
        print(f'MICE completed: {len(imputed_datasets)} datasets')

        # imputation can produce protocol/trigger pairs that cannot occur together
        check_and_correct_illegal_protocol_trigger_combinations(imputed_datasets)

        if config['interactions']:
            base_var = config.get('base', 'Ethnicity HFEA')
            imputed_datasets = apply_interactions(
                imputed_datasets, base=base_var,
                others=config['interactions'])
            print(f'Shape after adding interactions between {base_var} and {config["interactions"]}: {imputed_datasets[0].shape}')
        else:
            print('No interactions added')
        
        results_list = []
        for i, imputed_df in enumerate(imputed_datasets):
            try:
                results = ordinal_logistic_regression(imputed_df, outcome)
                results_list.append(results)
                print(f'  Imputation {i+1}: Success')
            except Exception as e:
                print(f'  Imputation {i+1}: Failed - {str(e)}')
        
        if len(results_list) == 0:
            print('No successful regressions. Skipping this configuration.')
            continue
            
        combined_results = combine_mi_results(results_list)
        print(combined_results.round(4))
        
        outcome_clean = outcome.replace(" ", "_").replace(".", "")
        csv_name = f'LR_results_{config["name"]}_{outcome_clean}.csv'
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


# Main pipeline, second pass: ethnicity interactions, with marginal differences in
# P(full implant) for the no-interaction model. CSVs go to OUTPUT_DIR.
n_imputations = 5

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

        imputed_datasets = perform_mice(df_prepared, n_imputations=n_imputations,
                                        auxiliary_vars=AUXILIARY_VARS,
                                        diagnostics_dir=OUTPUT_DIR if config['name'] == 'no_interactions' else None,
                                        diagnostics_prefix=outcome)
        print(f'MICE completed: {len(imputed_datasets)} datasets')

        # imputation can produce protocol/trigger pairs that cannot occur together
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
                results = ordinal_logistic_regression(imputed_df, outcome)
                results_list.append(results)
                if config['name'] == 'no_interactions':
                    try:
                        contrast_list.append(marginal_differences(
                            results,
                            imputed_df[[c for c in imputed_df.columns if c != outcome]],
                            'Ethnicity HFEA',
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
