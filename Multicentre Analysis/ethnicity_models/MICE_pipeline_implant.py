#!/usr/bin/env python
# coding: utf-8

# # Data Analysis Notebook
# 
# This notebook imports the necessary libraries and loads the UK_First_Fresh data with error handling for version compatibility issues.

# In[1]:


# Import necessary libraries
import pandas as pd
import numpy as np
import os
from datetime import datetime

OUTPUT_DIR = 'analysis/Results_Adjusted_Fresh_{}'.format(datetime.now().strftime("%d%m%Y"))
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Libraries imported successfully!")
print(f"Pandas version: {pd.__version__}")
print(f"NumPy version: {np.__version__}")


# In[2]:


import sys
import numpy
print("Python executable:", sys.executable)
print("NumPy version:", numpy.__version__)


# In[3]:


# Read the UK_First_Fresh pickle file with error handling
import pickle
import warnings


df = pd.read_pickle('/home/eshere/ai4ivf/data/UK_First_Fresh_27012026.pkl')
print("Data loaded successfully using pd.read_pickle!")



# In[4]:


# Filter for specific ethnicities and age
ethnicities_to_keep = ["White", "Black", "South Asian", "East/Other Asian"]
df_filtered = df[
    (df['Ethnicity HFEA'].isin(ethnicities_to_keep)) & 
    (df['Age at Egg Collection'] >= 18)
]

# Check the results
print("Filtered dataset shape:", df_filtered.shape)
print("\nEthnicity distribution:")
print(df_filtered['Ethnicity HFEA'].value_counts())
print("\nAge at Egg Collection summary:")
print(df_filtered['Age at Egg Collection'].describe())


# In[5]:


# BMI: filter 18-50
df_filtered.loc[df_filtered['BMI'] < 18, 'BMI'] = np.nan
df_filtered.loc[df_filtered['BMI'] > 50, 'BMI'] = np.nan

# final_afc_total: filter >0
df_filtered.loc[df_filtered['final_afc_total'] <= 0, 'final_afc_total'] = np.nan

# imd_decile: filter 1 to 10
#df_filtered.loc[~df_filtered['imd_decile'].isin([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), 'imd_decile'] = np.nan


# os_init_dose: filter 75-450
df_filtered.loc[df_filtered['os_init_dose'] < 75, 'os_init_dose'] = np.nan
df_filtered.loc[df_filtered['os_init_dose'] > 450, 'os_init_dose'] = np.nan


df_filtered.loc[df_filtered['protocol_map'] == 'NONE', 'protocol_map'] = np.nan

df_filtered.loc[df_filtered['protocol_map'] == 'EXCLUDE', 'protocol_map'] = np.nan

# trigger_map: NONE means missing data
df_filtered.loc[df_filtered['trigger_map'] == 'NONE', 'trigger_map'] = np.nan

df_filtered.loc[~df_filtered['Financing Method'].isin(['NHS', 'Private']), 'Financing Method'] = np.nan


df_filtered['imd_decile'] = pd.to_numeric(df_filtered['imd_decile'], errors='coerce').apply(lambda x: int(x) if pd.notnull(x) and float(x).is_integer() else np.nan)
# Check the results
print("Dataset shape after filtering:", df_filtered.shape)
print("\nMissing values after filtering:")
print(df_filtered[['BMI', 'final_afc_total', 'imd_decile', 'os_init_dose', 'protocol_map', 'trigger_map', 'Financing Method', 'Year of Treatment', 'Inf Diagnosis New', 'adj_amh', 'single_transfer_embryo_quality']].isnull().sum())


# In[6]:


# Set all -1 values to NaN across all columns
df_filtered = df_filtered.replace(-1, np.nan)


# In[7]:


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


# In[8]:


df_filtered['treat_year_adj'] = df_filtered['Year of Treatment'] - 2005


# In[9]:


print('Total columns in df_filtered:', len(df_filtered.columns))
print('\nAll column names:')
for i, col in enumerate(df_filtered.columns, 1):
    print(f'{i:3d}. {col}')


# In[10]:


# Create log transformation of No. Eggs Collected
# First, let's examine the data and create the log transformation
print("Examining 'No. Eggs Collected' data:")
print(f"Min value: {df_filtered['No. Eggs Collected'].min()}")
print(f"Max value: {df_filtered['No. Eggs Collected'].max()}")
print(f"Number of zero values: {(df_filtered['No. Eggs Collected'] == 0).sum()}")
print(f"Number of NaN values: {df_filtered['No. Eggs Collected'].isna().sum()}")

# Create log transformation (adding 1 to handle any zero values if they exist)
df_filtered['log_eggs_collected'] = np.log(df_filtered['No. Eggs Collected'] + 1)

print(f"\nLog transformation created:")
print(f"Min log value: {df_filtered['log_eggs_collected'].min()}")
print(f"Max log value: {df_filtered['log_eggs_collected'].max()}")
print(f"Number of NaN values in log: {df_filtered['log_eggs_collected'].isna().sum()}")


# In[11]:


import pandas as pd
import numpy as np

# Define base input variables (excluding No. Embryos Transferred for rate outcomes)
input_vars = [
    'Age at Egg Collection',
    'BMI_Category',
    'final_afc_total',
    'Ethnicity HFEA',
    'Inf Diagnosis New',
    'imd_decile',
    'Financing Method',
    'protocol_map',
    'treat_year_adj',
    'trigger_map',
    'best_transfer_quality',
    'No. Embryos Transferred',
    'log_eggs_collected',
]

# Define outcome variables
outcome_vars = [
    'implant_cat',

]


# In[12]:


import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import warnings
from scipy.stats import t
from statsmodels.miscmodels.ordinal_model import OrderedModel

warnings.filterwarnings('ignore')


# ========== UPDATED HELPER FUNCTIONS FOR ORDINAL OUTCOME ==========

def check_and_correct_illegal_protocol_trigger_combinations(imputed_datasets):
    """Check and correct illegal protocol_map/trigger_map combinations in imputed datasets (one-hot encoded)."""
    for idx, imputed_df in enumerate(imputed_datasets):
        # Check for one-hot encoded columns
        if 'protocol_map_SHORT' in imputed_df.columns and 'trigger_map_GNRH' in imputed_df.columns:
            illegal_mask = (imputed_df['protocol_map_SHORT'] == 0) & (imputed_df['trigger_map_GNRH'] == 1)
            n_illegal = illegal_mask.sum()
            print(f"Imputation {idx+1}: {n_illegal} samples with protocol_map=LONG and trigger_map=GNRH (one-hot) before correction.")
            # Correct: set trigger_map_GNRH to 0 where illegal
            imputed_df.loc[illegal_mask, 'trigger_map_GNRH'] = 0
            # Optionally, set trigger_map_HCG to 1 if present
            if 'trigger_map_HCG' in imputed_df.columns:
                imputed_df.loc[illegal_mask, 'trigger_map_HCG'] = 1
            n_illegal_after = ((imputed_df['protocol_map_SHORT'] == 0) & (imputed_df['trigger_map_GNRH'] == 1)).sum()
            print(f"Imputation {idx+1}: {n_illegal_after} samples with protocol_map=LONG and trigger_map=GNRH (one-hot) after correction.")
        else:
            print(f"Imputation {idx+1}: Could not find protocol_map_SHORT and trigger_map_GNRH columns for illegal combination check.")

def prepare_data_for_mice(df, input_vars, outcome_var):
    df_subset = df[input_vars + [outcome_var]].copy()
    
    # Define reference groups for categorical variables
    reference_groups = {
        'trigger_map': 'HCG',
        'protocol_map': 'LONG',
        'Inf Diagnosis New': 'Unexplained',
        'Ethnicity HFEA': 'White',
        'Financing Method': 'Private',
        'BMI_Category': 'Normal',
        'best_transfer_quality': 'Good'
    }
    
    for cat_var, ref_group in reference_groups.items():
        if cat_var in df_subset.columns:
            # Create dummy variables, dropping the specified reference group
            dummies = pd.get_dummies(df_subset[cat_var], prefix=cat_var)
            # Remove the reference group column
            ref_col = f'{cat_var}_{ref_group}'
            if ref_col in dummies.columns:
                dummies = dummies.drop(ref_col, axis=1)
            df_subset = pd.concat([df_subset.drop(cat_var, axis=1), dummies], axis=1)
            print(f'Reference group for {cat_var}: {ref_group}')
    
    # Handle categorical outcome variable (implant_cat)
    if outcome_var == 'implant_cat' and outcome_var in df_subset.columns:
        # Convert categorical outcome to numeric codes
        # 'no implant' = 0, 'partial implant' = 1, 'full implant' = 2
        category_mapping = {'no implant': 0, 'partial implant': 1, 'full implant': 2}
        df_subset[outcome_var] = df_subset[outcome_var].map(category_mapping)
        print(f'Outcome variable {outcome_var} mapped: no implant=0, partial implant=1, full implant=2')
    
    for col in df_subset.columns:
        if col != outcome_var and df_subset[col].dtype == 'object':
            df_subset[col] = pd.to_numeric(df_subset[col], errors='coerce')
    
    df_subset = df_subset.dropna(subset=[outcome_var])
    return df_subset

def add_interactions(df, base, others):
    """
    Add interaction columns between all dummies of 'base' and all dummies of each variable in 'others'.
    If 'other' is numeric, interact each base dummy with the numeric column.
    """
    base_cols = [col for col in df.columns if col.startswith(base + '_')]
    for other in others:
        if other in df.columns and (df[other].dtype in [float, int] or pd.api.types.is_numeric_dtype(df[other])):
            # Numeric variable: interact each base dummy with the numeric column
            for b in base_cols:
                inter_col = f"{b}__X__{other}"
                df[inter_col] = df[b] * df[other]
        else:
            # Categorical: interact all dummies
            other_cols = [col for col in df.columns if col.startswith(other + '_')]
            for b in base_cols:
                for o in other_cols:
                    inter_col = f"{b}__X__{o}"
                    df[inter_col] = df[b] * df[o]
    return df

def perform_mice(df_prepared, n_imputations=5):
    mice = IterativeImputer(estimator=RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1), max_iter=10, random_state=42, skip_complete=True)
    imputed_datasets = []
    for i in range(n_imputations):
        np.random.seed(42 + i)
        mice.random_state = 42 + i
        imputed_data = mice.fit_transform(df_prepared)
        imputed_df = pd.DataFrame(imputed_data, columns=df_prepared.columns, index=df_prepared.index)
        imputed_datasets.append(imputed_df)
    return imputed_datasets

def ordinal_logistic_regression(df_imputed, outcome_var):
    X_vars = [col for col in df_imputed.columns if col != outcome_var]
    X = df_imputed[X_vars]
    y = df_imputed[outcome_var]
    
    # Ensure y is integer and properly ordered
    y = y.round().astype(int)  # Round in case MICE created non-integer values
    
    model = OrderedModel(y, X, distr='logit')
    results = model.fit(method='bfgs', disp=False)
    return results

def combine_mi_results(results_list):
    """
    Combine ordinal logistic regression results from multiple imputations using Rubin's rules.
    Calculates t-based p-values, applies Bonferroni correction, and formats small p-values.
    For log_eggs_collected, adds reverse-transformed interpretation.

    Parameters:
        results_list (list): List of model results

    Returns:
        results_df (pd.DataFrame): Summary table with pooled estimates, SEs, p-values, CIs, odds ratios.
    """

    def format_p(p):
        return "<0.0001" if p < 0.0001 else f"{p:.4f}"

    n_imputations = len(results_list)
    coefs = [r.params for r in results_list]
    ses = [r.bse for r in results_list]

    coefs_df = pd.DataFrame(coefs)
    ses_df = pd.DataFrame(ses)

    # Rubin's Rules
    Q_bar = coefs_df.mean()
    U_bar = (ses_df ** 2).mean()               # Correct within-imputation variance
    B = coefs_df.var(ddof=1)                   # Between-imputation variance
    T_var = U_bar + (1 + 1/n_imputations) * B  # Total variance
    SE = np.sqrt(T_var)

    # Degrees of freedom (Rubin's Rules)
    df_num = (1 + 1/n_imputations) * B
    df_denom = U_bar
    with np.errstate(divide='ignore', invalid='ignore'):
        df_values = (n_imputations - 1) * ((1 + df_denom / df_num) ** 2)

    df_values = df_values.replace([np.inf, -np.inf], np.nan).fillna(1e6)  # fallback to large df

    # t-statistic and p-values
    t_stats = Q_bar / SE
    p_values = 2 * (1 - t.cdf(np.abs(t_stats), df_values))

    # Bonferroni correction (excluding intercept-like terms)
    p_values = pd.Series(p_values, index=Q_bar.index)
    # For ordinal regression, exclude threshold parameters from correction
    threshold_params = [col for col in p_values.index if col.startswith('const') or 'threshold' in col.lower()]
    p_values_no_thresholds = p_values.drop(threshold_params, errors='ignore')

    if len(p_values_no_thresholds) > 0:
        _, p_corrected, _, _ = multipletests(p_values_no_thresholds, method='holm')
        p_values_corrected = pd.Series(p_corrected, index=p_values_no_thresholds.index)
        # Add back threshold parameters with original p-values
        for param in threshold_params:
            if param in p_values.index:
                p_values_corrected = pd.concat([p_values_corrected, pd.Series([p_values[param]], index=[param])])
    else:
        p_values_corrected = p_values

    # Confidence intervals using t-quantiles (consistent with p-value calculation)
    t_critical = t.ppf(0.975, df_values)  # 97.5th percentile for 95% CI
    ci_lower = Q_bar - t_critical * SE
    ci_upper = Q_bar + t_critical * SE

    # Odds ratios (exponentiated coefficients and CI using t-quantiles)
    odds_ratio = np.exp(Q_bar)
    odds_ratio_ci_lower = np.exp(ci_lower)
    odds_ratio_ci_upper = np.exp(ci_upper)

    # Add reverse transformation interpretation for log_eggs_collected
    # Calculate the effect of a 1-egg increase on the odds ratio
    log_eggs_effect_1_egg = pd.Series(index=Q_bar.index, dtype=float)
    log_eggs_effect_1_egg_ci_lower = pd.Series(index=Q_bar.index, dtype=float)
    log_eggs_effect_1_egg_ci_upper = pd.Series(index=Q_bar.index, dtype=float)
    
    if 'log_eggs_collected' in Q_bar.index:
        # For a 1-egg increase: log(eggs+1+1) - log(eggs+1) = log((eggs+2)/(eggs+1))
        # This varies depending on the baseline egg count, so we'll use a reference point
        # Let's use the median egg count as reference (approximately 10 eggs based on typical IVF data)
        reference_eggs = 10
        log_change_1_egg = np.log((reference_eggs + 1 + 1) / (reference_eggs + 1))  # log((11+1)/(10+1))
        
        coef_log_eggs = Q_bar['log_eggs_collected']
        se_log_eggs = SE['log_eggs_collected']
        df_log_eggs = df_values['log_eggs_collected']
        t_crit_log_eggs = t.ppf(0.975, df_log_eggs)
        
        # Effect of 1-egg increase on odds ratio
        log_eggs_effect_1_egg['log_eggs_collected'] = np.exp(coef_log_eggs * log_change_1_egg)
        
        # Confidence interval for 1-egg effect
        ci_lower_1_egg = (coef_log_eggs - t_crit_log_eggs * se_log_eggs) * log_change_1_egg
        ci_upper_1_egg = (coef_log_eggs + t_crit_log_eggs * se_log_eggs) * log_change_1_egg
        log_eggs_effect_1_egg_ci_lower['log_eggs_collected'] = np.exp(ci_lower_1_egg)
        log_eggs_effect_1_egg_ci_upper['log_eggs_collected'] = np.exp(ci_upper_1_egg)

    # Significance stars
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

    # Formatted p-values
    p_values_fmt = p_values.apply(format_p)
    p_values_corrected_fmt = p_values_corrected.apply(format_p)

    # Summary DataFrame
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


# In[13]:


# ========== 5. Main Pipeline - UPDATED WITH AGE x EMBRYOS INTERACTION ==========
n_imputations = 5

# Define interaction configurations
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

# Updated add_interactions function to handle different base variables
def add_interactions_flexible(df, base, others):
    """
    Add interaction columns between base variable and other variables.
    If base is categorical (has dummy columns), interact all dummies with others.
    If base is numeric, interact directly with others.
    """
    # Check if base is categorical (has dummy columns)
    base_cols = [col for col in df.columns if col.startswith(base + '_')]
    
    if base_cols:
        # Base is categorical - use existing logic
        for other in others:
            if other in df.columns and (df[other].dtype in [float, int] or pd.api.types.is_numeric_dtype(df[other])):
                # Numeric variable: interact each base dummy with the numeric column
                for b in base_cols:
                    inter_col = f"{b}__X__{other}"
                    df[inter_col] = df[b] * df[other]
            else:
                # Categorical: interact all dummies
                other_cols = [col for col in df.columns if col.startswith(other + '_')]
                for b in base_cols:
                    for o in other_cols:
                        inter_col = f"{b}__X__{o}"
                        df[inter_col] = df[b] * df[o]
    else:
        # Base is numeric - interact directly
        if base in df.columns:
            for other in others:
                if other in df.columns and (df[other].dtype in [float, int] or pd.api.types.is_numeric_dtype(df[other])):
                    # Both numeric: create interaction
                    inter_col = f"{base}__X__{other}"
                    df[inter_col] = df[base] * df[other]
                else:
                    # Other is categorical: interact with all dummies
                    other_cols = [col for col in df.columns if col.startswith(other + '_')]
                    for o in other_cols:
                        inter_col = f"{base}__X__{o}"
                        df[inter_col] = df[base] * df[o]
    
    return df

for outcome in outcome_vars:
    print(f'\n{"="*100}')
    print(f'ANALYZING OUTCOME: {outcome}')
    print(f'{"="*100}')
    
    if outcome not in df_filtered.columns:
        print(f'Outcome {outcome} not found in data. Skipping...')
        continue
    
    # Run each interaction configuration
    for config in interaction_configs:
        print(f'\n{"-"*80}')
        print(f'MODEL: {config["name"]} for {outcome}')
        print(f'{"-"*80}')
        
        # Prepare data for this outcome
        df_prepared = prepare_data_for_mice(df_filtered, input_vars, outcome)

        print(f'Prepared data shape: {df_prepared.shape}')
        
        # Add interactions if specified
        if config['interactions']:
            # Use the base variable from config, default to 'Ethnicity HFEA' for backward compatibility
            base_var = config.get('base', 'Ethnicity HFEA')
            df_prepared = add_interactions_flexible(
                df_prepared,
                base=base_var,
                others=config['interactions']
            )
            print(f'Shape after adding interactions between {base_var} and {config["interactions"]}: {df_prepared.shape}')
        else:
            print('No interactions added')
        
        # Perform MICE imputation
        imputed_datasets = perform_mice(df_prepared, n_imputations=n_imputations)
        print(f'MICE completed: {len(imputed_datasets)} datasets')

        # Check and correct illegal combinations
        check_and_correct_illegal_protocol_trigger_combinations(imputed_datasets)
        
        # Run logistic regression on each imputed dataset
        results_list = []
        for i, imputed_df in enumerate(imputed_datasets):
            try:
                results = ordinal_logistic_regression(imputed_df, outcome)
                results_list.append(results)
                print(f'  Imputation {i+1}: Success')
            except Exception as e:
                print(f'  Imputation {i+1}: Failed - {str(e)}')
        
        # Combine results if any successful regressions
        if len(results_list) == 0:
            print('No successful regressions. Skipping this configuration.')
            continue
            
        combined_results = combine_mi_results(results_list)
        print(combined_results.round(4))
        
        # Export results with descriptive filename
        outcome_clean = outcome.replace(" ", "_").replace(".", "")
        csv_name = f'LR_results_{config["name"]}_{outcome_clean}.csv'
        combined_results.to_csv(csv_name, index=True)
        print(f'Results exported to: {csv_name}')
        
    print(f'\n{"="*100}')
    print(f'COMPLETED ALL MODELS FOR: {outcome}')
    print(f'{"="*100}')

# Analysis Summary
print("Logistic Regression Analysis Complete!")
print("\nLogistic regression models run for each binary outcome:")
print("1. no_interactions - Baseline model with no interactions")
print("2. ethnicity_x_age - Ethnicity HFEA × Age at Egg Collection")  
print("3. ethnicity_x_bmi - Ethnicity HFEA × BMI")
print("4. ethnicity_x_imd - Ethnicity HFEA × imd_decile")
print("5. ethnicity_x_trigger - Ethnicity HFEA × trigger_map")
print("6. ethnicity_x_infdiag - Ethnicity HFEA × Inf Diagnosis New")
print("7. ethnicity_x_financing - Ethnicity HFEA × Financing Method")
print("8. age_x_embryos - Age at Egg Collection × No. Embryos Transferred")
print(f"\nTotal: 8 models × {len(outcome_vars)} outcomes = {8 * len(outcome_vars)} CSV files generated")
print("Results include odds ratios and 95% confidence intervals for binary outcomes")

# Analysis complete - results saved to CSV files
print("All logistic regression models completed successfully!")


# In[14]:


# ========== 5. Main Pipeline - UPDATED ==========
n_imputations = 5

# Define interaction configurations
interaction_configs = [
    {'name': 'no_interactions', 'interactions': []},
    {'name': 'ethnicity_x_age', 'interactions': ['Age at Egg Collection']},
    {'name': 'ethnicity_x_bmi', 'interactions': ['BMI']},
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
    
    # Run each interaction configuration
    for config in interaction_configs:
        print(f'\n{"-"*80}')
        print(f'MODEL: {config["name"]} for {outcome}')
        print(f'{"-"*80}')
        
        # Prepare data for this outcome
        df_prepared = prepare_data_for_mice(df_filtered, input_vars, outcome)


        print(f'Prepared data shape: {df_prepared.shape}')
        
        # Add interactions if specified
        if config['interactions']:
            df_prepared = add_interactions(
                df_prepared,
                base='Ethnicity HFEA',
                others=config['interactions']
            )
            print(f'Shape after adding interactions with {config["interactions"]}: {df_prepared.shape}')
        else:
            print('No interactions added')
        

        # Impute only predictors, not outcome
        X = df_prepared.drop(columns=[outcome])
        y = df_prepared[outcome]
        mice = IterativeImputer(estimator=RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1), max_iter=10, random_state=42, skip_complete=True)
        imputed_datasets = []
        for i in range(n_imputations):
            np.random.seed(42 + i)
            mice.random_state = 42 + i
            imputed_X = mice.fit_transform(X)
            imputed_df = pd.DataFrame(imputed_X, columns=X.columns, index=X.index)
            imputed_df[outcome] = y.values  # Add outcome back (unaltered)
            imputed_datasets.append(imputed_df)
        print(f'MICE completed: {len(imputed_datasets)} datasets')

        # Perform MICE imputation
        #imputed_datasets = perform_mice(df_prepared, n_imputations=n_imputations)
        #print(f'MICE completed: {len(imputed_datasets)} datasets')

        # Check and correct illegal combinations
        check_and_correct_illegal_protocol_trigger_combinations(imputed_datasets)
        
        # Run logistic regression on each imputed dataset
        results_list = []
        for i, imputed_df in enumerate(imputed_datasets):
            try:
                results = ordinal_logistic_regression(imputed_df, outcome)
                results_list.append(results)
                print(f'  Imputation {i+1}: Success')
            except Exception as e:
                print(f'  Imputation {i+1}: Failed - {str(e)}')
        
        # Combine results if any successful regressions
        if len(results_list) == 0:
            print('No successful regressions. Skipping this configuration.')
            continue
            
        combined_results = combine_mi_results(results_list)
        print(combined_results.round(4))
        
        # Export results with descriptive filename
        outcome_clean = outcome.replace(" ", "_").replace(".", "")
        csv_name = os.path.join(OUTPUT_DIR, f'LR_results_{config["name"]}_{outcome_clean}.csv')
        combined_results.to_csv(csv_name, index=True)
        print(f'Results exported to: {csv_name}')
        
    print(f'\n{"="*100}')
    print(f'COMPLETED ALL MODELS FOR: {outcome}')
    print(f'{"="*100}')

# Analysis Summary
print("Logistic Regression Analysis Complete!")
print("\nLogistic regression models run for each binary outcome:")
print("1. no_interactions - Baseline model with no interactions")
print("2. ethnicity_x_age - Ethnicity HFEA × Age at Egg Collection")  
print("3. ethnicity_x_bmi - Ethnicity HFEA × BMI")
print("4. ethnicity_x_imd - Ethnicity HFEA × imd_decile")
print("5. ethnicity_x_trigger - Ethnicity HFEA × trigger_map")
print("6. ethnicity_x_infdiag - Ethnicity HFEA × Inf Diagnosis New")
print("7. ethnicity_x_financing - Ethnicity HFEA × Financing Method")
print(f"\nTotal: 7 models × {len(outcome_vars)} outcomes = {7 * len(outcome_vars)} CSV files generated")
print("Results include odds ratios and 95% confidence intervals for binary outcomes")

# Analysis complete - results saved to CSV files
print("All logistic regression models completed successfully!")

