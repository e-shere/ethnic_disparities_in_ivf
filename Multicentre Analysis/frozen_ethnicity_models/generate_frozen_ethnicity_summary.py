#!/usr/bin/env python3
"""
Generate Frozen Cycle Ethnicity Summary Table Script
Creates a summary table combining unadjusted and adjusted ethnicity analysis data
from CSV files in the Results_Adjusted_Frozen and Results_Unadjusted_Frozen directories
"""

import pandas as pd
import numpy as np
import os
import re
from datetime import datetime
import csv

# Configuration: Set output format
# Options: 'csv' for standard CSV with quotes, 'latex' for pipe-separated with escaped %
OUTPUT_FORMAT = 'csv'  # Change to 'csv' for standard CSV format


def write_table_data(filename, data, format_type):
    """Write table data in the specified format"""
    with open(filename, 'w', newline='') as f:
        if format_type == 'csv':
            # Standard CSV with quotes
            writer = csv.writer(f, quoting=csv.QUOTE_ALL)
            writer.writerows(data)
        elif format_type == 'latex':
            # LaTeX-compatible format with pipes and escaped %
            for row in data:
                processed_row = []
                for cell in row:
                    cell_str = str(cell) if cell is not None else ''
                    # Escape % symbols for LaTeX
                    cell_str = cell_str.replace('%', '\\%')
                    processed_row.append(cell_str)
                f.write('|'.join(processed_row) + '\n')
        else:
            raise ValueError(f"Unknown format type: {format_type}")


def get_todays_date():
    """Get today's date in DDMMYYYY format"""
    return datetime.now().strftime("%d%m%Y")


def extract_ethnicity_data(df, ethnicity_term):
    """Extract estimate, confidence interval, and p-value for specific ethnicity term"""
    # The CSV files use the first column as index, find the ethnicity row
    if ethnicity_term in df.index:
        ethnicity_data = df.loc[ethnicity_term]
    else:
        # If not found in index, look for it in the first column (unnamed column)
        ethnicity_rows = df[df.iloc[:, 0] == ethnicity_term]
        if not ethnicity_rows.empty:
            ethnicity_data = ethnicity_rows.iloc[0]
        else:
            return {
                'estimate': np.nan,
                'ci_lower': np.nan,
                'ci_upper': np.nan,
                'p_value': np.nan
            }

    result = {}

    # Extract data from CSV format
    result['estimate'] = float(ethnicity_data['Coefficient']) if not pd.isna(ethnicity_data['Coefficient']) else np.nan
    result['ci_lower'] = float(ethnicity_data['CI_Lower']) if not pd.isna(ethnicity_data['CI_Lower']) else np.nan
    result['ci_upper'] = float(ethnicity_data['CI_Upper']) if not pd.isna(ethnicity_data['CI_Upper']) else np.nan
    result['p_value'] = float(ethnicity_data['P_value']) if not pd.isna(ethnicity_data['P_value']) else np.nan

    return result


def transform_to_or_rr(log_estimate, log_ci_lower, log_ci_upper):
    """Transform log estimates to OR/RR using exp()"""
    or_rr = np.exp(log_estimate) if not pd.isna(log_estimate) else np.nan
    ci_lower = np.exp(log_ci_lower) if not pd.isna(log_ci_lower) else np.nan
    ci_upper = np.exp(log_ci_upper) if not pd.isna(log_ci_upper) else np.nan

    return or_rr, ci_lower, ci_upper


def format_or_rr_ci(or_rr, ci_lower, ci_upper, decimals=2):
    """Format OR/RR with confidence interval"""
    if pd.isna(or_rr):
        return ''

    if pd.isna(ci_lower) or pd.isna(ci_upper):
        return f"{or_rr:.{decimals}f}"

    return f"{or_rr:.{decimals}f} [{ci_lower:.{decimals}f}, {ci_upper:.{decimals}f}]"


def format_beta_ci(beta, ci_lower, ci_upper, decimals=3):
    """Format beta coefficient with confidence interval"""
    if pd.isna(beta):
        return ''

    if pd.isna(ci_lower) or pd.isna(ci_upper):
        return f"{beta:.{decimals}f}"

    return f"{beta:.{decimals}f} [{ci_lower:.{decimals}f}, {ci_upper:.{decimals}f}]"


def format_coefficient_by_model_type(model_type, beta, ci_lower, ci_upper, or_rr, or_ci_lower, or_ci_upper):
    """Format coefficient based on model type"""
    if model_type == 'linear':
        # Linear models: show beta coefficient
        return format_beta_ci(beta, ci_lower, ci_upper, decimals=3)
    else:  # logistic or ordinal
        # Logistic/Ordinal models: show OR (odds ratio) = exp(beta)
        return format_or_rr_ci(or_rr, or_ci_lower, or_ci_upper, decimals=2)


def format_p_value(p_value, alpha=0.05):
    """Format p-value for display in tables."""
    if pd.isna(p_value):
        return '-'
    if isinstance(p_value, str):
        return p_value
    elif p_value < 0.001:
        return '<0.001'
    elif p_value < 0.01:
        return f'{p_value:.3f}'
    else:
        return f'{p_value:.2f}'


def extract_outcome_name(filename):
    """Extract outcome name from filename"""
    basename = os.path.basename(filename)
    # Extract from pattern: LR_results_no_interactions_[outcome].csv
    if '_results_no_interactions_' in basename:
        name = basename.split('_results_no_interactions_')[1].replace('.csv', '')
    else:
        name = basename.replace('.csv', '')

    # Convert specific patterns to readable names
    outcome_mapping = {
        'live_birth': 'Live Birth',
        'biochem_preg': 'Biochemical Pregnancy',
        'clinical_preg': 'Clinical Pregnancy',
        'miscarriage': 'Miscarriage',
        'implant_cat': 'Implantation Rate',
    }

    return outcome_mapping.get(name, name.replace('_', ' ').title())


def get_model_type(outcome_name):
    """Determine the model type for the outcome"""
    # Linear models (continuous rate outcomes)
    linear_models = []

    # Ordinal models
    ordinal_models = [
        'Implantation Rate',
    ]

    # Binary outcomes are logistic regression
    logistic_models = [
        'Live Birth',
        'Miscarriage',
        'Biochemical Pregnancy',
        'Clinical Pregnancy',
    ]

    if outcome_name in linear_models:
        return 'linear'
    elif outcome_name in ordinal_models:
        return 'ordinal'
    else:
        return 'logistic'


def process_frozen_outcome(outcome_key, unadj_dir, adj_dir):
    """Process one frozen outcome from CSV files and extract ethnicity data"""
    outcome_name = extract_outcome_name(outcome_key)

    try:
        # Construct file paths
        unadj_file = os.path.join(unadj_dir, f"LR_results_no_interactions_{outcome_key}.csv")
        adj_file = os.path.join(adj_dir, f"LR_results_no_interactions_{outcome_key}.csv")

        # Check if both files exist
        if not os.path.exists(unadj_file):
            print(f"Warning: Unadjusted file not found: {unadj_file}")
            return None
        if not os.path.exists(adj_file):
            print(f"Warning: Adjusted file not found: {adj_file}")
            return None

        # Read CSV files
        df_unadj = pd.read_csv(unadj_file, index_col=0)
        df_adj = pd.read_csv(adj_file, index_col=0)

        result = {'outcome': outcome_name}

        # Process each ethnicity group (frozen uses ethnicity_hfea_ prefix)
        ethnicity_terms = [
            'ethnicity_hfea_Black',
            'ethnicity_hfea_East/Other Asian',
            'ethnicity_hfea_South Asian'
        ]

        ethnicity_labels = ['Black', 'East_Other_Asian', 'South_Asian']

        for term, label in zip(ethnicity_terms, ethnicity_labels):
            # Unadjusted data
            unadj_data = extract_ethnicity_data(df_unadj, term)

            # Store raw beta coefficients
            result[f'{label}_unadj_beta'] = unadj_data['estimate']
            result[f'{label}_unadj_beta_ci_lower'] = unadj_data['ci_lower']
            result[f'{label}_unadj_beta_ci_upper'] = unadj_data['ci_upper']
            result[f'{label}_unadj_p_value'] = unadj_data['p_value']

            # Also calculate OR/RR for logistic/ordinal models
            or_rr, ci_lower, ci_upper = transform_to_or_rr(
                unadj_data['estimate'],
                unadj_data['ci_lower'],
                unadj_data['ci_upper']
            )
            result[f'{label}_unadj_or_rr'] = or_rr
            result[f'{label}_unadj_or_rr_ci_lower'] = ci_lower
            result[f'{label}_unadj_or_rr_ci_upper'] = ci_upper

            # Adjusted data
            adj_data = extract_ethnicity_data(df_adj, term)

            # Store raw beta coefficients
            result[f'{label}_adj_beta'] = adj_data['estimate']
            result[f'{label}_adj_beta_ci_lower'] = adj_data['ci_lower']
            result[f'{label}_adj_beta_ci_upper'] = adj_data['ci_upper']
            result[f'{label}_adj_p_value'] = adj_data['p_value']

            # Also calculate OR/RR for logistic/ordinal models
            or_rr_adj, ci_lower_adj, ci_upper_adj = transform_to_or_rr(
                adj_data['estimate'],
                adj_data['ci_lower'],
                adj_data['ci_upper']
            )
            result[f'{label}_adj_or_rr'] = or_rr_adj
            result[f'{label}_adj_or_rr_ci_lower'] = ci_lower_adj
            result[f'{label}_adj_or_rr_ci_upper'] = ci_upper_adj

        return result

    except Exception as e:
        print(f"Error processing {outcome_key}: {e}")
        return None



def get_latest_results_dir(base_dir, prefix):
    """
    Find the directory with the latest date suffix in the format prefix_DDMMYYYY
    """
    latest_date = None
    latest_dir = None
    
    # Look for directories matching the prefix
    for item in os.listdir(base_dir):
        if item.startswith(prefix) and os.path.isdir(os.path.join(base_dir, item)):
            # Extract date part (last 8 characters)
            try:
                date_str = item.split('_')[-1]
                if len(date_str) == 8 and date_str.isdigit():
                    dir_date = datetime.strptime(date_str, "%d%m%Y")
                    
                    if latest_date is None or dir_date > latest_date:
                        latest_date = dir_date
                        latest_dir = os.path.join(base_dir, item)
            except ValueError:
                continue
                
    return latest_dir


def create_frozen_summary_table():
    """Create frozen cycle ethnicity summary table combining all files"""

    # Find Results directories
    base_dir = "analysis/"
    
    unadj_dir = get_latest_results_dir(base_dir, "Results_Unadjusted_Frozen_")
    adj_dir = get_latest_results_dir(base_dir, "Results_Adjusted_Frozen_")

    if not unadj_dir or not adj_dir:
        print("Could not find Results_Unadjusted_Frozen_* and Results_Adjusted_Frozen_* directories")
        return

    print(f"Using unadjusted results from: {unadj_dir}")
    print(f"Using adjusted results from: {adj_dir}")

    # Define all available outcomes for frozen cycles
    outcomes = [
        'biochem_preg',
        'clinical_preg',
        'miscarriage',
        'live_birth',
        'implant_cat',
    ]

    print(f"Processing {len(outcomes)} outcomes")

    # Process all outcomes
    all_results = []
    for outcome_key in outcomes:
        print(f"Processing: {outcome_key}")
        result = process_frozen_outcome(outcome_key, unadj_dir, adj_dir)
        if result:
            all_results.append(result)

    if not all_results:
        print("No data extracted from files")
        return

    # Create summary table grouped by model type
    result_data = []

    # Group results by model type
    model_groups = {
        'linear': [],
        'ordinal': [],
        'logistic': []
    }

    for result in all_results:
        model_type = get_model_type(result['outcome'])
        model_groups[model_type].append(result)

    # Define model type labels and coefficient descriptions
    model_info = {
        'linear': ('Linear Regression Models', 'β [95% CI]'),
        'ordinal': ('Ordinal Logistic Regression Models', 'OR [95% CI]'),
        'logistic': ('Logistic Regression Models', 'OR [95% CI]')
    }

    # Main header rows
    header1 = ['', 'Black', '', '', '', 'East/Other Asian', '', '', '', 'South Asian', '', '']
    header2 = ['Outcome', 'Unadjusted', '', 'Adjusted', '', 'Unadjusted', '', 'Adjusted', '', 'Unadjusted', '', 'Adjusted', '']

    result_data.extend([header1, header2])

    # Process each model type
    for model_type in ['logistic', 'linear', 'ordinal']:
        if not model_groups[model_type]:
            continue

        model_name, coeff_label = model_info[model_type]

        # Add coefficient type subheader
        coeff_header = ['', coeff_label, 'p-value', coeff_label, 'p-value',
                        coeff_label, 'p-value', coeff_label, 'p-value',
                        coeff_label, 'p-value', coeff_label, 'p-value']
        result_data.append(coeff_header)

        # Add data rows for this model type
        for result in model_groups[model_type]:
            row_data = [result['outcome']]

            # For each ethnicity group: Black, East/Other Asian, South Asian
            for ethnicity in ['Black', 'East_Other_Asian', 'South_Asian']:
                # Unadjusted data
                coeff_formatted = format_coefficient_by_model_type(
                    model_type,
                    result[f'{ethnicity}_unadj_beta'],
                    result[f'{ethnicity}_unadj_beta_ci_lower'],
                    result[f'{ethnicity}_unadj_beta_ci_upper'],
                    result[f'{ethnicity}_unadj_or_rr'],
                    result[f'{ethnicity}_unadj_or_rr_ci_lower'],
                    result[f'{ethnicity}_unadj_or_rr_ci_upper']
                )

                p_formatted = format_p_value(result[f'{ethnicity}_unadj_p_value'])
                row_data.extend([coeff_formatted, p_formatted])

                # Adjusted data
                coeff_adj_formatted = format_coefficient_by_model_type(
                    model_type,
                    result[f'{ethnicity}_adj_beta'],
                    result[f'{ethnicity}_adj_beta_ci_lower'],
                    result[f'{ethnicity}_adj_beta_ci_upper'],
                    result[f'{ethnicity}_adj_or_rr'],
                    result[f'{ethnicity}_adj_or_rr_ci_lower'],
                    result[f'{ethnicity}_adj_or_rr_ci_upper']
                )

                p_adj_formatted = format_p_value(result[f'{ethnicity}_adj_p_value'])
                row_data.extend([coeff_adj_formatted, p_adj_formatted])

            result_data.append(row_data)

    # Generate output filename
    today = get_todays_date()
    output_file = f"FrozenEthnicityModelSummaryTable{today}.csv"

    # Write output
    write_table_data(output_file, result_data, OUTPUT_FORMAT)
    print(f"Frozen summary table written to: {output_file}")
    print(f"Format: {OUTPUT_FORMAT}")

    # Also create LaTeX version if currently in CSV format
    if OUTPUT_FORMAT == 'csv':
        latex_output_file = f"FrozenEthnicityModelSummaryTable{today}_latex.csv"
        write_table_data(latex_output_file, result_data, 'latex')
        print(f"LaTeX-compatible version written to: {latex_output_file}")

    print(f"Outcomes processed: {len(all_results)}")
    print(f"Total rows created: {len(result_data)}")


if __name__ == "__main__":
    create_frozen_summary_table()
