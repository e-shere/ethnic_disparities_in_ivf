#!/usr/bin/env python3
"""
Summary table of unadjusted and adjusted ethnicity effects for frozen-cycle outcomes,
from the latest Results_Unadjusted_Frozen_* and Results_Adjusted_Frozen_* runs
(filtered on INCLUDE_PARTNER_ETHNICITY if set), plus a companion FMI table.

    python analysis/frozen_ethnicity_models/generate_frozen_ethnicity_summary.py
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import csv

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mice_common import fraction_missing_information, N_IMPUTATIONS

# 'csv' (quoted) or 'latex' (pipe-separated, % escaped)
OUTPUT_FORMAT = 'csv'


def write_table_data(filename, data, format_type):
    """Write table data in the specified format"""
    with open(filename, 'w', newline='') as f:
        if format_type == 'csv':
            writer = csv.writer(f, quoting=csv.QUOTE_ALL)
            writer.writerows(data)
        elif format_type == 'latex':
            for row in data:
                processed_row = []
                for cell in row:
                    cell_str = str(cell) if cell is not None else ''
                    cell_str = cell_str.replace('%', '\\%')
                    processed_row.append(cell_str)
                f.write('|'.join(processed_row) + '\n')
        else:
            raise ValueError(f"Unknown format type: {format_type}")


def get_todays_date():
    """Get today's date in DDMMYYYY format"""
    return datetime.now().strftime("%d%m%Y")


def get_flag_suffix():
    """Filename tag for the partner flag ('_partner'/'_nopartner'); empty if
    INCLUDE_PARTNER_ETHNICITY is unset."""
    env_partner = os.environ.get('INCLUDE_PARTNER_ETHNICITY')
    if env_partner is None:
        return ''
    return '_partner' if env_partner.strip().lower() in ('1', 'true', 'yes') else '_nopartner'


# pipeline columns for the marginal difference vs White and its reference level
MARGINAL_COLUMNS = {
    'md': 'Marginal_Difference',
    'md_ci_lower': 'Marginal_Diff_CI_Lower',
    'md_ci_upper': 'Marginal_Diff_CI_Upper',
    'reference': 'Reference_Value',
    'reference_ci_lower': 'Reference_CI_Lower',
    'reference_ci_upper': 'Reference_CI_Upper',
}

DIFF_LABELS = {
    'logistic': 'RD [95% CI]',
    'ordinal': 'RD [95% CI]',
    'linear': 'Mean diff [95% CI]',
    'poisson': 'Count diff [95% CI]',
}

def diff_decimals(model_type):
    """Counts read better with 2 decimals; probabilities and rates need 3."""
    return 2 if model_type == 'poisson' else 3

def extract_ethnicity_data(df, ethnicity_term):
    """Extract estimate, confidence interval, and p-value for specific ethnicity term"""
    if ethnicity_term in df.index:
        ethnicity_data = df.loc[ethnicity_term]
    else:
        ethnicity_rows = df[df.iloc[:, 0] == ethnicity_term]
        if not ethnicity_rows.empty:
            ethnicity_data = ethnicity_rows.iloc[0]
        else:
            empty = {'estimate': np.nan, 'ci_lower': np.nan,
                     'ci_upper': np.nan, 'p_value': np.nan, 'df': np.nan}
            empty.update({k: np.nan for k in MARGINAL_COLUMNS})
            return empty

    result = {}

    result['estimate'] = float(ethnicity_data['Coefficient']) if not pd.isna(ethnicity_data['Coefficient']) else np.nan
    result['ci_lower'] = float(ethnicity_data['CI_Lower']) if not pd.isna(ethnicity_data['CI_Lower']) else np.nan
    result['ci_upper'] = float(ethnicity_data['CI_Upper']) if not pd.isna(ethnicity_data['CI_Upper']) else np.nan
    result['p_value'] = float(ethnicity_data['P_value']) if not pd.isna(ethnicity_data['P_value']) else np.nan
    # Rubin df (for FMI) and the marginal columns are missing from older results
    result['df'] = (float(ethnicity_data['DF'])
                    if 'DF' in ethnicity_data.index and not pd.isna(ethnicity_data['DF'])
                    else np.nan)

    for key, col in MARGINAL_COLUMNS.items():
        result[key] = (float(ethnicity_data[col])
                       if col in ethnicity_data.index and not pd.isna(ethnicity_data[col])
                       else np.nan)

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
        return format_beta_ci(beta, ci_lower, ci_upper, decimals=3)
    else:  # logistic or ordinal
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
    if '_results_no_interactions_' in basename:
        name = basename.split('_results_no_interactions_')[1].replace('.csv', '')
    else:
        name = basename.replace('.csv', '')

    outcome_mapping = {
        'live_birth': 'Live Birth',
        'biochem_preg': 'Biochemical Pregnancy',
        'clinical_preg': 'Clinical Pregnancy',
        'miscarriage': 'Miscarriage',
        'implant_cat': 'Implantation Category',
        'implant_rate': 'Implantation Rate',
    }

    return outcome_mapping.get(name, name.replace('_', ' ').title())


def get_model_type(outcome_name):
    """Determine the model type for the outcome"""
    linear_models = [
        'Implantation Rate',
    ]

    ordinal_models = [
        'Implantation Category',
    ]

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
        unadj_file = os.path.join(unadj_dir, f"LR_results_no_interactions_{outcome_key}.csv")
        adj_file = os.path.join(adj_dir, f"LR_results_no_interactions_{outcome_key}.csv")

        if not os.path.exists(unadj_file):
            print(f"Warning: Unadjusted file not found: {unadj_file}")
            return None
        if not os.path.exists(adj_file):
            print(f"Warning: Adjusted file not found: {adj_file}")
            return None

        df_unadj = pd.read_csv(unadj_file, index_col=0)
        df_adj = pd.read_csv(adj_file, index_col=0)

        result = {'outcome': outcome_name,
                  'reference_unadj': np.nan, 'reference_unadj_ci_lower': np.nan,
                  'reference_unadj_ci_upper': np.nan,
                  'reference_adj': np.nan, 'reference_adj_ci_lower': np.nan,
                  'reference_adj_ci_upper': np.nan}

        ethnicity_terms = [
            'ethnicity_hfea_Black',
            'ethnicity_hfea_East/Other Asian',
            'ethnicity_hfea_South Asian'
        ]

        ethnicity_labels = ['Black', 'East_Other_Asian', 'South_Asian']

        for term, label in zip(ethnicity_terms, ethnicity_labels):
            unadj_data = extract_ethnicity_data(df_unadj, term)

            result[f'{label}_unadj_beta'] = unadj_data['estimate']
            result[f'{label}_unadj_beta_ci_lower'] = unadj_data['ci_lower']
            result[f'{label}_unadj_beta_ci_upper'] = unadj_data['ci_upper']
            result[f'{label}_unadj_p_value'] = unadj_data['p_value']
            result[f'{label}_unadj_df'] = unadj_data['df']

            or_rr, ci_lower, ci_upper = transform_to_or_rr(
                unadj_data['estimate'],
                unadj_data['ci_lower'],
                unadj_data['ci_upper']
            )
            result[f'{label}_unadj_or_rr'] = or_rr
            result[f'{label}_unadj_or_rr_ci_lower'] = ci_lower
            result[f'{label}_unadj_or_rr_ci_upper'] = ci_upper

            result[f'{label}_unadj_md'] = unadj_data['md']
            result[f'{label}_unadj_md_ci_lower'] = unadj_data['md_ci_lower']
            result[f'{label}_unadj_md_ci_upper'] = unadj_data['md_ci_upper']

            adj_data = extract_ethnicity_data(df_adj, term)

            result[f'{label}_adj_beta'] = adj_data['estimate']
            result[f'{label}_adj_beta_ci_lower'] = adj_data['ci_lower']
            result[f'{label}_adj_beta_ci_upper'] = adj_data['ci_upper']
            result[f'{label}_adj_p_value'] = adj_data['p_value']
            result[f'{label}_adj_df'] = adj_data['df']

            or_rr_adj, ci_lower_adj, ci_upper_adj = transform_to_or_rr(
                adj_data['estimate'],
                adj_data['ci_lower'],
                adj_data['ci_upper']
            )
            result[f'{label}_adj_or_rr'] = or_rr_adj
            result[f'{label}_adj_or_rr_ci_lower'] = ci_lower_adj
            result[f'{label}_adj_or_rr_ci_upper'] = ci_upper_adj

            result[f'{label}_adj_md'] = adj_data['md']
            result[f'{label}_adj_md_ci_lower'] = adj_data['md_ci_lower']
            result[f'{label}_adj_md_ci_upper'] = adj_data['md_ci_upper']

            # reference level is per model: unadjusted = observed White rate (model is
            # saturated in ethnicity); adjusted = standardised over the whole cohort
            if pd.isna(result['reference_unadj']):
                result['reference_unadj'] = unadj_data['reference']
                result['reference_unadj_ci_lower'] = unadj_data['reference_ci_lower']
                result['reference_unadj_ci_upper'] = unadj_data['reference_ci_upper']
            if pd.isna(result['reference_adj']):
                result['reference_adj'] = adj_data['reference']
                result['reference_adj_ci_lower'] = adj_data['reference_ci_lower']
                result['reference_adj_ci_upper'] = adj_data['reference_ci_upper']

        return result

    except Exception as e:
        print(f"Error processing {outcome_key}: {e}")
        return None



def parse_results_dir(name, prefix):
    """Parse prefix_DDMMYYYY[_partner|_nopartner] into (date, tag or None).
    Returns None if the name does not match."""
    if not name.startswith(prefix):
        return None

    tokens = name[len(prefix):].split('_')
    for i, tok in enumerate(tokens):
        if len(tok) == 8 and tok.isdigit():
            try:
                dir_date = datetime.strptime(tok, "%d%m%Y")
            except ValueError:
                continue
            rest = tokens[i + 1:]
            return dir_date, (rest[0].lower() if rest else None)
    return None


def get_latest_results_dir(base_dir, prefix, partner=None):
    """Latest results directory for `prefix`. `partner` defaults from
    INCLUDE_PARTNER_ETHNICITY (unset: no filter); untagged directories match any.
    Raises if several directories tie on the latest date."""
    if partner is None:
        env_partner = os.environ.get('INCLUDE_PARTNER_ETHNICITY')
        if env_partner is not None:
            partner = 'partner' if env_partner.strip().lower() in ('1', 'true', 'yes') else 'nopartner'
    partner = partner.strip().lower() if partner else None

    candidates = []
    for item in sorted(os.listdir(base_dir)):
        path = os.path.join(base_dir, item)
        if not os.path.isdir(path):
            continue
        # skip directories without pooled results (aborted or still-running pipelines)
        if not any(f.endswith('.csv') and '_results_no_interactions_' in f
                   for f in os.listdir(path)):
            continue
        parsed = parse_results_dir(item, prefix)
        if parsed is None:
            continue
        dir_date, dir_partner = parsed
        if partner is not None and dir_partner is not None and dir_partner != partner:
            continue
        candidates.append((dir_date, path))

    if not candidates:
        return None

    latest_date = max(d for d, _ in candidates)
    winners = [p for d, p in candidates if d == latest_date]
    if len(winners) > 1:
        raise RuntimeError(
            f"Several {prefix}* directories share the latest date "
            f"({latest_date:%d%m%Y}): {winners}. Set INCLUDE_PARTNER_ETHNICITY to pick one."
        )

    # untagged directories match any request, so warn when one is chosen
    chosen = winners[0]
    if partner is not None:
        _, chosen_partner = parse_results_dir(os.path.basename(chosen), prefix)
        if chosen_partner is None:
            print(f"WARNING: no results directory matches partner={partner!r}; "
                  f"falling back to the pre-flag directory {chosen}")
    return chosen


def create_frozen_summary_table():
    """Create frozen cycle ethnicity summary table combining all files"""

    base_dir = "analysis/"
    
    unadj_dir = get_latest_results_dir(base_dir, "Results_Unadjusted_Frozen_")
    adj_dir = get_latest_results_dir(base_dir, "Results_Adjusted_Frozen_")

    print(f"Include partner ethnicity: {os.environ.get('INCLUDE_PARTNER_ETHNICITY', '(unset - not filtered)')}")

    if not unadj_dir or not adj_dir:
        print("Could not find Results_Unadjusted_Frozen_* and Results_Adjusted_Frozen_* directories")
        return

    print(f"Using unadjusted results from: {unadj_dir}")
    print(f"Using adjusted results from: {adj_dir}")

    outcomes = [
        'biochem_preg',
        'clinical_preg',
        'miscarriage',
        'live_birth',
        'implant_cat',
        'implant_rate',
    ]

    print(f"Processing {len(outcomes)} outcomes")

    all_results = []
    for outcome_key in outcomes:
        print(f"Processing: {outcome_key}")
        result = process_frozen_outcome(outcome_key, unadj_dir, adj_dir)
        if result:
            all_results.append(result)

    if not all_results:
        print("No data extracted from files")
        return

    result_data = []

    model_groups = {
        'linear': [],
        'ordinal': [],
        'logistic': []
    }

    for result in all_results:
        model_type = get_model_type(result['outcome'])
        model_groups[model_type].append(result)

    model_info = {
        'linear': ('Linear Regression Models', 'β [95% CI]'),
        'ordinal': ('Ordinal Logistic Regression Models', 'OR [95% CI]'),
        'logistic': ('Logistic Regression Models', 'OR [95% CI]')
    }

    # each ethnicity group spans 6 columns: unadjusted coeff/p/diff, adjusted coeff/p/diff
    ETHNICITY_HEADERS = ['Black', 'East/Other Asian', 'South Asian']
    header1 = ['', 'Reference (White)', '']
    for name in ETHNICITY_HEADERS:
        header1 += [name] + [''] * 5
    header2 = ['Outcome', 'Unadjusted', 'Adjusted']
    for _ in ETHNICITY_HEADERS:
        header2 += ['Unadjusted', '', '', 'Adjusted', '', '']

    result_data.extend([header1, header2])

    for model_type in ['logistic', 'linear', 'ordinal']:
        if not model_groups[model_type]:
            continue

        model_name, coeff_label = model_info[model_type]

        diff_label = DIFF_LABELS[model_type]
        coeff_header = ['', '', '']
        for _ in ETHNICITY_HEADERS:
            coeff_header += [coeff_label, 'p-value', diff_label] * 2
        result_data.append(coeff_header)

        for result in model_groups[model_type]:
            decimals = diff_decimals(model_type)
            row_data = [result['outcome'],
                        format_beta_ci(result['reference_unadj'],
                                       result['reference_unadj_ci_lower'],
                                       result['reference_unadj_ci_upper'], decimals=decimals),
                        format_beta_ci(result['reference_adj'],
                                       result['reference_adj_ci_lower'],
                                       result['reference_adj_ci_upper'], decimals=decimals)]

            for ethnicity in ['Black', 'East_Other_Asian', 'South_Asian']:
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
                md_formatted = format_beta_ci(result[f'{ethnicity}_unadj_md'],
                                              result[f'{ethnicity}_unadj_md_ci_lower'],
                                              result[f'{ethnicity}_unadj_md_ci_upper'],
                                              decimals=decimals)
                row_data.extend([coeff_formatted, p_formatted, md_formatted])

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
                md_adj_formatted = format_beta_ci(result[f'{ethnicity}_adj_md'],
                                                  result[f'{ethnicity}_adj_md_ci_lower'],
                                                  result[f'{ethnicity}_adj_md_ci_upper'],
                                                  decimals=decimals)
                row_data.extend([coeff_adj_formatted, p_adj_formatted, md_adj_formatted])

            result_data.append(row_data)

    today = get_todays_date()
    suffix = get_flag_suffix()
    output_file = f"FrozenEthnicityModelSummaryTable{today}{suffix}.csv"

    write_table_data(output_file, result_data, OUTPUT_FORMAT)
    print(f"Frozen summary table written to: {output_file}")

    # fraction of missing information per contrast; rule of thumb m ~ 100 * FMI
    fmi_rows = []
    for result in all_results:
        for ethnicity in ['Black', 'East_Other_Asian', 'South_Asian']:
            for arm in ('unadj', 'adj'):
                dof = result.get(f'{ethnicity}_{arm}_df', np.nan)
                fmi_rows.append({
                    'Outcome': result['outcome'],
                    'Ethnicity': ethnicity.replace('_', ' '),
                    'Model': 'Unadjusted' if arm == 'unadj' else 'Adjusted',
                    'Imputations': N_IMPUTATIONS,
                    'DF': dof,
                    'FMI': fraction_missing_information(dof),
                })
    fmi_frame = pd.DataFrame(fmi_rows)
    fmi_frame['Suggested_m'] = np.ceil(100 * fmi_frame['FMI'])
    fmi_file = f"FrozenEthnicityModelSummaryTable{today}{suffix}_FMI.csv"
    fmi_frame.round(4).to_csv(fmi_file, index=False)
    print(f"Fraction of missing information written to: {fmi_file}"
          f"  (max FMI {fmi_frame['FMI'].max():.3f})")

    # pool_scalar sets DF = 1e6 exactly when between-imputation variance is zero;
    # expected for unadjusted models (nothing imputed), suspicious otherwise
    degenerate = fmi_frame[fmi_frame['DF'] == 1e6]
    if len(degenerate):
        by_arm = degenerate.groupby('Model').size().to_dict()
        print(f"  note: {len(degenerate)} of {len(fmi_frame)} contrasts have zero "
              f"between-imputation variance {by_arm}. Expected for unadjusted "
              f"models; on an adjusted model it would mean the imputations were "
              f"identical.")
    print(f"Format: {OUTPUT_FORMAT}")

    if OUTPUT_FORMAT == 'csv':
        latex_output_file = f"FrozenEthnicityModelSummaryTable{today}{suffix}_latex.csv"
        write_table_data(latex_output_file, result_data, 'latex')
        print(f"LaTeX-compatible version written to: {latex_output_file}")

    print(f"Outcomes processed: {len(all_results)}")
    print(f"Total rows created: {len(result_data)}")


if __name__ == "__main__":
    create_frozen_summary_table()
