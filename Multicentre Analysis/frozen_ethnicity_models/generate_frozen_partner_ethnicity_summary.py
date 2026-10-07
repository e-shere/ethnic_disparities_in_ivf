#!/usr/bin/env python3
"""
Summary table of adjusted partner-ethnicity effects (reference: White partner) for
frozen-cycle outcomes, read from the latest partner run (INCLUDE_PARTNER_ETHNICITY=1).
Estimates are mutually adjusted for patient ethnicity, in the partner-restricted
cohort. No unadjusted or marginal estimates exist for partner ethnicity.

Run from the repo root, like generate_frozen_ethnicity_summary.py.
"""

import os
import pandas as pd

from generate_frozen_ethnicity_summary import (
    OUTPUT_FORMAT,
    write_table_data,
    get_todays_date,
    parse_results_dir,
    get_latest_results_dir,
    extract_ethnicity_data,
    transform_to_or_rr,
    format_coefficient_by_model_type,
    format_p_value,
    extract_outcome_name,
    get_model_type,
)

OUTCOMES = [
    'biochem_preg', 'clinical_preg', 'miscarriage', 'live_birth',
    'implant_cat', 'implant_rate',
]

PARTNER_TERMS = [
    ('partner_ethnicity_hfea_Black', 'Black'),
    ('partner_ethnicity_hfea_East/Other Asian', 'East_Other_Asian'),
    ('partner_ethnicity_hfea_South Asian', 'South_Asian'),
]


def process_partner_outcome(outcome_key, adj_dir):
    """Extract the adjusted partner-ethnicity coefficients for one outcome."""
    outcome_name = extract_outcome_name(outcome_key)
    adj_file = os.path.join(adj_dir, f"LR_results_no_interactions_{outcome_key}.csv")
    if not os.path.exists(adj_file):
        print(f"Warning: Adjusted file not found: {adj_file}")
        return None

    df_adj = pd.read_csv(adj_file, index_col=0)
    if not any(term in df_adj.index for term, _ in PARTNER_TERMS):
        raise RuntimeError(f"{adj_file} holds no partner-ethnicity terms; is this a partner run?")

    result = {'outcome': outcome_name}
    for term, label in PARTNER_TERMS:
        data = extract_ethnicity_data(df_adj, term)
        result[f'{label}_beta'] = data['estimate']
        result[f'{label}_beta_ci_lower'] = data['ci_lower']
        result[f'{label}_beta_ci_upper'] = data['ci_upper']
        result[f'{label}_p_value'] = data['p_value']
        (result[f'{label}_or_rr'], result[f'{label}_or_rr_ci_lower'],
         result[f'{label}_or_rr_ci_upper']) = transform_to_or_rr(
            data['estimate'], data['ci_lower'], data['ci_upper'])
    return result


def create_frozen_partner_summary_table():
    """Create the adjusted partner-ethnicity table for frozen cycles."""
    base_dir = "analysis/"
    adj_dir = get_latest_results_dir(base_dir, "Results_Adjusted_Frozen_", partner='partner')
    if adj_dir is None:
        print("No Results_Adjusted_Frozen_*_partner directory found")
        return
    # the resolver falls back to an unflagged (non-partner) directory if none match
    _, dir_partner = parse_results_dir(os.path.basename(adj_dir), "Results_Adjusted_Frozen_")
    if dir_partner != 'partner':
        raise RuntimeError(f"Latest adjusted frozen directory {adj_dir} is not a partner run")

    print(f"Using adjusted partner results from: {adj_dir}")

    all_results = []
    for outcome_key in OUTCOMES:
        print(f"Processing: {outcome_key}")
        result = process_partner_outcome(outcome_key, adj_dir)
        if result:
            all_results.append(result)

    if not all_results:
        print("No data extracted from files")
        return

    model_groups = {'linear': [], 'ordinal': [], 'logistic': []}
    for result in all_results:
        model_groups[get_model_type(result['outcome'])].append(result)

    coeff_labels = {'linear': 'β [95% CI]', 'ordinal': 'OR [95% CI]', 'logistic': 'OR [95% CI]'}

    ETHNICITY_HEADERS = ['Black partner', 'East/Other Asian partner', 'South Asian partner']
    header1 = ['']
    for name in ETHNICITY_HEADERS:
        header1 += [name, '']
    header2 = ['Outcome'] + ['Adjusted', ''] * len(ETHNICITY_HEADERS)
    result_data = [header1, header2]

    for model_type in ['linear', 'ordinal', 'logistic']:
        if not model_groups[model_type]:
            continue
        coeff_label = coeff_labels[model_type]
        result_data.append([''] + [coeff_label, 'p-value'] * len(ETHNICITY_HEADERS))

        for result in model_groups[model_type]:
            row_data = [result['outcome']]
            for _, label in PARTNER_TERMS:
                row_data.append(format_coefficient_by_model_type(
                    model_type,
                    result[f'{label}_beta'],
                    result[f'{label}_beta_ci_lower'],
                    result[f'{label}_beta_ci_upper'],
                    result[f'{label}_or_rr'],
                    result[f'{label}_or_rr_ci_lower'],
                    result[f'{label}_or_rr_ci_upper']))
                row_data.append(format_p_value(result[f'{label}_p_value']))
            result_data.append(row_data)

    today = get_todays_date()
    output_file = f"FrozenPartnerEthnicityModelSummaryTable{today}_partner.csv"
    write_table_data(output_file, result_data, OUTPUT_FORMAT)
    print(f"Frozen partner summary table written to: {output_file}")
    print(f"Format: {OUTPUT_FORMAT}")

    if OUTPUT_FORMAT == 'csv':
        latex_output_file = f"FrozenPartnerEthnicityModelSummaryTable{today}_partner_latex.csv"
        write_table_data(latex_output_file, result_data, 'latex')
        print(f"LaTeX-compatible version written to: {latex_output_file}")


if __name__ == "__main__":
    create_frozen_partner_summary_table()
