import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from analysis_utils import calculate_wilson_ci, perform_statistical_test, format_p_value, calculate_t_based_ci
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Helper functions

def _filter_dataframe(data_df, filters_config, table_name_for_warning="N/A"):
    """
    Filters a DataFrame based on a configuration dictionary.
    """
    if not filters_config:
        return data_df.copy()
    
    filtered_df = data_df.copy()
    for col, filter_config in filters_config.items():
        if col not in filtered_df.columns:
            print(f"Warning: Filter column '{col}' not found in data for table '{table_name_for_warning}'.")
            continue
        
        # Operate on the current state of filtered_df[col]
        current_series_for_col = filtered_df[col] 
        
        if isinstance(filter_config, dict):
            if filter_config.get('notna', False):
                filtered_df = filtered_df[current_series_for_col.notna()]
                current_series_for_col = filtered_df.get(col, pd.Series(dtype='object')) # Re-fetch after filter

            if not current_series_for_col.empty: # Proceed only if column still has data
                numeric_series_for_filter = pd.to_numeric(current_series_for_col, errors='coerce')
                if 'min' in filter_config and filter_config['min'] is not None:
                    filtered_df = filtered_df[numeric_series_for_filter >= filter_config['min']]
                    current_series_for_col = filtered_df.get(col, pd.Series(dtype='object')) # Re-fetch
                    numeric_series_for_filter = pd.to_numeric(current_series_for_col, errors='coerce') if not current_series_for_col.empty else current_series_for_col


                if 'max' in filter_config and filter_config['max'] is not None and not current_series_for_col.empty:
                    filtered_df = filtered_df[numeric_series_for_filter <= filter_config['max']]
                    current_series_for_col = filtered_df.get(col, pd.Series(dtype='object')) # Re-fetch
                    numeric_series_for_filter = pd.to_numeric(current_series_for_col, errors='coerce') if not current_series_for_col.empty else current_series_for_col

                if 'eq' in filter_config and filter_config['eq'] is not None and not current_series_for_col.empty:
                    filtered_df = filtered_df[current_series_for_col == filter_config['eq']]
                    current_series_for_col = filtered_df.get(col, pd.Series(dtype='object')) # Re-fetch
                
        elif isinstance(filter_config, list): # List for isin filter
            filtered_df = filtered_df[current_series_for_col.isin(filter_config)]
        elif filter_config is not None: # Single value equality filter (ensure filter_config is not None itself)
            filtered_df = filtered_df[current_series_for_col == filter_config]
            
    return filtered_df

def _create_summary_pivot(
    data_df, value_col, index_col, columns_col,
    group_processing_func, 
    desired_stats_order, 
    col_name_format="{col_val} {stat_val}",
    overall_prefix_for_col_val="",
    nan_fill_value=np.nan,
    sort_columns_col_values=True,
    add_overall=True  # New parameter to control overall statistics
):
    if data_df.empty:
        return pd.DataFrame()
    critical_cols = {'value_col': value_col, 'index_col': index_col}
    if columns_col:
        critical_cols['columns_col'] = columns_col
    
    for name, col_val in critical_cols.items():
        if col_val not in data_df.columns:
            print(f"Warning: {name}='{col_val}' not found in data_df.")
            return pd.DataFrame()

    data_to_pivot = data_df.copy()

    if columns_col:
        grouped = data_to_pivot.groupby([index_col, columns_col], observed=True)[value_col]
        results_dict = {}

        # Calculate overall statistics if requested
        if add_overall:
            # Calculate overall stats for each column category (overall row)
            for col_cat in data_to_pivot[columns_col].unique():
                col_data = data_to_pivot[data_to_pivot[columns_col] == col_cat][value_col]
                overall_stats = group_processing_func(col_data)
                for stat_name, stat_value in overall_stats.items():
                    final_col_name = col_name_format.format(col_val=str(col_cat), stat_val=str(stat_name)).strip()
                    if final_col_name not in results_dict:
                        results_dict[final_col_name] = {}
                    results_dict[final_col_name]["Overall"] = stat_value

            # Calculate overall stats for each index category (overall column)
            for idx_val in data_to_pivot[index_col].unique():
                idx_data = data_to_pivot[data_to_pivot[index_col] == idx_val][value_col]
                overall_stats = group_processing_func(idx_data)
                for stat_name, stat_value in overall_stats.items():
                    final_col_name = col_name_format.format(col_val="Overall", stat_val=str(stat_name)).strip()
                    if final_col_name not in results_dict:
                        results_dict[final_col_name] = {}
                    results_dict[final_col_name][idx_val] = stat_value

            # Calculate grand overall (intersection of overall row and column)
            grand_overall_stats = group_processing_func(data_to_pivot[value_col])
            for stat_name, stat_value in grand_overall_stats.items():
                final_col_name = col_name_format.format(col_val="Overall", stat_val=str(stat_name)).strip()
                if final_col_name not in results_dict:
                    results_dict[final_col_name] = {}
                results_dict[final_col_name]["Overall"] = stat_value

        for (idx_val, col_cat_val), group_series in grouped:
            stats_series = group_processing_func(group_series)
            for stat_name, stat_value in stats_series.items():
                final_col_name = col_name_format.format(col_val=str(col_cat_val), stat_val=str(stat_name)).strip()
                if final_col_name not in results_dict:
                    results_dict[final_col_name] = {}
                results_dict[final_col_name][idx_val] = stat_value
        
        if not results_dict:
            return pd.DataFrame().fillna(nan_fill_value)
        final_df = pd.DataFrame(results_dict)

        unique_col_cats_original = data_to_pivot[columns_col].unique()
        if sort_columns_col_values:
            non_nan_cats = sorted([c for c in unique_col_cats_original if pd.notna(c)], key=lambda x: str(x))
            has_nan_cat = any(pd.isna(c) for c in unique_col_cats_original)
            unique_col_cats_to_iterate = non_nan_cats
            if has_nan_cat:
                unique_col_cats_to_iterate.append(np.nan)
        else:
            unique_col_cats_to_iterate = unique_col_cats_original
            
        # Add "Overall" to the column categories if we're adding overall stats
        if add_overall:
            unique_col_cats_to_iterate = list(unique_col_cats_to_iterate) + ["Overall"]
            
        ordered_display_cols = [
            col_name_format.format(col_val=("nan" if pd.isna(cat) else str(cat)), stat_val=str(stat_suffix)).strip()
            for cat in unique_col_cats_to_iterate
            for stat_suffix in desired_stats_order
        ]
        final_df = final_df.reindex(columns=[col for col in ordered_display_cols if col in final_df.columns])

        # Ensure Overall row is last
        if add_overall and "Overall" in final_df.index:
            final_df = pd.concat([final_df.drop("Overall"), final_df.loc[["Overall"]]])

    else: # No columns_col
        grouped = data_to_pivot.groupby(index_col, observed=True)[value_col]
        processed_groups_list = []
        
        # First add all non-overall rows
        for idx_val, group_series in grouped:
            stats_series = group_processing_func(group_series)
            stats_series.name = idx_val
            processed_groups_list.append(stats_series)
            
        # Then add overall stats if requested
        if add_overall:
            overall_stats = group_processing_func(data_to_pivot[value_col])
            overall_stats.name = "Overall"
            processed_groups_list.append(overall_stats)
            
        if not processed_groups_list:
            return pd.DataFrame().fillna(nan_fill_value)
        final_df = pd.DataFrame(processed_groups_list)
        
        final_df = final_df.reindex(columns=[stat for stat in desired_stats_order if stat in final_df.columns])

        # Renaming logic for no columns_col:
        # Columns are currently stat_names. Apply formatting if prefix is set or format is non-basic.
        needs_rename = bool(overall_prefix_for_col_val) or (col_name_format != "{stat_val}")
        if needs_rename:
            fmt_to_use = col_name_format
            if overall_prefix_for_col_val and col_name_format == "{stat_val}":
                fmt_to_use = "{col_val} {stat_val}" # Default way to use prefix if format is basic

            final_df = final_df.rename(columns=lambda stat_name: fmt_to_use.format(
                col_val=overall_prefix_for_col_val, stat_val=stat_name
            ).strip())
            
    return final_df.fillna(nan_fill_value)


def _add_statistical_tests(result_table, data_df, config):
    """
    Adds statistical test results to the table if statistical tests are configured.
    Supports stratified testing within subgroups.
    
    Args:
        result_table (pd.DataFrame): The generated table from analysis
        data_df (pd.DataFrame): The original filtered data
        config (dict): Configuration dictionary containing statistical test settings
    
    Returns:
        pd.DataFrame: Table with statistical test results added
    """
    stats_config = config.get("statistical_tests", {})
    if not stats_config.get("enabled", False):
        return result_table
    
    # Get test parameters
    test_type = stats_config.get("test_type")
    reference_group = stats_config.get("reference_group", "White")
    compared_groups = stats_config.get("compared_groups")
    alpha = stats_config.get("alpha", 0.05)
    
    # Determine columns and values based on analysis type
    analysis_type = config.get("analysis_type")
    
    try:
        if analysis_type == "descriptive_stats":
            value_col = config["value_column"]
            group_col = config["index_column"]
            
        elif analysis_type == "rate_stats":
            value_col = config["outcome_column"]
            group_col = config.get("group_by_column")
            
        elif analysis_type == "categorical_stats":
            value_col = config["value_column"]
            group_col = config.get("grouping_column")
            
        else:
            print(f"Statistical tests not supported for analysis type: {analysis_type}")
            return result_table
        
        # Check if we have the required columns
        if not value_col or not group_col:
            print(f"Missing required columns for statistical test: value_col={value_col}, group_col={group_col}")
            return result_table
        
        if value_col not in data_df.columns or group_col not in data_df.columns:
            print(f"Required columns not found in data: {value_col}, {group_col}")
            return result_table
        
        # Apply same filters as used in the analysis
        filtered_df = _filter_dataframe(data_df, config.get("filters"), config.get('table_name', 'N/A'))
        
        # Check if this is a stratified table (has columns_column)
        columns_col = config.get("columns_column")
        has_stratification = columns_col and columns_col in filtered_df.columns
        
        # Check if this is a categorical table that needs category-specific testing
        is_categorical_stratified = (analysis_type == "categorical_stats" and 
                                   not has_stratification and 
                                   test_type == "chi_squared")
        
        if is_categorical_stratified:
            # For categorical tables, perform separate tests for each category
            result_table = _perform_categorical_stratified_tests(
                result_table, filtered_df, value_col, group_col,
                test_type, reference_group, compared_groups, alpha
            )
        elif has_stratification:
            # For stratified tables, we need to determine which variable to stratify by
            # and which variable to test within each stratum
            
            # If the reference_group is in the columns_column, we test columns_column differences within each group_col stratum
            # If the reference_group is in the group_col, we test group_col differences within each columns_column stratum
            
            if reference_group in filtered_df[columns_col].values:
                # Test columns_column differences within each group_col stratum
                strat_col = group_col
                test_col = columns_col
            elif reference_group in filtered_df[group_col].values:
                # Test group_col differences within each columns_column stratum
                strat_col = columns_col
                test_col = group_col
            else:
                # Default: test columns_column differences within each group_col stratum
                strat_col = group_col
                test_col = columns_col
            
            # Perform stratified testing (within each subgroup)
            result_table = _perform_stratified_statistical_tests(
                result_table, filtered_df, value_col, test_col, strat_col,
                test_type, reference_group, compared_groups, alpha
            )
        else:
            # Perform overall testing (current behavior)
            result_table = _perform_overall_statistical_test(
                result_table, filtered_df, value_col, group_col,
                test_type, reference_group, compared_groups, alpha
            )
        
    except Exception as e:
        print(f"Error performing statistical test: {e}")
        # Add error column instead of failing
        result_table['Statistical Test Error'] = f"Error: {str(e)}"
    
    return result_table


def _perform_overall_statistical_test(result_table, filtered_df, value_col, group_col,
                                      test_type, reference_group, compared_groups, alpha):
    """
    Performs overall statistical test (original behavior).
    
    Args:
        result_table (pd.DataFrame): The generated table from analysis
        filtered_df (pd.DataFrame): The filtered data
        value_col (str): Column containing values to test
        group_col (str): Column containing group labels
        test_type (str): Type of statistical test
        reference_group (str): Reference group for comparisons
        compared_groups (list): Groups to compare
        alpha (float): Significance level
    
    Returns:
        pd.DataFrame: Table with overall statistical test results added
    """
    # Perform statistical test
    test_results = perform_statistical_test(
        filtered_df, 
        value_col, 
        group_col, 
        test_type, 
        reference_group, 
        compared_groups
    )
    
    # Add p-value columns to the result table
    if test_results and 'overall_p' in test_results:
        # Create a new column for overall p-value
        result_table['Overall P-value'] = format_p_value(test_results['overall_p'], alpha)
        
        # Add pairwise p-values as individual row values
        if 'pairwise_p' in test_results and test_results['pairwise_p']:
            # Initialize the column with empty strings
            result_table['Pairwise P-values'] = ""
            
            # Set reference group to "ref"
            if reference_group in result_table.index:
                result_table.loc[reference_group, 'Pairwise P-values'] = "ref"
            
            # Set p-values for each comparison group
            for comparison, p_val in test_results['pairwise_p'].items():
                # Extract the group name from comparison (format: "Group_vs_Reference")
                group_name = comparison.split('_vs_')[0]
                formatted_p = format_p_value(p_val, alpha)
                
                if group_name in result_table.index:
                    result_table.loc[group_name, 'Pairwise P-values'] = formatted_p
    
    return result_table


def _perform_stratified_statistical_tests(result_table, filtered_df, value_col, group_col, columns_col,
                                          test_type, reference_group, compared_groups, alpha):
    """
    Performs stratified statistical tests within each subgroup.
    
    Args:
        result_table (pd.DataFrame): The generated table from analysis
        filtered_df (pd.DataFrame): The filtered data
        value_col (str): Column containing values to test
        group_col (str): Column containing group labels
        columns_col (str): Column containing stratification variable
        test_type (str): Type of statistical test
        reference_group (str): Reference group for comparisons
        compared_groups (list): Groups to compare
        alpha (float): Significance level
    
    Returns:
        pd.DataFrame: Table with stratified statistical test results added
    """
    # Get unique strata and unique groups from the columns
    strata = filtered_df[columns_col].unique()
    groups = filtered_df[group_col].unique()
    
    # Store results for each stratum
    stratum_overall_p = {}
    stratum_pairwise_p = {}
    
    # Perform statistical test within each stratum
    for stratum in strata:
        stratum_data = filtered_df[filtered_df[columns_col] == stratum]
        
        if len(stratum_data) == 0:
            continue
            
        # Perform statistical test for this stratum
        test_results = perform_statistical_test(
            stratum_data, 
            value_col, 
            group_col, 
            test_type, 
            reference_group, 
            compared_groups
        )
        
        if test_results:
            # Store overall p-value for this stratum
            if 'overall_p' in test_results:
                stratum_overall_p[stratum] = test_results['overall_p']
            
            # Store pairwise p-values for this stratum
            if 'pairwise_p' in test_results and test_results['pairwise_p']:
                stratum_pairwise_p[stratum] = test_results['pairwise_p']
    
    # Also perform overall test across all strata
    overall_test_results = perform_statistical_test(
        filtered_df, 
        value_col, 
        group_col, 
        test_type, 
        reference_group, 
        compared_groups
    )
    
    # Create Overall P-value column with stratum-specific p-values
    result_table['Overall P-value'] = ""
    
    # Add stratum-specific p-values to corresponding rows
    for stratum in strata:
        if stratum in stratum_overall_p and stratum in result_table.index:
            result_table.loc[stratum, 'Overall P-value'] = format_p_value(stratum_overall_p[stratum], alpha)
    
    # Add overall p-value to Overall row
    if overall_test_results and 'overall_p' in overall_test_results and 'Overall' in result_table.index:
        result_table.loc['Overall', 'Overall P-value'] = format_p_value(overall_test_results['overall_p'], alpha)
    
    # Add pairwise p-value columns after each ethnicity group
    # Get the column structure to understand where to insert pairwise columns
    columns = result_table.columns.tolist()
    
    # Find ethnicity groups from the column names
    ethnicity_groups = []
    for col in columns:
        for group in groups:
            if col.startswith(f'{group} '):
                if group not in ethnicity_groups:
                    ethnicity_groups.append(group)
                break
    
    # Add pairwise p-value columns after each ethnicity group
    new_columns = []
    for col in columns:
        new_columns.append(col)
        
        # Check if this is the last column for an ethnicity group
        for group in ethnicity_groups:
            if col.startswith(f'{group} '):
                # Check if this is the last column for this group
                group_cols = [c for c in columns if c.startswith(f'{group} ')]
                if col == group_cols[-1]:  # This is the last column for this group
                    pairwise_col = f'{group} P-value'
                    new_columns.append(pairwise_col)
                    
                    # Initialize the pairwise column
                    result_table[pairwise_col] = ""
                    
                    # Add overall pairwise p-values
                    if overall_test_results and 'pairwise_p' in overall_test_results and overall_test_results['pairwise_p']:
                        if group == reference_group and 'Overall' in result_table.index:
                            result_table.loc['Overall', pairwise_col] = "ref"
                        else:
                            for comparison, p_val in overall_test_results['pairwise_p'].items():
                                group_name = comparison.split('_vs_')[0]
                                if group_name == group and 'Overall' in result_table.index:
                                    formatted_p = format_p_value(p_val, alpha)
                                    result_table.loc['Overall', pairwise_col] = formatted_p
                    
                    # Add stratified pairwise p-values
                    for stratum in strata:
                        if stratum in stratum_pairwise_p and stratum in result_table.index:
                            if group == reference_group:
                                result_table.loc[stratum, pairwise_col] = "ref"
                            else:
                                for comparison, p_val in stratum_pairwise_p[stratum].items():
                                    group_name = comparison.split('_vs_')[0]
                                    if group_name == group:
                                        formatted_p = format_p_value(p_val, alpha)
                                        result_table.loc[stratum, pairwise_col] = formatted_p
                    break
    
    # Reorder columns to match the new structure
    result_table = result_table[new_columns]
    
    return result_table


def _perform_categorical_stratified_tests(result_table, filtered_df, value_col, group_col,
                                        test_type, reference_group, compared_groups, alpha):
    """
    Performs stratified statistical tests for categorical tables.
    For each category in the value_col, performs a chi-squared test comparing ethnicities.
    
    Args:
        result_table (pd.DataFrame): The generated table from analysis
        filtered_df (pd.DataFrame): The filtered data
        value_col (str): Column containing categorical values
        group_col (str): Column containing group labels (ethnicities)
        test_type (str): Type of statistical test (should be 'chi_squared')
        reference_group (str): Reference group for comparisons
        compared_groups (list): Groups to compare
        alpha (float): Significance level
    
    Returns:
        pd.DataFrame: Table with category-specific statistical test results added
    """
    # Get all unique categories from the value column
    categories = filtered_df[value_col].unique()
    
    # Store results for each category
    category_p_values = {}
    category_pairwise_p_values = {}
    
    # Perform chi-squared test for each category
    for category in categories:
        # Filter data to include only this category
        category_data = filtered_df[filtered_df[value_col] == category]
        
        if len(category_data) == 0:
            continue
            
        # Create a binary indicator for this category vs all others
        # For chi-squared test, we need to test if the proportion of this category
        # differs across ethnicities
        
        # Create contingency table: ethnicity vs (this category, all other categories)
        all_data_binary = filtered_df.copy()
        all_data_binary['category_indicator'] = (all_data_binary[value_col] == category).astype(int)
        
        # Perform chi-squared test
        test_results = perform_statistical_test(
            all_data_binary, 
            'category_indicator', 
            group_col, 
            test_type, 
            reference_group, 
            compared_groups
        )
        
        if test_results and 'overall_p' in test_results:
            category_p_values[category] = test_results['overall_p']
            
            # Also extract pairwise p-values if available
            if 'pairwise_p' in test_results and test_results['pairwise_p']:
                category_pairwise_p_values[category] = test_results['pairwise_p']
    
    # Add Overall P-value column
    if 'Overall P-value' not in result_table.columns:
        result_table['Overall P-value'] = ''
    
    # Add p-values to the result table
    # For categorical tables, we need to find the percentage rows for each category
    for category in categories:
        if category in category_p_values:
            # Find the percentage row for this category
            category_percent_pattern = f"{category} %"
            
            # Look for rows that match this category
            for row_idx in result_table.index:
                if category_percent_pattern == str(row_idx):
                    formatted_p = format_p_value(category_p_values[category], alpha)
                    result_table.loc[row_idx, 'Overall P-value'] = formatted_p
                    break
    
    # Add pairwise p-value columns for each ethnicity group (Format 1)
    # Create individual columns like "Black P-value", "South Asian P-value", etc.
    for group in compared_groups:
        if group != reference_group:  # Don't create a column for the reference group
            pairwise_col = f'{group} P-value'
            result_table[pairwise_col] = ""
            
            # Add pairwise p-values for each category where significant
            for category in categories:
                if category in category_pairwise_p_values:
                    pairwise_dict = category_pairwise_p_values[category]
                    comparison_key = f"{group}_vs_{reference_group}"
                    
                    if comparison_key in pairwise_dict:
                        # Find the percentage row for this category
                        category_percent_pattern = f"{category} %"
                        
                        for row_idx in result_table.index:
                            if category_percent_pattern == str(row_idx):
                                formatted_pairwise_p = format_p_value(pairwise_dict[comparison_key], alpha)
                                result_table.loc[row_idx, pairwise_col] = formatted_pairwise_p
                                break
    
    # Add reference group p-value column with "ref" values
    ref_pairwise_col = f'{reference_group} P-value'
    result_table[ref_pairwise_col] = ""
    
    # Set "ref" for reference group in percentage rows where we have p-values
    for category in categories:
        if category in category_p_values:
            category_percent_pattern = f"{category} %"
            for row_idx in result_table.index:
                if category_percent_pattern == str(row_idx):
                    result_table.loc[row_idx, ref_pairwise_col] = "ref"
                    break
    
    return result_table


def _save_raw_data(data_df, value_col, grouping_cols, output_dir, table_name):
    """
    Saves raw data in a structured format:
    - If only index_col: One file with columns for each index value
    - If index_col and columns_col: One file per index value with columns for each columns_col value
    
    Args:
        data_df (pd.DataFrame): DataFrame containing the raw data
        value_col (str): Name of the column containing the values to analyze
        grouping_cols (list): List of column names to group by [index_col, columns_col]
        output_dir (str): Directory to save the CSV files
        table_name (str): Base name for the output files
    """
    if not grouping_cols:
        # If no grouping, save all data in one file
        output_file = os.path.join(output_dir, f"{table_name}_raw_data.csv")
        data_df[[value_col]].to_csv(output_file)
        return

    index_col = grouping_cols[0]
    columns_col = grouping_cols[1] if len(grouping_cols) > 1 else None

    if not columns_col:
        # If only index_col, create one file with columns for each index value
        pivot_df = data_df.pivot(columns=index_col, values=value_col)
        output_file = os.path.join(output_dir, f"{table_name}_raw_data.csv")
        pivot_df.to_csv(output_file)
    else:
        # If both index_col and columns_col, create one file per index value
        for idx_val in data_df[index_col].unique():
            # Filter data for this index value
            idx_data = data_df[data_df[index_col] == idx_val]
            
            # Pivot to get columns for each columns_col value
            pivot_df = idx_data.pivot(columns=columns_col, values=value_col)
            
            # Clean index value for filename
            idx_str = str(idx_val).replace(" ", "_").replace("/", "_")
            output_file = os.path.join(output_dir, f"{table_name}_{idx_str}_raw_data.csv")
            pivot_df.to_csv(output_file)

def save_raw_data_for_tables(master_data_df, configs_list, output_dir):
    """
    Saves raw data for all tables that have save_raw_data enabled.
    
    Args:
        master_data_df (pd.DataFrame): The primary dataframe containing all necessary raw and preprocessed data.
        configs_list (list): A list of dictionaries, where each dictionary is a configuration for a table.
        output_dir (str): Base directory to save raw data files
    """
    for table_config in configs_list:
        if not table_config.get("save_raw_data", False):
            continue
            
        table_name = table_config.get("table_name", f"unnamed_table_{len(configs_list)}")
        analysis_type = table_config.get("analysis_type")
        
        # Create table-specific raw data directory
        table_raw_data_dir = os.path.join(output_dir, f"{table_name}_raw_data")
        os.makedirs(table_raw_data_dir, exist_ok=True)
        
        # Make a copy for operations that might filter or modify
        data_for_this_analysis = master_data_df.copy()
        
        try:
            if analysis_type == "descriptive_stats":
                value_col = table_config["value_column"]
                index_col = table_config["index_column"]
                columns_col = table_config.get("columns_column", None)
                grouping_cols = [col for col in [index_col, columns_col] if col]
                
            elif analysis_type == "rate_stats":
                value_col = table_config["outcome_column"]
                index_col = table_config.get("group_by_column")
                columns_col = table_config.get("columns_column")
                grouping_cols = [col for col in [index_col, columns_col] if col]
                
            elif analysis_type == "categorical_stats":
                value_col = table_config["value_column"]
                grouping_col = table_config.get("grouping_column")
                grouping_cols = [grouping_col] if grouping_col else []
                
            else:
                print(f"  Unsupported analysis type: '{analysis_type}' for table '{table_name}'. Skipping raw data save.")
                continue
            
            # Apply any filters specified in the config
            filtered_df = _filter_dataframe(data_for_this_analysis, table_config.get("filters"), table_name)
            
            # Save raw data
            _save_raw_data(filtered_df, value_col, grouping_cols, table_raw_data_dir, table_name)
            
        except Exception as e:
            print(f"  !!! Critical error saving raw data for table '{table_name}': {e}")

def run_descriptive_stats(data_df, config):
    """Generates descriptive statistics tables."""
    value_col = config["value_column"]
    index_col = config["index_column"]
    columns_col = config.get("columns_column", None)
    add_overall = config.get("add_overall", True)
    calculate_ci = config.get("calculate_ci", False)
    confidence_level = config.get("confidence_level", 0.95)
    
    def process_group_stats(group_series):
        numeric_series = pd.to_numeric(group_series, errors='coerce').dropna()
        if numeric_series.empty:
            base_stats = {
                'Min': np.nan, 'Median': np.nan, 'Mean': np.nan, 'SD': np.nan, 
                'Q1': np.nan, 'Q3': np.nan, 'IQR': np.nan, 'Max': np.nan, 'N': 0
            }
            if calculate_ci:
                base_stats.update({'CI95 Lower': np.nan, 'CI95 Upper': np.nan})
            return pd.Series(base_stats)
        
        stats = {}
        stats['Min'] = numeric_series.min()
        stats['Median'] = numeric_series.median()
        stats['Mean'] = numeric_series.mean()
        
        # Calculate confidence intervals if requested
        if calculate_ci:
            ci_lower, ci_upper, mean_ci, n_ci = calculate_t_based_ci(numeric_series, confidence_level)
            stats['CI95 Lower'] = ci_lower
            stats['CI95 Upper'] = ci_upper
        
        stats['SD'] = numeric_series.std()
        stats['Q1'] = numeric_series.quantile(0.25)
        stats['Q3'] = numeric_series.quantile(0.75)
        stats['IQR'] = stats['Q3'] - stats['Q1']
        stats['Max'] = numeric_series.max()
        stats['N'] = len(numeric_series)
        return pd.Series(stats)

    # Define column order based on whether CI is calculated
    if calculate_ci:
        stat_names_order = ['Min', 'Median', 'Mean', 'CI95 Lower', 'CI95 Upper', 'SD', 'Q1', 'Q3', 'IQR', 'Max', 'N']
    else:
        stat_names_order = ['Min', 'Median', 'Mean', 'SD', 'Q1', 'Q3', 'IQR', 'Max', 'N']

    filtered_df = _filter_dataframe(data_df, config.get("filters"), config.get('table_name', 'N/A'))
        
    table = _create_summary_pivot(
        data_df=filtered_df,
        value_col=value_col,
        index_col=index_col,
        columns_col=columns_col,
        group_processing_func=process_group_stats,
        desired_stats_order=stat_names_order,
        col_name_format=config.get("column_name_format", "{col_val} {stat_val}"),
        overall_prefix_for_col_val=config.get("overall_prefix", ""),
        sort_columns_col_values=config.get("sort_columns_col_values", True),
        nan_fill_value=config.get("nan_fill_value", np.nan),
        add_overall=add_overall
    )
    
    if config.get("transpose", False):
        table = table.T
    
    # Add statistical tests if configured
    table = _add_statistical_tests(table, data_df, config)
    
    return table

def run_rate_stats(data_df, config):
    """Generates rate/prevalence tables with Wilson CIs."""
    outcome_col = config["outcome_column"]
    outcome_label = config.get("outcome_label", "Outcome")
    index_col = config.get("group_by_column") 
    columns_col = config.get("columns_column")
    nan_fill_value = config.get("nan_fill_value", np.nan)
    table_name = config.get('table_name', 'N/A')
    add_overall = config.get("add_overall", True)

    if outcome_col not in data_df.columns:
        print(f"Error ({table_name}): Outcome column '{outcome_col}' not found.")
        return pd.DataFrame({"Error": [f"Outcome column '{outcome_col}' not found."]})

    filtered_df = _filter_dataframe(data_df, config.get("filters"), table_name)

    if outcome_col in filtered_df.columns:
        filtered_df[outcome_col] = pd.to_numeric(filtered_df[outcome_col], errors='coerce')
        if not filtered_df[outcome_col].dropna().isin([0, 1]).all() and not filtered_df[outcome_col].dropna().empty:
            print(f"Error ({table_name}): Outcome column '{outcome_col}' must be binary (0/1) or NaN.")
            return pd.DataFrame({"Error": [f"Outcome column '{outcome_col}' must be binary (0/1) or NaN."]})
    elif not filtered_df.empty: 
        print(f"Error ({table_name}): Outcome column '{outcome_col}' not found after filtering.")
        return pd.DataFrame({"Error": [f"Outcome column '{outcome_col}' not found after filtering."]})
    
    # Define the order of statistics/columns based on calculate_wilson_ci output
    stat_names_rate_order = [
        f'{outcome_label} %', 'CI95 Lower', 'CI95 Upper',
        f'{outcome_label} n', 'Total n'
    ]

    def process_rate_group(group_series_outcome, current_outcome_label):
        positive_n = group_series_outcome.sum() # sum of 1s
        total_n = group_series_outcome.count()   # non-NaN count
        
        # Use a consistent dummy index for the single group being processed
        # calculate_wilson_ci handles series and their indexing.
        temp_positive_series = pd.Series([positive_n], index=['group_val'])
        temp_total_series = pd.Series([total_n], index=['group_val'])
        
        rate_stats_df_row = calculate_wilson_ci(
            temp_positive_series, 
            temp_total_series, 
            outcome_label=current_outcome_label
        )
        
        if not rate_stats_df_row.empty:
            return rate_stats_df_row.iloc[0] # Returns a Series with columns as index
        else:
            # Fallback for empty result from calculate_wilson_ci (should ideally not happen if inputs are Series)
            return pd.Series([nan_fill_value] * len(stat_names_rate_order), index=stat_names_rate_order)

    if not index_col and not columns_col: # Overall rate (no row or column grouping)
        if filtered_df.empty or outcome_col not in filtered_df.columns:
            idx_name = config.get("index_column_name", None) 
            idx = pd.Index([config.get("overall_label", 'Overall')], name=idx_name)
            # Use stat_names_rate_order for columns of the empty DataFrame
            return pd.DataFrame(index=idx, columns=stat_names_rate_order).fillna(nan_fill_value)

        positive_n_overall = filtered_df[outcome_col].sum()
        total_n_overall = filtered_df[outcome_col].count()
        overall_row_label = config.get("overall_label", 'Overall')
        
        overall_positive_series = pd.Series([positive_n_overall], index=[overall_row_label])
        overall_total_series = pd.Series([total_n_overall], index=[overall_row_label])
        
        overall_table = calculate_wilson_ci(
            overall_positive_series, 
            overall_total_series, 
            outcome_label=outcome_label
        )
        
        if config.get("transpose", False): overall_table = overall_table.T
        return overall_table.fillna(nan_fill_value)

    if index_col and index_col not in filtered_df.columns and not filtered_df.empty:
        print(f"Error ({table_name}): Grouping column '{index_col}' not found.")
        return pd.DataFrame({"Error": [f"Grouping column '{index_col}' not found."]})
    if columns_col and columns_col not in filtered_df.columns and not filtered_df.empty:
        print(f"Error ({table_name}): Columns column '{columns_col}' not found.")
        return pd.DataFrame({"Error": [f"Columns column '{columns_col}' not found."]})

    table = _create_summary_pivot(
        data_df=filtered_df,
        value_col=outcome_col,
        index_col=index_col,
        columns_col=columns_col,
        group_processing_func=lambda g: process_rate_group(g, outcome_label), # Pass outcome_label
        desired_stats_order=stat_names_rate_order, # This now matches calculate_wilson_ci output columns
        col_name_format=config.get("column_name_format", "{stat_val}" if not columns_col else "{col_val} {stat_val}"),
        overall_prefix_for_col_val=config.get("overall_prefix", ""),
        sort_columns_col_values=config.get("sort_columns_col_values", True),
        nan_fill_value=nan_fill_value,
        add_overall=add_overall
    )

    if config.get("transpose", False):
        table = table.T
    
    # Add statistical tests if configured
    table = _add_statistical_tests(table, data_df, config)
    
    return table

def run_categorical_stats(data_df, config):
    value_col = config["value_column"]
    grouping_col = config.get("grouping_column")
    nan_fill_value = config.get("nan_fill_value", np.nan)
    table_name = config.get('table_name', 'Categorical Stats Table')
    handle_nan_as = config.get("handle_nan_in_value_col_as", 'category')
    user_cat_order = config.get("value_col_categories_order")
    row_label_format = config.get("row_category_label_format", "{category_value}")

    if value_col not in data_df.columns:
        print(f"Error ({table_name}): value_col '{value_col}' not found.")
        return pd.DataFrame({"Error": [f"value_col '{value_col}' not found."]})
    if grouping_col and grouping_col not in data_df.columns:
        print(f"Error ({table_name}): grouping_col '{grouping_col}' not found.")
        return pd.DataFrame({"Error": [f"grouping_col '{grouping_col}' not found."]})

    filtered_df = _filter_dataframe(data_df, config.get("filters"), table_name)

    # Prepare value_col: handle NaNs and determine categories
    value_col_series = filtered_df[value_col].copy()
    if handle_nan_as == 'category':
        value_col_series = value_col_series.fillna('nan_str') # Use a distinct string for NaNs
    elif handle_nan_as == 'drop':
        value_col_series = value_col_series.dropna()
    
    value_col_series = value_col_series.astype(str) # Ensure all categories are strings

    if user_cat_order:
        # Ensure all user_cat_order items are strings
        unique_categories_from_value_col = [str(cat) for cat in user_cat_order]
        # Add any categories from data not in user_cat_order, sorted, at the end
        data_cats = sorted(list(set(value_col_series.unique()) - set(unique_categories_from_value_col)))
        unique_categories_from_value_col.extend(data_cats)
    else:
        unique_categories_from_value_col = sorted(value_col_series.unique())

    # Define the structure of rows for the output table
    row_index_names = []
    for cat_str in unique_categories_from_value_col:
        formatted_cat_label = row_label_format.format(category_value=cat_str)
        row_index_names.extend([f"{formatted_cat_label} %", f"{formatted_cat_label} n"])
    row_index_names.append("Overall N")

    if filtered_df.empty or value_col_series.empty:
        print(f"Warning ({table_name}): Data is empty after filtering or value_col has no analyzable values.")
        col_names_for_empty = ["Overall"]
        if grouping_col and grouping_col in filtered_df.columns and filtered_df[grouping_col].nunique() > 0:
            col_names_for_empty = sorted(filtered_df[grouping_col].astype(str).unique())
            col_names_for_empty.append("Overall")
        elif grouping_col : # grouping_col specified but no unique values or df empty
             col_names_for_empty = ["Overall"]


        return pd.DataFrame(index=pd.Index(row_index_names, name="Statistic"), columns=col_names_for_empty).fillna(nan_fill_value)


    def process_single_group(sub_group_series, all_possible_value_categories, stat_row_labels):
        """
        Processes a single group (a Series from value_col for that group).
        Returns a Series indexed by stat_row_labels.
        """
        # Ensure sub_group_series is also string for consistent counting
        sub_group_series_str = sub_group_series.astype(str)
        if handle_nan_as == 'category': # Ensure NaNs handled as 'nan_str' if they were in original data
            sub_group_series_str = sub_group_series.fillna('nan_str').astype(str)
        elif handle_nan_as == 'drop':
            sub_group_series_str = sub_group_series.dropna().astype(str)


        counts = sub_group_series_str.value_counts().reindex(all_possible_value_categories).fillna(0).astype(int)
        group_total_n = counts.sum()
        
        percentages = pd.Series(0.0, index=all_possible_value_categories, dtype=float)
        if group_total_n > 0:
            percentages = (counts / group_total_n * 100)
        
        result_series = pd.Series(index=stat_row_labels, dtype=float)
        for cat_s in all_possible_value_categories:
            formatted_cat_label = row_label_format.format(category_value=cat_s)
            result_series[f"{formatted_cat_label} %"] = percentages.get(cat_s, 0.0)
            result_series[f"{formatted_cat_label} n"] = counts.get(cat_s, 0)
        result_series["Overall N"] = group_total_n
        return result_series

    result_dict = {}
    # Use the modified value_col_series (with NaNs handled and type str) for grouping analysis
    # but group on the original filtered_df using grouping_col
    
    # Put the processed value_col_series back into a temporary df for grouping
    temp_df_for_grouping = filtered_df.copy()
    temp_df_for_grouping['__processed_value_col'] = value_col_series


    if grouping_col:
        # Ensure grouping_col is also str for consistent group names
        temp_df_for_grouping[grouping_col] = temp_df_for_grouping[grouping_col].astype(str)
        grouped_data = temp_df_for_grouping.groupby(grouping_col, observed=True)['__processed_value_col']
        
        group_names = sorted(temp_df_for_grouping[grouping_col].unique())

        for name_of_group in group_names: # Iterate in sorted order for consistent column order
            # Get the series for this specific group name
            # This is safer than iterating grouped_data if group names might have issues
            sub_series = temp_df_for_grouping.loc[temp_df_for_grouping[grouping_col] == name_of_group, '__processed_value_col']
            if sub_series.empty and name_of_group not in temp_df_for_grouping[grouping_col].values:
                # This group name might be from original df but filtered out
                # Create an empty series of stats for it
                result_dict[name_of_group] = pd.Series(nan_fill_value, index=row_index_names)
            else:
                result_dict[name_of_group] = process_single_group(sub_series, unique_categories_from_value_col, row_index_names)
    else:
        result_dict["Overall"] = process_single_group(temp_df_for_grouping['__processed_value_col'], unique_categories_from_value_col, row_index_names)

    final_table = pd.DataFrame(result_dict)
    final_table.index.name = "Statistic" # Match example's "index" label implicitly

    # Add "Overall" column by aggregating across the group columns
    if grouping_col and final_table.shape[1] > 0: # If there are group columns to sum
        columns_to_sum = final_table.columns.tolist() # All group columns
        
        total_col_data = pd.Series(index=final_table.index, dtype=float)
        
        # Sum 'n' rows and 'Overall N' row
        n_rows_mask = final_table.index.str.endswith(' n')
        total_n_row_mask = final_table.index == "Overall N"
        
        total_col_data.loc[n_rows_mask] = final_table.loc[n_rows_mask, columns_to_sum].sum(axis=1)
        total_col_data.loc[total_n_row_mask] = final_table.loc[total_n_row_mask, columns_to_sum].sum(axis=1)
        
        overall_grand_total_n = total_col_data.get("Overall N", 0)

        # Recalculate '%' rows for the "Overall" column
        for cat_s in unique_categories_from_value_col:
            formatted_cat_label = row_label_format.format(category_value=cat_s)
            cat_n_total = total_col_data.get(f"{formatted_cat_label} n", 0)
            if overall_grand_total_n > 0:
                total_col_data[f"{formatted_cat_label} %"] = (cat_n_total / overall_grand_total_n * 100)
            else:
                total_col_data[f"{formatted_cat_label} %"] = 0.0
        
        final_table["Overall"] = total_col_data

    # Add statistical tests if configured
    final_table = _add_statistical_tests(final_table, data_df, config)

    return final_table.fillna(nan_fill_value)

def generate_analysis_tables(master_data_df, configs_list):
    """
    Main function to generate all specified analysis tables.
    
    Args:
        master_data_df (pd.DataFrame): The primary dataframe containing all necessary raw and preprocessed data.
        configs_list (list): A list of dictionaries, where each dictionary is a configuration for a table.
    
    Returns:
        dict: A dictionary where keys are table_name from config and values are the generated pandas DataFrames.
    """
    all_generated_tables = {}

    for table_config in configs_list:
        table_name = table_config.get("table_name", f"unnamed_table_{len(all_generated_tables)}")
        analysis_type = table_config.get("analysis_type")

        # Make a copy for operations that might filter or modify, though generic functions should aim to be non-destructive
        data_for_this_analysis = master_data_df.copy()

        try:
            if analysis_type == "descriptive_stats":
                result_df = run_descriptive_stats(data_for_this_analysis, table_config)
            elif analysis_type == "rate_stats":
                result_df = run_rate_stats(data_for_this_analysis, table_config)
            elif analysis_type == "categorical_stats":
                result_df = run_categorical_stats(data_for_this_analysis, table_config)
            else:
                print(f"  Unsupported analysis type: '{analysis_type}' for table '{table_name}'. Skipping.")
                result_df = pd.DataFrame({"Error": [f"Unsupported analysis type: {analysis_type}"]})
            
            all_generated_tables[table_name] = result_df
        except Exception as e:
            print(f"  !!! Critical error generating table '{table_name}': {e}")
            all_generated_tables[table_name] = pd.DataFrame({"Error": [f"Critical error: {e}"]})
            
    return all_generated_tables

def _plot_descriptive_or_rate(plot_df, config, output_dir, metric, error_type):
    """
    Generic plotting function for descriptive (Mean/Median) and rate stats.
    - Bar plot for simple index vs. value.
    - Line plot for index vs. value, grouped by a column.
    """
    table_name = config.get("table_name")
    index_col_name = config.get("index_column") or config.get("group_by_column")
    columns_col_name = config.get("columns_column")
    
    metric_cols = [c for c in plot_df.columns if c.endswith(metric)]
    if not metric_cols:
        return

    data_to_plot = []
    for idx_val in plot_df.index:
        for col_name in metric_cols:
            group = col_name.replace(f' {metric}', '').strip() if columns_col_name else 'Value'
            value = plot_df.loc[idx_val, col_name]
            
            y_err = np.array([0.0, 0.0])
            if error_type == 'SD':
                err_col = col_name.replace(metric, 'SD')
                if err_col in plot_df.columns:
                    sd_val = plot_df.loc[idx_val, err_col]
                    y_err = np.array([sd_val, sd_val])
            elif error_type == 'Quartiles':
                q1_col, q3_col = col_name.replace('Median', 'Q1'), col_name.replace('Median', 'Q3')
                if q1_col in plot_df.columns and q3_col in plot_df.columns:
                    y_err = np.array([value - plot_df.loc[idx_val, q1_col], plot_df.loc[idx_val, q3_col] - value])
            elif error_type == 'CI':
                low_col, upp_col = col_name.replace(metric, 'CI95 Lower'), col_name.replace(metric, 'CI95 Upper')
                if low_col in plot_df.columns and upp_col in plot_df.columns:
                    y_err = np.array([value - plot_df.loc[idx_val, low_col], plot_df.loc[idx_val, upp_col] - value])
            
            data_to_plot.append({index_col_name: idx_val, 'group': group, 'value': value, 'error': y_err})

    plot_long_df = pd.DataFrame(data_to_plot).dropna(subset=['value'])
    if plot_long_df.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 7))
    if columns_col_name:  # Line Plot
        for name, group_data in plot_long_df.groupby('group'):
            y_errors = np.array(group_data['error'].tolist()).T
            ax.errorbar(x=group_data[index_col_name], y=group_data['value'], yerr=y_errors,
                        label=name, marker='o', capsize=5, linestyle='-', elinewidth=1.5)
        ax.legend(title=columns_col_name, bbox_to_anchor=(1.05, 1), loc='upper left')
    else:  # Bar Plot
        x_labels, x_pos = plot_long_df[index_col_name], np.arange(len(plot_long_df[index_col_name]))
        errors = np.array(plot_long_df['error'].tolist()).T
        ax.bar(x_pos, plot_long_df['value'], yerr=errors, capsize=5, color=sns.color_palette('viridis', len(x_pos)))
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)

    ax.set_title(f'{table_name}: {metric} by {index_col_name}', fontsize=16)
    ax.set_xlabel(index_col_name, fontsize=12)
    ax.set_ylabel(metric, fontsize=12)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    plt.tight_layout()
    
    filename = f"{table_name}_{metric.replace('%', 'percent').replace(' ', '_').lower()}.png"
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close(fig)

def _plot_categorical(plot_df, config, output_dir):
    """Plots categorical statistics as a grouped bar chart of percentages."""
    table_name = config.get("table_name")
    grouping_col = config.get("grouping_column")
    
    pct_rows = plot_df[plot_df.index.str.contains('%', na=False)]
    if pct_rows.empty:
        return
        
    pct_rows.index = pct_rows.index.str.replace(' %', '')
    plot_data = pct_rows.T
    
    plot_data.plot(kind='bar', figsize=(12, 7), width=0.8)
    plt.title(f'{table_name}: Category Distribution', fontsize=16)
    plt.xlabel(grouping_col or 'Group', fontsize=12)
    plt.ylabel('Percentage (%)', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.legend(title=config['value_column'], bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    filename = f"{table_name}_categorical_dist.png"
    plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
    plt.close()

def plot_table_results(table_results, table_config, output_dir):
    """Creates and saves plots from the generated table results based on the analysis type."""
    sns.set_theme(style="whitegrid")
    table_name = table_config.get("table_name", "unnamed_table")

    if table_results.empty or "Error" in table_results.columns:
        print(f"Skipping plot for '{table_name}' due to empty or error table.")
        return

    os.makedirs(output_dir, exist_ok=True)
    plot_df = table_results.copy()
    if "Overall" in plot_df.index: plot_df = plot_df.drop("Overall")
    if "Overall" in plot_df.columns: plot_df = plot_df.drop("Overall", axis=1)
    
    if plot_df.empty:
        print(f"Skipping plot for '{table_name}': table is empty after removing 'Overall' rows/columns.")
        return

    try:
        analysis_type = table_config.get("analysis_type")
        if analysis_type == "descriptive_stats":
            _plot_descriptive_or_rate(plot_df, table_config, output_dir, 'Mean', 'SD')
            _plot_descriptive_or_rate(plot_df, table_config, output_dir, 'Median', 'Quartiles')
        elif analysis_type == "rate_stats":
            outcome_label = table_config.get("outcome_label", "Outcome")
            _plot_descriptive_or_rate(plot_df, table_config, output_dir, f'{outcome_label} %', 'CI')
        elif analysis_type == "categorical_stats":
            _plot_categorical(plot_df, table_config, output_dir)
    except Exception as e:
        import traceback
        print(f"!!! Failed to generate plot for table '{table_name}': {e}")
        traceback.print_exc()

def save_plots_for_tables(master_data_df, configs_list, output_dir):
    """Generates and saves plots for all tables."""
    all_tables_results = generate_analysis_tables(master_data_df, configs_list)
    for table_config in configs_list:
        table_name = table_config.get("table_name", f"unnamed_table_{len(configs_list)}")
        if table_name in all_tables_results:
            plot_table_results(all_tables_results[table_name], table_config, output_dir)