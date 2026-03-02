import pandas as pd
import numpy as np
import yaml
import os
import sys
from datetime import datetime
from pathlib import Path

# Add root directory to path
root_dir = Path(__file__).parent.parent
sys.path.append(str(root_dir))

from analysis_utils import age_group_hfea, age_group_2bins, age_group_dhillon, bmi_group_2bins, ethnicity_split_asian, age_group_5s, bmi_group_hfea
from generic_table_generator import generate_analysis_tables, save_raw_data_for_tables, save_plots_for_tables
from config_utils import load_config


config = load_config('config.yaml')
dataset = 'uk_first_fresh'
file = config['paths'][dataset]
master_df = pd.read_pickle(file)

master_df['age_group_hfea'] = master_df['Age at Egg Collection'].apply(age_group_hfea)
master_df['age_group_5s'] = master_df['Age at Egg Collection'].apply(age_group_5s)
master_df['age_group_2bins'] = master_df['Age at Egg Collection'].apply(age_group_2bins)
master_df['age_group_dhillon'] = master_df['Age at Egg Collection'].apply(age_group_dhillon)
master_df['bmi_group_2bins'] = master_df['BMI'].apply(bmi_group_2bins)
master_df['bmi_group_hfea'] = master_df['BMI'].apply(bmi_group_hfea)
master_df['protocol/trigger'] = master_df['protocol_map'] + '/' + master_df['trigger_map']
master_df['pcom_2003_2'] = (
    (master_df['pcom_2003'] == 2).astype(int)
).where(master_df['pcom_2003'].notna())

master_df['pcom_2023_2'] = (
    (master_df['pcom_2023'] == 2).astype(int)
).where(master_df['pcom_2023'].notna())

# General analysis tables


config_path = Path(__file__).parent / 'fresh_config.yaml'
general_tables = yaml.safe_load(open(config_path))['general_tables']

# Create output directory with today's date
output_dir = os.path.join('general_tables', datetime.now().strftime('%Y-%m-%d'))
os.makedirs(output_dir, exist_ok=True)

all_tables_results = generate_analysis_tables(master_df, general_tables)
save_raw_data_for_tables(master_df, general_tables, output_dir)
save_plots_for_tables(master_df, general_tables, output_dir)

# Save each table as a CSV file
for table_name, df_table in all_tables_results.items():
    print(f"\n--- Table: {table_name} ---")
    if not df_table.empty and "Error" not in df_table.columns:
        print(df_table.to_string(max_rows=10))
        output_path = os.path.join(output_dir, f"{dataset}_{table_name}.csv")
        df_table.to_csv(output_path, index=True)
        print(f"Saved to {output_path}")
    else:
        print(df_table.to_string())

# Pre factor analysis tables

config_path = Path(__file__).parent / 'fresh_config.yaml'
pre_factor_tables = yaml.safe_load(open(config_path))['pre_factor_tables']

# Create output directory with today's date
output_dir = os.path.join('pre_factor_tables', datetime.now().strftime('%Y-%m-%d'))
os.makedirs(output_dir, exist_ok=True)

all_tables_results = generate_analysis_tables(master_df, pre_factor_tables)
save_raw_data_for_tables(master_df, pre_factor_tables, output_dir)
save_plots_for_tables(master_df, pre_factor_tables, output_dir)

# Save each table as a CSV file
for table_name, df_table in all_tables_results.items():
    print(f"\n--- Table: {table_name} ---")
    if not df_table.empty and "Error" not in df_table.columns:
        print(df_table.to_string(max_rows=10))
        output_path = os.path.join(output_dir, f"{dataset}_{table_name}.csv")
        df_table.to_csv(output_path, index=True)
        print(f"Saved to {output_path}")
    else:
        print(df_table.to_string())


# PCOM analysis tables

pcom_tables = yaml.safe_load(open(config_path))['pcom_tables']

# Create output directory with today's date
output_dir = os.path.join('pcom_tables', datetime.now().strftime('%Y-%m-%d'))
os.makedirs(output_dir, exist_ok=True)

all_tables_results = generate_analysis_tables(master_df, pcom_tables)
save_raw_data_for_tables(master_df, pcom_tables, output_dir)
save_plots_for_tables(master_df, pcom_tables, output_dir)

# Save each table as a CSV file
for table_name, df_table in all_tables_results.items():
    print(f"\n--- Table: {table_name} ---")
    if not df_table.empty and "Error" not in df_table.columns:
        print(df_table.to_string(max_rows=10))
        output_path = os.path.join(output_dir, f"{dataset}_{table_name}.csv")
        df_table.to_csv(output_path, index=True)
        print(f"Saved to {output_path}")
    else:
        print(df_table.to_string())

# Outcomes analysis tables

intermediate_outcomes_tables = yaml.safe_load(open(config_path))['intermediate_outcomes_tables']

# Create output directory with today's date
output_dir = os.path.join('intermediate_outcomes_tables', datetime.now().strftime('%Y-%m-%d'))
os.makedirs(output_dir, exist_ok=True)


all_tables_results = generate_analysis_tables(master_df, intermediate_outcomes_tables)
save_raw_data_for_tables(master_df, intermediate_outcomes_tables, output_dir)
save_plots_for_tables(master_df, intermediate_outcomes_tables, output_dir)

# Save each table as a CSV file
for table_name, df_table in all_tables_results.items():
    print(f"\n--- Table: {table_name} ---")
    if not df_table.empty and "Error" not in df_table.columns:
        print(df_table.to_string(max_rows=10))
        output_path = os.path.join(output_dir, f"{dataset}_{table_name}.csv")
        df_table.to_csv(output_path, index=True)
        print(f"Saved to {output_path}")
    else:
        print(df_table.to_string())

# Pregnancy outcomes analysis tables

pregnancy_outcomes_tables = yaml.safe_load(open(config_path))['pregnancy_outcomes_tables']

# Create output directory with today's date
output_dir = os.path.join('pregnancy_outcomes_tables', datetime.now().strftime('%Y-%m-%d'))

all_tables_results = generate_analysis_tables(master_df, pregnancy_outcomes_tables)
save_raw_data_for_tables(master_df, pregnancy_outcomes_tables, output_dir)
save_plots_for_tables(master_df, pregnancy_outcomes_tables, output_dir)

# Save each table as a CSV file
for table_name, df_table in all_tables_results.items():
    print(f"\n--- Table: {table_name} ---")
    if not df_table.empty and "Error" not in df_table.columns:
        print(df_table.to_string(max_rows=10))
        output_path = os.path.join(output_dir, f"{dataset}_{table_name}.csv")
        df_table.to_csv(output_path, index=True)
        print(f"Saved to {output_path}")
    else:
        print(df_table.to_string())
