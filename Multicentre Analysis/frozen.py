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

from analysis_utils import age_group_hfea, age_group_2bins, age_group_dhillon, bmi_group_2bins, ethnicity_split_asian
from generic_table_generator import generate_analysis_tables, save_raw_data_for_tables
from config_utils import load_config


config = load_config('config.yaml')
dataset = 'frozen'
file = config['paths']['frozen_all_clinics']
master_df = pd.read_pickle(file)
print(f'Loaded {file} with {master_df.shape[0]} rows and {master_df.shape[1]} columns')

master_df['age_group_hfea'] = master_df['age'].apply(age_group_hfea)
master_df['age_group_2bins'] = master_df['age'].apply(age_group_2bins)
master_df['age_group_dhillon'] = master_df['age'].apply(age_group_dhillon)
master_df['bmi_group_2bins'] = master_df['bmi'].apply(bmi_group_2bins)

# General analysis tables

config_path = Path(__file__).parent / 'frozen_config.yaml'
general_tables = yaml.safe_load(open(config_path))['general_tables']
print('Loaded pre factor analysis configs')

# Create output directory with today's date
output_dir = os.path.join('general_tables', datetime.now().strftime('%Y-%m-%d'))
os.makedirs(output_dir, exist_ok=True)

all_tables_results = generate_analysis_tables(master_df, general_tables)

save_raw_data_for_tables(master_df, general_tables, output_dir)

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

print(f'Saved pre factor tables to {output_dir}')

# Pre factor analysis tables

config_path = Path(__file__).parent / 'frozen_config.yaml'
pre_factor_tables = yaml.safe_load(open(config_path))['pre_factor_tables']
print('Loaded pre factor analysis configs')

# Create output directory with today's date
output_dir = os.path.join('pre_factor_tables', datetime.now().strftime('%Y-%m-%d'))
os.makedirs(output_dir, exist_ok=True)

all_tables_results = generate_analysis_tables(master_df, pre_factor_tables)

save_raw_data_for_tables(master_df, pre_factor_tables, output_dir)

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

print(f'Saved pre factor tables to {output_dir}')

# Outcomes analysis tables

intermediate_outcomes_tables = yaml.safe_load(open(config_path))['intermediate_outcomes_tables']

# Create output directory with today's date
output_dir = os.path.join('intermediate_outcomes_tables', datetime.now().strftime('%Y-%m-%d'))
os.makedirs(output_dir, exist_ok=True)


all_tables_results = generate_analysis_tables(master_df, intermediate_outcomes_tables)
save_raw_data_for_tables(master_df, intermediate_outcomes_tables, output_dir)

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
print('Loaded pregnancy outcomes analysis configs')

# Create output directory with today's date
output_dir = os.path.join('pregnancy_outcomes_tables', datetime.now().strftime('%Y-%m-%d'))

all_tables_results = generate_analysis_tables(master_df, pregnancy_outcomes_tables)
save_raw_data_for_tables(master_df, pregnancy_outcomes_tables, output_dir)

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

print(f'Saved pregnancy outcomes tables to {output_dir}')