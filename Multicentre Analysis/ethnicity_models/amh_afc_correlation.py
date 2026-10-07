#!/usr/bin/env python3
"""
AMH-AFC correlation in the ethnicity cohort (first fresh cycles, four ethnic groups,
age >= 18): Spearman's rho with Fisher-z CI (Fieller-Hartley-Pearson SE), overall,
by ethnicity and by data source. Valid values as in the models: AFC >= 1, AMH >= 0
(-1 is the missing code).

    python analysis/ethnicity_models/amh_afc_correlation.py [path/to/UK_First_Fresh.pkl]
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config_utils import load_config  # noqa: E402

# config.yaml's uk_first_fresh unless a path is given
DATA = sys.argv[1] if len(sys.argv) > 1 else load_config()['paths']['uk_first_fresh']
ETHNICITIES = ['White', 'Black', 'East/Other Asian', 'South Asian']


def spearman_ci(x, y):
    rho, p = stats.spearmanr(x, y)
    n = len(x)
    z, se = np.arctanh(rho), 1.06 / np.sqrt(n - 3)
    return rho, np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se), p, n


def fmt(rho, lo, hi, p, n):
    ptxt = '<0.001' if p < 0.001 else f'{p:.3f}'
    return f'rho={rho:.2f} (95% CI {lo:.2f}-{hi:.2f}), p{ptxt if ptxt.startswith("<") else "=" + ptxt}, n={n}'


def main():
    df = pd.read_pickle(DATA)
    d = df[df['Ethnicity HFEA'].isin(ETHNICITIES) & (df['Age at Egg Collection'] >= 18)].copy()
    afc = pd.to_numeric(d['final_afc_total'], errors='coerce').where(lambda s: s >= 1)
    amh = pd.to_numeric(d['adj_amh'], errors='coerce').where(lambda s: s >= 0)
    both = afc.notna() & amh.notna()

    print(f'Data: {DATA}')
    print(f'Cohort {len(d)} cycles; AFC recorded {int(afc.notna().sum())}, AMH {int(amh.notna().sum())}, '
          f'both {int(both.sum())}')
    print(f'Overall: {fmt(*spearman_ci(afc[both], amh[both]))}')
    print('By ethnicity:')
    for g in ETHNICITIES:
        m = both & (d['Ethnicity HFEA'] == g)
        print(f'  {g:17s} {fmt(*spearman_ci(afc[m], amh[m]))}')
    print('By data source:')
    for name, src in (('WFC', d['Clinic'] == 'WFC'), ('TFP clinics', d['Clinic'] != 'WFC')):
        m = both & src
        print(f'  {name:17s} {fmt(*spearman_ci(afc[m], amh[m]))}')


if __name__ == '__main__':
    main()
