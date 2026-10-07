#!/usr/bin/env python3
"""
Sensitivity analysis: has the ethnic disparity in live birth changed over time?

Main live-birth models (fresh and frozen, no partner restriction, AFC) plus an
ethnicity x treatment-year interaction. Year is centred at the cohort median, so
ethnicity terms are ORs at that year and interactions the per-year change in the
OR. Reports ORs at the median and example years and a joint D1 test of the three
interactions.

    python analysis/ethnicity_models/sensitivity_year_interaction.py
"""

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import mice_common as mc  # noqa: E402
import hierarchical_clinic_live_birth as hier  # noqa: E402  (sets the main-model flags)

OUTCOME = 'live_birth'
YEAR = 'treat_year_adj'          # calendar year - 2005
BASE_YEAR = 2005
EXAMPLE_YEARS = [2012, 2018, 2024]
GROUPS = ['Black', 'East/Other Asian', 'South Asian']

DATE = datetime.now().strftime('%d%m%Y')
OUTPUT_ROOT = f'analysis/Results_Sensitivity_YearInteraction_{DATE}'


def impute(cycle, df, input_vars, auxiliary, out_dir):
    """Main pipeline's imputation for live birth."""
    df_prepared = mc.prepare_data_for_mice(df, input_vars, OUTCOME, auxiliary_vars=auxiliary)
    imputed = mc.perform_mice(df_prepared, auxiliary_vars=auxiliary,
                              diagnostics_dir=out_dir, diagnostics_prefix=OUTCOME)
    if cycle == 'fresh':
        mc.check_and_correct_illegal_protocol_trigger_combinations(imputed)
    return imputed


def fit(X, y):
    return sm.GLM(y, sm.add_constant(X, has_constant='add'), family=sm.families.Binomial()).fit()


def d1_test(estimates, covariances):
    """Rubin's D1 multivariate Wald test for k parameters pooled across m imputations."""
    Q = np.array(estimates)            # m x k
    U = np.array(covariances)          # m x k x k
    m, k = Q.shape
    q_bar, u_bar = Q.mean(0), U.mean(0)
    B = np.cov(Q, rowvar=False, ddof=1).reshape(k, k)
    r = (1 + 1 / m) * np.trace(B @ np.linalg.inv(u_bar)) / k
    T = (1 + r) * u_bar
    d1 = float(q_bar @ np.linalg.inv(T) @ q_bar) / k
    t = k * (m - 1)
    v = 4 + (t - 4) * (1 + (1 - 2 / t) / r) ** 2 if t > 4 else t * (1 + 1 / k) * (1 + 1 / r) ** 2 / 2
    return d1, v, float(stats.f.sf(d1, k, v))


def or_ci(q, lo, hi, p):
    return f'{np.exp(q):.2f} [{np.exp(lo):.2f}, {np.exp(hi):.2f}]', ('<0.001' if p < 0.001 else f'{p:.3f}')


def run_cycle(cycle):
    ethnicity = hier.CYCLES[cycle]['ethnicity']
    out_dir = os.path.join(OUTPUT_ROOT, cycle)
    os.makedirs(out_dir, exist_ok=True)
    print(f'\n{"=" * 80}\n{cycle.upper()}: live birth, ethnicity x treatment year\n{"=" * 80}')

    df, input_vars, auxiliary, ns = hier.load_cycle(cycle)
    years = df.loc[df[OUTCOME].notna(), YEAR]
    centre = float(years.median())
    print(f'Live-birth cycles: {int(df[OUTCOME].notna().sum())}; years {BASE_YEAR + years.min():.0f}-'
          f'{BASE_YEAR + years.max():.0f}; centred at {BASE_YEAR + centre:.0f}')

    imputed = impute(cycle, df, input_vars, auxiliary, out_dir)
    terms = [f'{ethnicity}_{g}' for g in GROUPS]
    inter = [f'{t}__X__year' for t in terms]

    fits_main, fits_int = [], []
    for imp in imputed:
        y = imp[OUTCOME]
        X = imp.drop(columns=[OUTCOME])
        fits_main.append(fit(X, y))
        cy = X[YEAR] - centre
        Xi = X.copy()
        for t, it in zip(terms, inter):
            Xi[it] = Xi[t] * cy
        fits_int.append(fit(Xi, y))

    ns['combine_mi_results'](fits_int).to_csv(os.path.join(out_dir, f'LR_results_ethnicity_x_year_{OUTCOME}.csv'))
    ns['combine_mi_results'](fits_main).to_csv(os.path.join(out_dir, f'LR_results_no_interactions_{OUTCOME}.csv'))

    rows = []
    for g, t, it in zip(GROUPS, terms, inter):
        row = {'Cycle': cycle, 'Ethnicity': g, 'Centre year': int(BASE_YEAR + centre)}
        q, s, lo, hi, p = mc.pool_scalar([f.params[t] for f in fits_main], [f.bse[t] for f in fits_main])
        row['OR, no interaction'], row['p, no interaction'] = or_ci(q, lo, hi, p)
        q, s, lo, hi, p = mc.pool_scalar([f.params[it] for f in fits_int], [f.bse[it] for f in fits_int])
        row['OR change per year'], row['p, interaction'] = or_ci(q, lo, hi, p)
        # log OR at year: b_eth + b_int * (year - centre), pooled across imputations
        for label, yr in [('median year', BASE_YEAR + centre)] + [(str(y), y) for y in EXAMPLE_YEARS]:
            dt = yr - BASE_YEAR - centre
            est, se = [], []
            for f in fits_int:
                V = f.cov_params()
                est.append(f.params[t] + dt * f.params[it])
                se.append(np.sqrt(V.loc[t, t] + dt ** 2 * V.loc[it, it] + 2 * dt * V.loc[t, it]))
            q, s, lo, hi, p = mc.pool_scalar(est, se)
            row[f'OR at {label}'], row[f'p at {label}'] = or_ci(q, lo, hi, p)
        rows.append(row)

    d1, v, p_joint = d1_test([f.params[inter].values for f in fits_int],
                             [f.cov_params().loc[inter, inter].values for f in fits_int])
    print(f'Joint test of the three interaction terms: D1 = {d1:.2f} on (3, {v:.0f}) df, p = {p_joint:.3f}')
    for r in rows:
        r['Joint interaction p'] = 'p<0.001' if p_joint < 0.001 else f'{p_joint:.3f}'
    return rows


def main():
    rows = [r for cycle in ('fresh', 'frozen') for r in run_cycle(cycle)]
    table = pd.DataFrame(rows)
    out = f'YearInteractionLiveBirth{DATE}.csv'
    table.to_csv(out, index=False)
    print(f'\nSummary table written to: {out}')
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(table.to_string(index=False))


if __name__ == '__main__':
    main()
