#!/usr/bin/env python3
"""
Sensitivity analysis: did the ethnic disparity in live birth change after COVID-19?

Pre-COVID: start before 23 Mar 2020 (HFEA suspension); post-COVID: on or after
11 May 2020 (reopening); cycles in between are excluded. Main live-birth model
(with its linear year term) plus a post-COVID indicator and ethnicity x period
terms; joint D1 test of the three interactions.

--with-trend adds ethnicity x year terms (interrupted time series), so the period
term is a step change beyond each group's trend. Year is centred at 2020.

    python analysis/ethnicity_models/sensitivity_covid_period.py [--with-trend]
"""

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import mice_common as mc  # noqa: E402
import hierarchical_clinic_live_birth as hier  # noqa: E402  (sets the main-model flags)
from sensitivity_year_interaction import impute, fit, d1_test, or_ci, OUTCOME, GROUPS, YEAR, BASE_YEAR  # noqa: E402

CLOSURE_START = pd.Timestamp('2020-03-23')
REOPENING = pd.Timestamp('2020-05-11')
START_DATE = {'fresh': 'Treatment Start Date', 'frozen': 'start_date'}
POST = 'post_covid'

DATE = datetime.now().strftime('%d%m%Y')
OUTPUT_ROOT = f'analysis/Results_Sensitivity_CovidPeriod_{DATE}'
WITH_TREND = False
TREND_CENTRE_YEAR = 2020


def run_cycle(cycle):
    ethnicity = hier.CYCLES[cycle]['ethnicity']
    out_dir = os.path.join(OUTPUT_ROOT, cycle)
    os.makedirs(out_dir, exist_ok=True)
    print(f'\n{"=" * 80}\n{cycle.upper()}: live birth, ethnicity x pre/post COVID\n{"=" * 80}')

    df, input_vars, auxiliary, ns = hier.load_cycle(cycle)
    start = pd.to_datetime(df[START_DATE[cycle]], errors='coerce')
    if start[df[OUTCOME].notna()].isna().any():
        raise RuntimeError(f'{cycle}: missing treatment start dates')
    window = (start >= CLOSURE_START) & (start < REOPENING)
    print(f'Excluding {int((window & df[OUTCOME].notna()).sum())} live-birth cycles started during the closure')
    df = df[~window].copy()
    post = (start[df.index] >= REOPENING).astype(float)
    lb = df[OUTCOME].notna()
    print(pd.crosstab(post[lb].map({0.0: 'pre', 1.0: 'post'}), df.loc[lb, ethnicity]).to_string())

    imputed = impute(cycle, df, input_vars, auxiliary, out_dir)
    terms = [f'{ethnicity}_{g}' for g in GROUPS]
    inter = [f'{t}__X__{POST}' for t in terms]
    trend = [f'{t}__X__year' for t in terms]

    fits_main, fits_int = [], []
    for imp in imputed:
        y = imp[OUTCOME]
        X = imp.drop(columns=[OUTCOME])
        fits_main.append(fit(X, y))
        Xi = X.copy()
        Xi[POST] = post[Xi.index].values
        for t, it in zip(terms, inter):
            Xi[it] = Xi[t] * Xi[POST]
        if WITH_TREND:
            cy = Xi[YEAR] - (TREND_CENTRE_YEAR - BASE_YEAR)
            for t, tr in zip(terms, trend):
                Xi[tr] = Xi[t] * cy
        fits_int.append(fit(Xi, y))

    name = 'ethnicity_x_covid_and_year' if WITH_TREND else 'ethnicity_x_covid'
    ns['combine_mi_results'](fits_int).to_csv(os.path.join(out_dir, f'LR_results_{name}_{OUTCOME}.csv'))
    ns['combine_mi_results'](fits_main).to_csv(os.path.join(out_dir, f'LR_results_no_interactions_{OUTCOME}.csv'))

    rows = []
    for g, t, it, tr in zip(GROUPS, terms, inter, trend):
        row = {'Cycle': cycle, 'Ethnicity': g,
               'n pre': int(((post == 0) & lb & (df[ethnicity] == g)).sum()),
               'n post': int(((post == 1) & lb & (df[ethnicity] == g)).sum())}
        q, _, lo, hi, p = mc.pool_scalar([f.params[t] for f in fits_main], [f.bse[t] for f in fits_main])
        row['OR, no interaction'], row['p, no interaction'] = or_ci(q, lo, hi, p)
        q, _, lo, hi, p = mc.pool_scalar([f.params[t] for f in fits_int], [f.bse[t] for f in fits_int])
        pre_label = 'OR just before COVID (2020)' if WITH_TREND else 'OR pre-COVID'
        post_label = 'OR just after COVID (2020)' if WITH_TREND else 'OR post-COVID'
        row[pre_label], row['p pre'] = or_ci(q, lo, hi, p)
        est, se = [], []
        for f in fits_int:
            V = f.cov_params()
            est.append(f.params[t] + f.params[it])
            se.append(np.sqrt(V.loc[t, t] + V.loc[it, it] + 2 * V.loc[t, it]))
        q, _, lo, hi, p = mc.pool_scalar(est, se)
        row[post_label], row['p post'] = or_ci(q, lo, hi, p)
        q, _, lo, hi, p = mc.pool_scalar([f.params[it] for f in fits_int], [f.bse[it] for f in fits_int])
        step_label = 'Step at COVID beyond trend (ratio of ORs)' if WITH_TREND else 'Ratio of ORs (post/pre)'
        row[step_label], row['p, step' if WITH_TREND else 'p, interaction'] = or_ci(q, lo, hi, p)
        if WITH_TREND:
            q, _, lo, hi, p = mc.pool_scalar([f.params[tr] for f in fits_int], [f.bse[tr] for f in fits_int])
            row['OR change per year (trend)'], row['p, trend'] = or_ci(q, lo, hi, p)
        rows.append(row)

    d1, v, p_joint = d1_test([f.params[inter].values for f in fits_int],
                             [f.cov_params().loc[inter, inter].values for f in fits_int])
    print(f'Joint test of the three period terms: D1 = {d1:.2f} on (3, {v:.0f}) df, p = {p_joint:.3f}')
    for r in rows:
        r['Joint step p' if WITH_TREND else 'Joint interaction p'] = '<0.001' if p_joint < 0.001 else f'{p_joint:.3f}'
    if WITH_TREND:
        d1, v, p_tr = d1_test([f.params[trend].values for f in fits_int],
                              [f.cov_params().loc[trend, trend].values for f in fits_int])
        print(f'Joint test of the three trend terms: D1 = {d1:.2f} on (3, {v:.0f}) df, p = {p_tr:.3f}')
        for r in rows:
            r['Joint trend p'] = '<0.001' if p_tr < 0.001 else f'{p_tr:.3f}'
    return rows


def main():
    global WITH_TREND, OUTPUT_ROOT
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--with-trend', action='store_true',
                        help='add ethnicity x year terms (interrupted time series)')
    WITH_TREND = parser.parse_args().with_trend
    if WITH_TREND:
        OUTPUT_ROOT = f'analysis/Results_Sensitivity_CovidPeriodTrend_{DATE}'
    rows = [r for cycle in ('fresh', 'frozen') for r in run_cycle(cycle)]
    table = pd.DataFrame(rows)
    out = f'CovidPeriod{"WithTrend" if WITH_TREND else ""}LiveBirth{DATE}.csv'
    table.to_csv(out, index=False)
    print(f'\nSummary table written to: {out}')
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(table.to_string(index=False))


if __name__ == '__main__':
    main()
