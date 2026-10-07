"""
Shared MICE (miceforest) and Rubin's-rules pooling helpers, imported by the
MICE_pipeline_*.py scripts in analysis/ethnicity_models and
analysis/frozen_ethnicity_models.
"""

import os

import numpy as np
import pandas as pd
import miceforest as mf
from scipy.stats import t


BASE_SEED = 42
MICE_ITERATIONS = 10
N_IMPUTATIONS = 5

# LightGBM threads per process. One is fastest for these small frames (42 s vs
# 335 s on 28 threads) and the pipelines run in parallel; results do not depend on it.
NUM_THREADS = int(os.environ.get('MICE_NUM_THREADS', '1'))


def mark_categoricals(df_subset, reference_groups):
    """
    Cast categoricals to 'category' dtype so miceforest imputes them as classes
    (multiclass/binary objective), dropping levels absent from the cohort.
    """
    for cat_var in reference_groups:
        if cat_var in df_subset.columns:
            df_subset[cat_var] = (df_subset[cat_var].astype('category')
                                  .cat.remove_unused_categories())
    return df_subset


def dummy_encode(df_imputed, reference_groups):
    """
    One-hot encode after imputation and drop the reference level. Done after
    imputing because get_dummies codes NaN as all-zero, i.e. as the reference.
    """
    for cat_var, ref_group in reference_groups.items():
        if cat_var not in df_imputed.columns:
            continue
        dummies = pd.get_dummies(df_imputed[cat_var].astype(object),
                                 prefix=cat_var).astype(float)

        # numeric levels are named like "<var>_1.0"
        ref_col = f'{cat_var}_{ref_group}'
        if ref_col not in dummies.columns and f'{cat_var}_{ref_group}.0' in dummies.columns:
            ref_col = f'{cat_var}_{ref_group}.0'
        if ref_col in dummies.columns:
            dummies = dummies.drop(columns=[ref_col])

        df_imputed = pd.concat([df_imputed.drop(columns=[cat_var]), dummies], axis=1)
    return df_imputed


# Reference level of each categorical. Fresh and frozen pipelines use different
# column names; keys absent from a frame are skipped. Order affects the imputation
# order, so keep it.
REFERENCE_GROUPS = {
    # fresh
    'trigger_map': 'HCG',
    'treatment_mapping': 'IVF',
    'protocol_map': 'LONG',
    'Inf Diagnosis New': 'Unexplained',
    'Ethnicity HFEA': 'White',
    'Financing Method': 'Private',
    'best_transfer_quality': 'Good',
    'BMI_Category': 'Normal',
    'Partner Ethnicity HFEA': 'White',
    # frozen ('Inf Diagnosis New' is shared)
    'ethnicity_hfea': 'White',
    'protocol_type': 'HRT',
    'financing_method': 'Private',
    'embryos_transferred': 1,
    'bmi_cat': 'Normal',
    'partner_ethnicity_hfea': 'White',
}


def prepare_data_for_mice(df, input_vars, outcome_var, reference_groups=REFERENCE_GROUPS,
                          auxiliary_vars=()):
    """
    Select the model variables (plus auxiliary_vars, used only by the imputer),
    mark categoricals and drop rows with no outcome.
    """
    df_subset = df[input_vars + [v for v in auxiliary_vars if v not in input_vars]
                   + [outcome_var]].copy()

    # implant_cat is text in the fresh data, already 0/1/2 in the frozen data
    if (outcome_var == 'implant_cat' and outcome_var in df_subset.columns
            and not pd.api.types.is_numeric_dtype(df_subset[outcome_var])):
        mapping = {'no implant': 0, 'partial implant': 1, 'full implant': 2}
        df_subset[outcome_var] = df_subset[outcome_var].map(mapping)
        print(f'Outcome variable {outcome_var} mapped: '
              'no implant=0, partial implant=1, full implant=2')

    df_subset = mark_categoricals(df_subset, reference_groups)

    for col in df_subset.columns:
        if col != outcome_var and df_subset[col].dtype == 'object':
            df_subset[col] = pd.to_numeric(df_subset[col], errors='coerce')

    return df_subset.dropna(subset=[outcome_var])


def add_interactions(df, base, others):
    """Add "<a>__X__<b>" interaction columns between base and each of others (per dummy for categoricals)."""
    base_cols = [col for col in df.columns if col.startswith(base + '_')]
    lefts = base_cols if base_cols else ([base] if base in df.columns else [])

    for other in others:
        if other not in df.columns and not any(
                c.startswith(other + '_') for c in df.columns):
            continue
        if other in df.columns and pd.api.types.is_numeric_dtype(df[other]):
            rights = [other]
        else:
            rights = [c for c in df.columns if c.startswith(other + '_')]
        for b in lefts:
            for o in rights:
                df[f'{b}__X__{o}'] = df[b] * df[o]
    return df


def apply_interactions(imputed_datasets, base, others):
    """Add interaction columns to each imputed (dummy-coded) dataset."""
    return [add_interactions(d, base=base, others=others) for d in imputed_datasets]


def write_imputation_diagnostics(kernel, out_dir, prefix):
    """
    Write imputation diagnostics as CSVs:
      <prefix>_convergence.csv    imputed mean/sd (or level proportions) per iteration and chain
      <prefix>_distributions.csv  observed vs imputed summaries per variable
      <prefix>_importance.csv     predictor importance per imputation model
    """
    os.makedirs(out_dir, exist_ok=True)
    safe = ''.join(c if c.isalnum() or c in '-_' else '_' for c in str(prefix))

    conv, dist = [], []
    for var in kernel.imputed_variables:
        values = kernel.imputation_values[var]
        categorical = str(values.dtypes.iloc[0]) == 'category'
        for (iteration, dataset) in values.columns:
            col = values[(iteration, dataset)]
            if categorical:
                props = col.value_counts(normalize=True)
                for level, p in props.items():
                    conv.append((var, iteration, dataset, f'prop[{level}]', p))
            else:
                conv.append((var, iteration, dataset, 'mean', col.mean()))
                conv.append((var, iteration, dataset, 'sd', col.std()))

        observed = kernel.working_data[var].dropna()
        last = values.columns.get_level_values('iteration').max()
        final = pd.concat([values[(last, ds)] for ds in
                           values.columns.get_level_values('dataset').unique()])
        for source, series in (('observed', observed), ('imputed', final)):
            if categorical:
                for level, p in series.value_counts(normalize=True).items():
                    dist.append((var, source, f'prop[{level}]', p))
            else:
                for stat, value in (('n', len(series)), ('mean', series.mean()),
                                    ('sd', series.std()), ('min', series.min()),
                                    ('p25', series.quantile(.25)),
                                    ('median', series.median()),
                                    ('p75', series.quantile(.75)),
                                    ('max', series.max())):
                    dist.append((var, source, stat, value))

    pd.DataFrame(conv, columns=['variable', 'iteration', 'dataset', 'statistic', 'value']
                 ).to_csv(os.path.join(out_dir, f'{safe}_convergence.csv'), index=False)
    pd.DataFrame(dist, columns=['variable', 'source', 'statistic', 'value']
                 ).to_csv(os.path.join(out_dir, f'{safe}_distributions.csv'), index=False)

    importance = []
    for dataset in range(kernel.num_datasets):
        frame = kernel.get_feature_importance(dataset=dataset)
        melted = frame.reset_index(names='variable').melt(
            id_vars='variable', var_name='predictor', value_name='importance')
        melted.insert(0, 'dataset', dataset)
        importance.append(melted.dropna(subset=['importance']))
    pd.concat(importance).to_csv(
        os.path.join(out_dir, f'{safe}_importance.csv'), index=False)

    print(f'  imputation diagnostics written to {out_dir}/{safe}_*.csv')


def perform_mice(df_prepared, n_imputations=N_IMPUTATIONS, reference_groups=REFERENCE_GROUPS,
                 iterations=MICE_ITERATIONS, auxiliary_vars=(),
                 diagnostics_dir=None, diagnostics_prefix='imputation'):
    """
    MICE with LightGBM and predictive mean matching (miceforest): n_imputations
    datasets, `iterations` rounds each. The outcome is kept in the imputation
    model; auxiliary_vars are dropped afterwards. Returns dummy-coded frames ready
    for regression, optionally writing diagnostics to diagnostics_dir.
    """
    X = df_prepared

    if X.isna().to_numpy().sum() == 0:
        # nothing to impute (miceforest rejects a complete frame)
        completed = [X.copy() for _ in range(n_imputations)]
    else:
        # categoricals with missing values use 'fast' matching (draw a level by
        # predicted probability): the default fails on very rare levels, e.g. the
        # 6 frozen cycles with 3 embryos transferred. Numerics use standard PMM.
        strategy = {c: 'fast' for c in X.columns
                    if str(X[c].dtype) == 'category' and X[c].isna().any()}

        # miceforest needs a default index; restored below
        kernel = mf.ImputationKernel(X.reset_index(drop=True),
                                     num_datasets=n_imputations,
                                     mean_match_strategy=strategy,
                                     random_state=BASE_SEED)
        kernel.mice(iterations, num_threads=NUM_THREADS)
        completed = [kernel.complete_data(i) for i in range(n_imputations)]
        if diagnostics_dir is not None:
            write_imputation_diagnostics(kernel, diagnostics_dir, diagnostics_prefix)

    imputed_datasets = []
    for imputed_df in completed:
        imputed_df.index = X.index
        imputed_df = dummy_encode(imputed_df, reference_groups)
        drop = [c for c in auxiliary_vars if c in imputed_df.columns]
        if drop:
            imputed_df = imputed_df.drop(columns=drop)
        imputed_datasets.append(imputed_df)
    return imputed_datasets


def check_and_correct_illegal_protocol_trigger_combinations(imputed_datasets):
    """A long protocol cannot have a GnRH agonist trigger: recode such imputed rows to hCG."""
    for idx, imputed_df in enumerate(imputed_datasets):
        if 'protocol_map_SHORT' in imputed_df.columns and 'trigger_map_GNRH' in imputed_df.columns:
            illegal_mask = (imputed_df['protocol_map_SHORT'] == 0) & (imputed_df['trigger_map_GNRH'] == 1)
            n_illegal = illegal_mask.sum()
            print(f"Imputation {idx+1}: {n_illegal} samples with protocol_map=LONG and trigger_map=GNRH (one-hot) before correction.")
            imputed_df.loc[illegal_mask, 'trigger_map_GNRH'] = 0
            if 'trigger_map_HCG' in imputed_df.columns:
                imputed_df.loc[illegal_mask, 'trigger_map_HCG'] = 1
            n_illegal_after = ((imputed_df['protocol_map_SHORT'] == 0) & (imputed_df['trigger_map_GNRH'] == 1)).sum()
            print(f"Imputation {idx+1}: {n_illegal_after} samples with protocol_map=LONG and trigger_map=GNRH (one-hot) after correction.")
        else:
            print(f"Imputation {idx+1}: Could not find protocol_map_SHORT and trigger_map_GNRH columns for illegal combination check.")


def drop_constant_inputs(df, input_vars, outcome_var):
    """
    Drop inputs with fewer than two observed levels where the outcome is present
    (e.g. treatment_mapping for ICSI-only outcomes such as fert_rate_icsi).
    """
    usable = []
    for var in input_vars:
        n_levels = df.loc[df[outcome_var].notna(), var].dropna().nunique()
        if n_levels < 2:
            print(f'  {var} has {n_levels} level(s) for {outcome_var}; excluded from this model')
            continue
        usable.append(var)
    return usable


def _delta_se(f, params, cov):
    """Standard error of a scalar function of the coefficients, by the delta method."""
    grad = np.zeros(len(params))
    for j in range(len(params)):
        step = 1e-6 * max(1.0, abs(params[j]))
        bp = params.copy(); bp[j] += step
        bm = params.copy(); bm[j] -= step
        grad[j] = (f(bp) - f(bm)) / (2.0 * step)
    var = float(grad @ cov @ grad)
    return np.sqrt(var) if var > 0 else np.nan


def marginal_differences(results, exog, base_prefix, summary=None):
    """
    Standardised (marginal) differences: mean prediction with every cycle set to
    each non-reference level of base_prefix minus the mean with every cycle set
    to the reference (returned under '__reference__'). Delta-method SEs.
    `summary` picks the category for ordinal models. Returns {key: (estimate, se)}.
    """
    base_cols = [c for c in exog.columns if c.startswith(base_prefix + '_')]
    if not base_cols:
        return {}

    params = np.asarray(results.params, dtype=float)
    cov = np.asarray(results.cov_params(), dtype=float)

    X_ref = exog.copy()
    X_ref[base_cols] = 0.0
    X_ref = X_ref.values.astype(float)

    def mean_pred(beta, X):
        pred = np.asarray(results.model.predict(beta, exog=X), dtype=float)
        if summary is not None:
            pred = summary(pred)
        return float(np.mean(pred))

    out = {'__reference__': (mean_pred(params, X_ref),
                             _delta_se(lambda b: mean_pred(b, X_ref), params, cov))}

    for col in base_cols:
        X_g = exog.copy()
        X_g[base_cols] = 0.0
        X_g[col] = 1.0
        X_g = X_g.values.astype(float)

        def f(beta, X_g=X_g):
            return mean_pred(beta, X_g) - mean_pred(beta, X_ref)

        out[col] = (f(params), _delta_se(f, params, cov))
    return out


def fraction_missing_information(rubin_df, n_imputations=N_IMPUTATIONS):
    """
    Fraction of missing information recovered from the Rubin degrees of freedom:
        r = 1 / (sqrt(nu / (m - 1)) - 1),  gamma = (r + 2 / (nu + 3)) / (r + 1)
    NaN where nu <= m - 1.
    """
    nu = np.asarray(rubin_df, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        r = 1.0 / (np.sqrt(nu / (n_imputations - 1)) - 1.0)
        gamma = (r + 2.0 / (nu + 3.0)) / (r + 1.0)
    gamma = np.where(nu > n_imputations - 1, gamma, np.nan)
    return float(gamma) if np.ndim(rubin_df) == 0 else gamma


def pool_scalar(estimates, ses):
    """Combine a scalar estimate across imputations with Rubin's rules."""
    m = len(estimates)
    estimates = np.asarray(estimates, dtype=float)
    ses = np.asarray(ses, dtype=float)

    q_bar = estimates.mean()
    u_bar = np.mean(ses ** 2)
    b = estimates.var(ddof=1) if m > 1 else 0.0
    se = np.sqrt(u_bar + (1 + 1 / m) * b)

    if b > 0:
        df = (m - 1) * (1 + u_bar / ((1 + 1 / m) * b)) ** 2
    else:
        df = 1e6

    t_crit = t.ppf(0.975, df)
    p = 2 * (1 - t.cdf(abs(q_bar / se), df))
    return q_bar, se, q_bar - t_crit * se, q_bar + t_crit * se, p


MD_COLUMNS = ['Marginal_Difference', 'Marginal_Diff_CI_Lower',
              'Marginal_Diff_CI_Upper', 'Marginal_Diff_P_value']
REF_COLUMNS = ['Reference_Value', 'Reference_CI_Lower', 'Reference_CI_Upper']


def attach_marginal_differences(results_df, contrast_list):
    """
    Pool per-imputation marginal differences onto the results table. Reference_Value
    (the predicted outcome if every cycle were in the reference group) is repeated
    on each row it applies to.
    """
    results_df = results_df.copy()
    for c in MD_COLUMNS + REF_COLUMNS:
        results_df[c] = np.nan
    if not contrast_list:
        return results_df

    def pooled(key):
        pairs = [d[key] for d in contrast_list if key in d and not pd.isna(d[key][1])]
        return pool_scalar([a for a, _ in pairs], [s for _, s in pairs]) if pairs else None

    ref = pooled('__reference__')
    filled = []
    for col in dict.fromkeys(k for d in contrast_list for k in d):
        if col == '__reference__' or col not in results_df.index:
            continue
        stats = pooled(col)
        if stats is None:
            continue
        est, se, lo, hi, p = stats
        results_df.loc[col, MD_COLUMNS] = [est, lo, hi, p]
        filled.append(col)

    if ref is not None and filled:
        results_df.loc[filled, REF_COLUMNS] = [ref[0], ref[2], ref[3]]
    return results_df
