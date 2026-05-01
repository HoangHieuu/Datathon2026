#!/usr/bin/env python3
"""
VinDatathon 2026 — Part 3: Time Series Forecasting Pipeline
Forecasts Revenue and COGS for 548 days (2023-01-01 to 2024-07-01)
"""

import numpy as np
import pandas as pd
import warnings
import os
import json
from scipy.optimize import nnls
warnings.filterwarnings('ignore')

# ============================================================
# CONSTANTS
# ============================================================
DATA_DIR = 'data/'
OUTPUT_DIR = './output/'
CACHE_DIR = './output/model_cache/'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# Tet (Lunar New Year) dates
TET_DATES = {
    2013: pd.Timestamp('2013-02-10'),
    2014: pd.Timestamp('2014-01-31'),
    2015: pd.Timestamp('2015-02-19'),
    2016: pd.Timestamp('2016-02-08'),
    2017: pd.Timestamp('2017-01-28'),
    2018: pd.Timestamp('2018-02-16'),
    2019: pd.Timestamp('2019-02-05'),
    2020: pd.Timestamp('2020-01-25'),
    2021: pd.Timestamp('2021-02-12'),
    2022: pd.Timestamp('2022-02-01'),
    2023: pd.Timestamp('2023-01-22'),
    2024: pd.Timestamp('2024-02-10'),
}

# Promo schedule: (name, start_month, start_day, duration, discount, recurrence)
PROMO_SCHEDULE = [
    ('spring_sale',    3, 18, 30, 12, True),
    ('mid_year',       6, 23, 29, 18, True),
    ('fall_launch',    8, 30, 32, 10, True),
    ('year_end',      11, 18, 45, 20, True),
    ('urban_blowout',  7, 30, 33, None, 'odd'),
    ('rural_special',  1, 30, 30, 15, 'odd'),
]

# VN fixed holidays
VN_FIXED_HOLIDAYS = [
    (1,  1,  'new_year'),
    (3,  8,  'womens_day'),
    (4,  30, 'reunification'),
    (5,  1,  'labor_day'),
    (9,  2,  'national_day'),
    (10, 20, 'vn_womens_day'),
    (11, 11, 'dd_1111'),
    (12, 12, 'dd_1212'),
    (12, 24, 'christmas_eve'),
    (12, 25, 'christmas'),
]

# ============================================================
# STEP 1: LOAD DATA
# ============================================================
print("=" * 60)
print("STEP 1: Loading data")
print("=" * 60)
sales = pd.read_csv(DATA_DIR + 'sales.csv')
sales['Date'] = pd.to_datetime(sales['Date'])
sales = sales.sort_values('Date').reset_index(drop=True)
print(f"Training: {sales['Date'].min().date()} to {sales['Date'].max().date()} ({len(sales)} rows)")

sample_sub = pd.read_csv(DATA_DIR + 'sample_submission.csv')
sample_sub['Date'] = pd.to_datetime(sample_sub['Date'])
test_dates = sample_sub['Date']
print(f"Test: {test_dates.min().date()} to {test_dates.max().date()} ({len(test_dates)} rows)")

# ============================================================
# STEP 2: FEATURE ENGINEERING
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Feature Engineering")
print("=" * 60)

def build_features(dates):
    """Pure calendar-only features — no lag features."""
    df = pd.DataFrame({'Date': dates})
    d = df['Date']
    TAU = 2 * np.pi

    # (a) Calendar basics
    df['year'] = d.dt.year
    df['month'] = d.dt.month
    df['day'] = d.dt.day
    df['dow'] = d.dt.dayofweek
    df['doy'] = d.dt.dayofyear
    df['quarter'] = d.dt.quarter
    df['is_weekend'] = (df['dow'] >= 5).astype(int)
    df['days_to_eom'] = d.dt.days_in_month - df['day']
    df['days_from_som'] = df['day'] - 1
    df['dim'] = d.dt.days_in_month

    # (b) Edge-of-month indicators
    for k in [1, 2, 3]:
        df[f'is_last{k}'] = (df['days_to_eom'] <= k - 1).astype(int)
        df[f'is_first{k}'] = (df['days_from_som'] <= k - 1).astype(int)

    # (c) Trend anchor + regime
    df['t_days'] = (d - pd.Timestamp('2020-01-01')).dt.days
    df['t_years'] = df['t_days'] / 365.25
    df['regime_pre2019'] = (df['year'] <= 2018).astype(int)
    df['regime_2019'] = (df['year'] == 2019).astype(int)
    df['regime_post2019'] = (df['year'] >= 2020).astype(int)

    # (d) Fourier features
    for k in (1, 2, 3, 4, 5):
        df[f'sin_y{k}'] = np.sin(TAU * k * df['doy'] / 365.25)
        df[f'cos_y{k}'] = np.cos(TAU * k * df['doy'] / 365.25)
    for k in (1, 2):
        df[f'sin_w{k}'] = np.sin(TAU * k * df['dow'] / 7.0)
        df[f'cos_w{k}'] = np.cos(TAU * k * df['dow'] / 7.0)
    for k in (1, 2):
        df[f'sin_m{k}'] = np.sin(TAU * k * (df['day'] - 1) / df['dim'])
        df[f'cos_m{k}'] = np.cos(TAU * k * (df['day'] - 1) / df['dim'])

    # (e) VN fixed holidays
    for (m, dd_, name) in VN_FIXED_HOLIDAYS:
        df[f'hol_{name}'] = ((df['month'] == m) & (df['day'] == dd_)).astype(int)

    # (f) Tet features
    tet_lut = {y: pd.Timestamp(v) for y, v in TET_DATES.items()}

    def nearest_tet_diff(dd):
        cands = [tet_lut.get(dd.year), tet_lut.get(dd.year - 1), tet_lut.get(dd.year + 1)]
        cands = [c for c in cands if c is not None]
        valid = [(dd - c).days for c in cands if abs((dd - c).days) <= 45]
        return min(valid) if valid else 999

    diffs = np.array([nearest_tet_diff(dd) for dd in d])
    df['tet_days_diff'] = diffs
    df['tet_in_7'] = (np.abs(diffs) <= 7).astype(int)
    df['tet_in_14'] = (np.abs(diffs) <= 14).astype(int)
    df['tet_before_7'] = ((diffs >= -7) & (diffs < 0)).astype(int)
    df['tet_after_7'] = ((diffs > 0) & (diffs <= 7)).astype(int)
    df['tet_on'] = (diffs == 0).astype(int)

    # (g) Black Friday
    def is_black_friday(dd):
        if dd.month != 11:
            return 0
        last = pd.Timestamp(year=dd.year, month=11, day=30)
        last_fri = last - pd.Timedelta(days=(last.dayofweek - 4) % 7)
        return int(dd == last_fri)
    df['hol_black_friday'] = [is_black_friday(dd) for dd in d]

    # (h) Promo windows
    yrs = sorted(set(df['year'].tolist()))
    for (name, sm, sd, dur, disc, recur) in PROMO_SCHEDULE:
        in_prom = np.zeros(len(df), dtype=int)
        since = np.full(len(df), -1.0)
        until = np.full(len(df), -1.0)
        discount = np.zeros(len(df))
        for y in range(min(yrs) - 1, max(yrs) + 2):
            if recur == 'odd' and y % 2 == 0:
                continue
            start = pd.Timestamp(year=y, month=sm, day=sd)
            end = start + pd.Timedelta(days=dur)
            mask = (d >= start) & (d <= end)
            in_prom[mask.values] = 1
            since[mask.values] = (d[mask] - start).dt.days.values
            until[mask.values] = (end - d[mask]).dt.days.values
            discount[mask.values] = disc or 0
        df[f'promo_{name}'] = in_prom
        df[f'promo_{name}_since'] = since
        df[f'promo_{name}_until'] = until
        df[f'promo_{name}_disc'] = discount

    # (i) Odd-year indicator
    df['is_odd_year'] = (df['year'] % 2).astype(int)

    return df

feat_train = build_features(sales['Date'])
feat_test = build_features(test_dates)

# Align columns
for col in feat_train.columns:
    if col not in feat_test.columns:
        feat_test[col] = 0
feat_test = feat_test[feat_train.columns]

feature_cols = [c for c in feat_train.columns if c != 'Date']
print(f"Feature columns: {len(feature_cols)}")
print(f"Training shape: {feat_train.shape}")
print(f"Test shape: {feat_test.shape}")

# Save features
feat_train.to_csv(OUTPUT_DIR + 'features_train.csv', index=False)
feat_test.to_csv(OUTPUT_DIR + 'features_test.csv', index=False)
print("Features saved.")

# ============================================================
# STEP 3: SAMPLE WEIGHTING
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: Sample Weighting (high_era scheme)")
print("=" * 60)

def get_sample_weights(dates, scheme='high_era'):
    """
    Era-based sample weighting to handle regime drift.

    Available schemes:
      'high_era'  : 2014-2018 weight=1.0, rest=0.01  (baseline)
      't1718'      : 2017-2018 weight=1.0, rest=0.01  (recent peak focus)
      'up_HIGH'    : smooth ramp-up from 0.01 (2012) to 1.0 (2016), then hold
      'analog'     : 2019 only weight=1.0, rest=0.01 (analogous year)
      'up_2018'   : smooth ramp-up from 0.01 (2012) to 1.0 (2018)
    """
    years = pd.Series(dates).dt.year.values
    if scheme == 'high_era':
        w = np.full(len(dates), 0.01)
        w[(years >= 2014) & (years <= 2018)] = 1.0
    elif scheme == 't1718':
        w = np.full(len(dates), 0.01)
        w[(years >= 2017) & (years <= 2018)] = 1.0
    elif scheme == 'up_HIGH':
        w = np.zeros(len(dates)) + 0.01
        for y in range(2012, 2019):
            mask = years == y
            if y <= 2016:
                w[mask] = (y - 2012) / (2016 - 2012) * 0.99 + 0.01
            else:
                w[mask] = 1.0
    elif scheme == 'analog':
        w = np.full(len(dates), 0.01)
        w[years == 2019] = 1.0
    elif scheme == 'up_2018':
        w = np.zeros(len(dates)) + 0.01
        for y in range(2012, 2019):
            mask = years == y
            w[mask] = (y - 2012) / (2018 - 2012) * 0.99 + 0.01
    elif scheme == 'uniform':
        w = np.ones(len(dates))
    else:
        raise ValueError(f"Unknown scheme: {scheme}")
    return w


# --- All weight schemes for IX.2 (NNLS) ---
WEIGHT_SCHEMES = ['high_era', 't1718', 'up_HIGH']
train_weights = get_sample_weights(sales['Date'], scheme='high_era')

print("Weight distribution (high_era):")
for y in sorted(sales['Date'].dt.year.unique()):
    mask = sales['Date'].dt.year == y
    print(f"  {y}: weight={train_weights[mask].mean():.2f}, n={mask.sum()}")

# ============================================================
# STEP 4: CV FOLDS + DATA PREPARATION
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: CV Folds Setup")
print("=" * 60)

X_all = feat_train[feature_cols].values
y_rev_all = sales['Revenue'].values
y_cog_all = sales['COGS'].values
y_rev_log_all = np.log(y_rev_all)
y_cog_log_all = np.log(y_cog_all)
all_dates = sales['Date']

X_test = feat_test[feature_cols].values
test_dates_arr = feat_test['Date']

cv_folds = {
    'A': {
        'train_end': pd.Timestamp('2021-12-31'),
        'val_start': pd.Timestamp('2022-01-01'),
        'val_end': pd.Timestamp('2022-12-31'),
        'desc': 'Fold A: validate on 2022 (primary)',
    },
    'B': {
        'train_end': pd.Timestamp('2020-12-31'),
        'val_start': pd.Timestamp('2021-01-01'),
        'val_end': pd.Timestamp('2021-12-31'),
        'desc': 'Fold B: validate on 2021 (stability)',
    },
    'C': {
        'train_end': pd.Timestamp('2021-06-30'),
        'val_start': pd.Timestamp('2021-07-01'),
        'val_end': pd.Timestamp('2022-06-30'),
        'desc': 'Fold C: rolling 12-month (horizon)',
    },
}

def get_fold_indices(fold_cfg, dates):
    dates_series = pd.Series(dates)
    train_mask = dates_series <= fold_cfg['train_end']
    val_mask = (dates_series >= fold_cfg['val_start']) & (dates_series <= fold_cfg['val_end'])
    return train_mask.values, val_mask.values

for name, cfg in cv_folds.items():
    train_mask, val_mask = get_fold_indices(cfg, all_dates)
    print(f"  {name}: Train n={train_mask.sum()}, Val n={val_mask.sum()} | {cfg['desc']}")

# ============================================================
# STEP 5: M1 — RIDGE REGRESSION
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: M1 — Ridge Regression")
print("=" * 60)
from sklearn.linear_model import Ridge

def train_ridge(X_train, y_train, alpha=3.0):
    X_df = pd.DataFrame(X_train)
    mu = X_df.mean(axis=0).values
    sigma = X_df.std(axis=0).values.copy()
    sigma[sigma == 0] = 1
    Xs = (X_train - mu) / sigma
    model = Ridge(alpha=alpha, random_state=42)
    model.fit(Xs, y_train)
    return model, (mu, sigma)

def predict_ridge(model, X_test, stats):
    mu, sigma = stats
    return model.predict((X_test - mu) / sigma)

# Revenue
ridge_rev_model, ridge_rev_stats = train_ridge(X_all, y_rev_log_all, alpha=3.0)
p_ridge_rev_test = np.exp(predict_ridge(ridge_rev_model, X_test, ridge_rev_stats))

# COGS
ridge_cog_model, ridge_cog_stats = train_ridge(X_all, y_cog_log_all, alpha=3.0)
p_ridge_cog_test = np.exp(predict_ridge(ridge_cog_model, X_test, ridge_cog_stats))

print(f"Ridge Revenue: mean={p_ridge_rev_test.mean():,.0f}")
print(f"Ridge COGS: mean={p_ridge_cog_test.mean():,.0f}")

# CV evaluation
def eval_ridge_cv(model, stats, y_true_log, dates, target_name=''):
    for name, cfg in cv_folds.items():
        train_mask, val_mask = get_fold_indices(cfg, dates)
        X_val = X_all[val_mask]
        y_val = np.exp(y_true_log[val_mask])
        p_val = np.exp(predict_ridge(model, X_val, stats))
        mae = np.mean(np.abs(p_val - y_val))
        print(f"  {name} — {target_name} MAE: {mae:,.0f}")

print("\nRidge CV Revenue:")
eval_ridge_cv(ridge_rev_model, ridge_rev_stats, y_rev_log_all, all_dates, 'Revenue')
print("\nRidge CV COGS:")
eval_ridge_cv(ridge_cog_model, ridge_cog_stats, y_cog_log_all, all_dates, 'COGS')

np.savez(CACHE_DIR + 'ridge_test.npz',
         p_ridge_rev=p_ridge_rev_test, p_ridge_cog=p_ridge_cog_test)
print("Ridge cached.")

# ============================================================
# STEP 6: M2 — LIGHTGBM BASE (multiple weight schemes for IX.2)
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: M2 — LightGBM Base (multi-scheme)")
print("=" * 60)
import lightgbm as lgb

LGB_PARAMS = dict(
    objective='regression', metric='mae',
    learning_rate=0.03, num_leaves=63,
    min_data_in_leaf=30,
    feature_fraction=0.85, bagging_fraction=0.85, bagging_freq=5,
    lambda_l2=1.0, seed=42, verbosity=-1,
)

LGB_PARAMS_HUBER = dict(
    objective='huber', alpha=1.0,
    learning_rate=0.03, num_leaves=63,
    min_data_in_leaf=30,
    feature_fraction=0.85, bagging_fraction=0.85, bagging_freq=5,
    lambda_l2=1.0, seed=42, verbosity=-1,
)

# Composite scoring weights — equal weight to MAE and RMSE, slightly less to R^2
COMPOSITE_W_MAE = 0.35
COMPOSITE_W_RMSE = 0.35
COMPOSITE_W_R2 = 0.30


def compute_all_metrics(y_true, y_pred):
    """Return MAE, RMSE, R^2 on original (non-log) scale."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2}


def composite_score(metrics, mae_b, rmse_b, r2_b):
    """Normalized composite: lower is better."""
    return (COMPOSITE_W_MAE  * (metrics['MAE'] / mae_b)
          + COMPOSITE_W_RMSE * (metrics['RMSE'] / rmse_b)
          - COMPOSITE_W_R2   * (metrics['R2'] - r2_b))

def train_lgb_two_stage(X_train_df, y_train, weights,
                        n_early=300, max_rounds=5000,
                        lgb_params_override=None):
    """Two-stage: early stopping on last 180 days, then retrain on full data."""
    params = lgb_params_override if lgb_params_override is not None else LGB_PARAMS
    intern = pd.Timestamp(pd.Series(X_train_df['Date'].values).max()) - pd.Timedelta(days=180)
    fit_idx = X_train_df['Date'] <= intern
    ins_idx = X_train_df['Date'] > intern

    X_fit = X_train_df.loc[fit_idx, feature_cols].values
    y_fit = y_train[fit_idx]
    w_fit = weights[fit_idx]
    X_ins = X_train_df.loc[ins_idx, feature_cols].values
    y_ins = y_train[ins_idx]
    w_ins = weights[ins_idx]

    d_fit = lgb.Dataset(X_fit, y_fit, weight=w_fit)
    d_ins = lgb.Dataset(X_ins, y_ins, weight=w_ins, reference=d_fit)

    booster_es = lgb.train(
        params, d_fit, num_boost_round=max_rounds, valid_sets=[d_ins],
        callbacks=[lgb.early_stopping(n_early, verbose=False), lgb.log_evaluation(0)],
    )
    print(f"    Early stopping: best_iter={booster_es.best_iteration}")

    d_full = lgb.Dataset(X_train_df[feature_cols].values, y_train, weight=weights)
    booster_final = lgb.train(params, d_full, num_boost_round=booster_es.best_iteration)
    return booster_final

# Prepare DataFrame with Date for LGB
feat_train_lgb = feat_train.copy()
feat_train_lgb['Date'] = sales['Date'].values

# --- Train base LGB for each weight scheme (IX.2) ---
lgb_base_preds = {}   # scheme -> {'rev': array, 'cog': array}

for scheme in WEIGHT_SCHEMES:
    w_scheme = get_sample_weights(sales['Date'], scheme=scheme)
    print(f"\n  [{scheme}] Training LGB Base Revenue...")
    booster_r = train_lgb_two_stage(feat_train_lgb, y_rev_log_all, w_scheme)
    p_rev = np.exp(booster_r.predict(X_test))
    print(f"  [{scheme}] Training LGB Base COGS...")
    booster_c = train_lgb_two_stage(feat_train_lgb, y_cog_log_all, w_scheme)
    p_cog = np.exp(booster_c.predict(X_test))
    lgb_base_preds[scheme] = {'rev': p_rev, 'cog': p_cog}
    print(f"  [{scheme}] Revenue mean={p_rev.mean():,.0f}, COGS mean={p_cog.mean():,.0f}")

# Default to high_era for main pipeline
p_lgb_rev_test = lgb_base_preds['high_era']['rev']
p_lgb_cog_test  = lgb_base_preds['high_era']['cog']

# Cache all schemes
for scheme, preds in lgb_base_preds.items():
    np.savez(CACHE_DIR + f'lgb_base_{scheme}.npz',
             p_lgb_rev=preds['rev'], p_lgb_cog=preds['cog'])
np.savez(CACHE_DIR + 'lgb_base_test.npz',
         p_lgb_rev=p_lgb_rev_test, p_lgb_cog=p_lgb_cog_test)
print("\nLGB Base (all schemes) cached.")

# ============================================================
# STEP 7: M3 — PROPHET
# ============================================================
print("\n" + "=" * 60)
print("STEP 7: M3 — Prophet")
print("=" * 60)
from prophet import Prophet

def build_promo_regressors(dates):
    promo_cols = [c for c in feature_cols if c.startswith('promo_')]
    feat = build_features(dates)
    return feat[['Date'] + promo_cols].rename(columns={'Date': 'ds'})

def fit_prophet(train_dates, y_values, post_regime_only=True):
    tdf = pd.DataFrame({'ds': train_dates, 'y': y_values})
    if post_regime_only:
        tdf = tdf[tdf['ds'] >= '2020-01-01']
        print(f"  Training on post-regime: {len(tdf)} rows")
    m = Prophet(
        yearly_seasonality=True, weekly_seasonality=True,
        daily_seasonality=False, seasonality_mode='multiplicative',
        changepoint_prior_scale=0.05,
    )
    promo_df = build_promo_regressors(train_dates)
    if post_regime_only:
        promo_df = promo_df[promo_df['ds'] >= '2020-01-01']
    tdf = tdf.merge(promo_df, on='ds', how='left')
    for col in [c for c in tdf.columns if c.startswith('promo_')]:
        m.add_regressor(col)
    m.fit(tdf)
    return m

def predict_prophet(model, test_dates):
    vdf = pd.DataFrame({'ds': test_dates})
    vdf = vdf.merge(build_promo_regressors(test_dates), on='ds', how='left')
    return np.exp(model.predict(vdf)['yhat'].values)

print("Training Prophet Revenue...")
prophet_rev = fit_prophet(sales['Date'], y_rev_log_all, post_regime_only=True)
p_prophet_rev_test = predict_prophet(prophet_rev, test_dates_arr)

print("Training Prophet COGS...")
prophet_cog = fit_prophet(sales['Date'], y_cog_log_all, post_regime_only=True)
p_prophet_cog_test = predict_prophet(prophet_cog, test_dates_arr)

print(f"Prophet Revenue: mean={p_prophet_rev_test.mean():,.0f}")
print(f"Prophet COGS: mean={p_prophet_cog_test.mean():,.0f}")

np.savez(CACHE_DIR + 'prophet_test.npz',
         p_prophet_rev=p_prophet_rev_test, p_prophet_cog=p_prophet_cog_test)
print("Prophet cached.")

# ============================================================
# STEP 8: Q-SPECIALISTS (8 LightGBM models — high_era only)
# ============================================================
print("\n" + "=" * 60)
print("STEP 8: Q-Specialists (high_era weights)")
print("=" * 60)

QBOOST = 2.0

def get_specialist_weights(dates, target_quarter, base_weights, qboost=QBOOST):
    w = base_weights.copy()
    Q = pd.Series(dates).dt.quarter.values
    w[Q == target_quarter] *= qboost
    return w

specialist_preds = {}

for target_q in [1, 2, 3, 4]:
    for target_var, y_log_arr, var_name in [
        ('Revenue', y_rev_log_all, 'rev'),
        ('COGS', y_cog_log_all, 'cog')
    ]:
        print(f"Training Specialist Q{target_q} {target_var}...")
        spec_weights = get_specialist_weights(pd.Series(all_dates.values), target_q, train_weights, qboost=QBOOST)
        booster = train_lgb_two_stage(feat_train_lgb, y_log_arr, spec_weights)
        p_test = np.exp(booster.predict(X_test))
        specialist_preds[f'Q{target_q}_{var_name}'] = p_test
        print(f"  Q{target_q} {target_var}: mean={p_test.mean():,.0f}")

# Compose by quarter (no averaging — select by quarter)
Q_test = pd.Series(test_dates_arr.values).dt.quarter.values
spec_rev_composed = np.zeros(len(test_dates))
spec_cog_composed = np.zeros(len(test_dates))
for q in [1, 2, 3, 4]:
    mask = Q_test == q
    spec_rev_composed[mask] = specialist_preds[f'Q{q}_rev'][mask]
    spec_cog_composed[mask] = specialist_preds[f'Q{q}_cog'][mask]
    print(f"Q{q}: {mask.sum()} days composed")

print(f"\nSpecialist Revenue composed: mean={spec_rev_composed.mean():,.0f}")
print(f"Specialist COGS composed: mean={spec_cog_composed.mean():,.0f}")

np.savez(CACHE_DIR + 'specialist_composed.npz',
         spec_rev_composed=spec_rev_composed, spec_cog_composed=spec_cog_composed)
print("Specialists cached.")

# ============================================================
# STEP 9: EXTENDED LAYERED ENSEMBLE (IX.1 + IX.2)
# ============================================================
print("\n" + "=" * 60)
print("STEP 9: Extended Layered Ensemble")
print("  IX.1 — Adaptive Per-Quarter Blend Fractions")
print("  IX.2 — CV-Optimized NNLS Ensemble Weights")
print("=" * 60)

# --------------------------------------------------------------------------
# Calibration coefficients (CR, CC) — fixed from Section VIII.2 / LB tuning
CR = 1.26
CC = 1.32

# --------------------------------------------------------------------------
# IX.1: Per-Quarter Blend Sweep on Fold A
#   Layer 1 alpha is now a 4-element array [alpha_Q1..Q4]
#   Q3 is expected to benefit from a larger specialist weight because of
#   the volatile urban_blowout / margin > 1.0 pattern (odd-year Q3).
# --------------------------------------------------------------------------
print("\n--- IX.1: Per-Quarter Blend Fraction Sweep ---")

cfg_a = cv_folds['A']
train_mask_a, val_mask_a = get_fold_indices(cfg_a, all_dates)
X_tr_a = X_all[train_mask_a]
X_va_a = X_all[val_mask_a]
y_tr_r_a = y_rev_all[train_mask_a]
y_va_r_a = y_rev_all[val_mask_a]
y_tr_c_a = y_cog_all[train_mask_a]
y_va_c_a = y_cog_all[val_mask_a]
feat_tr_a = feat_train_lgb[train_mask_a].reset_index(drop=True)
w_tr_a = train_weights[train_mask_a]
fold_train_dates_a = all_dates[train_mask_a]
fold_val_dates_a = all_dates[val_mask_a]
Q_va_a = pd.Series(fold_val_dates_a).dt.quarter.values
n_val_a = val_mask_a.sum()

def train_all_models_for_fold_a():
    """Train Ridge, Prophet, LGB base (high_era), and 4 Q-specialists on Fold A."""
    # Ridge
    ridge_r_m, ridge_r_s = train_ridge(X_tr_a, np.log(y_tr_r_a))
    p_ridge_r_va = np.exp(predict_ridge(ridge_r_m, X_va_a, ridge_r_s))
    ridge_c_m, ridge_c_s = train_ridge(X_tr_a, np.log(y_tr_c_a))
    p_ridge_c_va = np.exp(predict_ridge(ridge_c_m, X_va_a, ridge_c_s))

    # Prophet
    tdf_r = pd.DataFrame({'ds': fold_train_dates_a, 'y': np.log(y_tr_r_a)})
    tdf_r = tdf_r[tdf_r['ds'] >= '2020-01-01']
    m_r = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                  daily_seasonality=False, seasonality_mode='multiplicative',
                  changepoint_prior_scale=0.05)
    promo_r_df = build_promo_regressors(fold_train_dates_a)
    promo_r_df = promo_r_df[promo_r_df['ds'] >= '2020-01-01']
    tdf_r = tdf_r.merge(promo_r_df, on='ds', how='left')
    for col in [c for c in tdf_r.columns if c.startswith('promo_')]:
        m_r.add_regressor(col)
    m_r.fit(tdf_r)
    vdf_r = pd.DataFrame({'ds': fold_val_dates_a}).merge(
        build_promo_regressors(fold_val_dates_a), on='ds', how='left')
    p_prophet_r_va = np.exp(m_r.predict(vdf_r)['yhat'].values)

    tdf_c = pd.DataFrame({'ds': fold_train_dates_a, 'y': np.log(y_tr_c_a)})
    tdf_c = tdf_c[tdf_c['ds'] >= '2020-01-01']
    m_c = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                  daily_seasonality=False, seasonality_mode='multiplicative',
                  changepoint_prior_scale=0.05)
    promo_c_df = build_promo_regressors(fold_train_dates_a)
    promo_c_df = promo_c_df[promo_c_df['ds'] >= '2020-01-01']
    tdf_c = tdf_c.merge(promo_c_df, on='ds', how='left')
    for col in [c for c in tdf_c.columns if c.startswith('promo_')]:
        m_c.add_regressor(col)
    m_c.fit(tdf_c)
    vdf_c = pd.DataFrame({'ds': fold_val_dates_a}).merge(
        build_promo_regressors(fold_val_dates_a), on='ds', how='left')
    p_prophet_c_va = np.exp(m_c.predict(vdf_c)['yhat'].values)

    # LGB base (high_era)
    lgb_r_va = train_lgb_two_stage(feat_tr_a, np.log(y_tr_r_a), w_tr_a)
    p_lgb_r_va = np.exp(lgb_r_va.predict(X_va_a))
    lgb_c_va = train_lgb_two_stage(feat_tr_a, np.log(y_tr_c_a), w_tr_a)
    p_lgb_c_va = np.exp(lgb_c_va.predict(X_va_a))

    # Q-Specialists
    spec_r_va = np.zeros(n_val_a)
    spec_c_va = np.zeros(n_val_a)
    fold_train_dates_series_a = pd.Series(fold_train_dates_a)
    for tq in [1, 2, 3, 4]:
        tq_idx = np.where(Q_va_a == tq)[0]
        if len(tq_idx) == 0:
            continue
        w_r = get_specialist_weights(fold_train_dates_series_a, tq, w_tr_a)
        w_c = get_specialist_weights(fold_train_dates_series_a, tq, w_tr_a)
        lgb_sq_r = train_lgb_two_stage(feat_tr_a, np.log(y_tr_r_a), w_r)
        lgb_sq_c = train_lgb_two_stage(feat_tr_a, np.log(y_tr_c_a), w_c)
        spec_r_va[tq_idx] = np.exp(lgb_sq_r.predict(X_va_a[tq_idx]))
        spec_c_va[tq_idx] = np.exp(lgb_sq_c.predict(X_va_a[tq_idx]))

    return {
        'ridge_rev': p_ridge_r_va, 'ridge_cog': p_ridge_c_va,
        'prophet_rev': p_prophet_r_va, 'prophet_cog': p_prophet_c_va,
        'lgb_rev': p_lgb_r_va, 'lgb_cog': p_lgb_c_va,
        'spec_rev': spec_r_va, 'spec_cog': spec_c_va,
    }

fold_preds = train_all_models_for_fold_a()

def compute_blend_metrics(fold_preds, alpha_Q, cr, cc):
    """Compute MAE, RMSE, R^2 for the blended ensemble on Fold A."""
    mae_parts = []; rmse_parts = []; sse_parts = []; sst_parts = []
    for target, p_base, p_spec, y_va in [
        ('rev', fold_preds['lgb_rev'], fold_preds['spec_rev'], y_va_r_a),
        ('cog', fold_preds['lgb_cog'], fold_preds['spec_cog'], y_va_c_a),
    ]:
        lgb_blend = np.zeros(n_val_a)
        for tq in [1, 2, 3, 4]:
            tq_idx = np.where(Q_va_a == tq)[0]
            if len(tq_idx) == 0:
                continue
            lgb_blend[tq_idx] = alpha_Q[tq - 1] * p_spec[tq_idx] + (1 - alpha_Q[tq - 1]) * p_base[tq_idx]

        ridge_v = fold_preds[f'ridge_{target}']
        proph_v = fold_preds[f'prophet_{target}']
        raw = 0.10 * proph_v + 0.10 * ridge_v + 0.80 * lgb_blend
        pred = cr * raw if target == 'rev' else cc * raw
        mae_parts.append(np.mean(np.abs(pred - y_va)))
        rmse_parts.append(np.sqrt(np.mean((pred - y_va)**2)))
        sse_parts.append(np.sum((pred - y_va)**2))
        sst_parts.append(np.sum((y_va - y_va.mean())**2))
    mae_total = sum(mae_parts)
    rmse_total = np.sqrt(sum(r**2 for r in rmse_parts))
    r2_overall = 1 - sum(sse_parts) / sum(sst_parts)
    return {'MAE': mae_total, 'RMSE': rmse_total, 'R2': r2_overall}

# --- Per-quarter alpha sweep (composite score: MAE + RMSE + R^2) ---
# Search space: each quarter independently from {0.3, 0.4, 0.5, 0.6, 0.7}
# We do a greedy coordinate descent: fix 3 quarters, sweep the 4th.
# Start from uniform alpha = [0.6, 0.6, 0.6, 0.6].
alpha_Q = np.array([0.6, 0.6, 0.6, 0.6])
ALPHA_Q_BOUNDS = [0.3, 0.4, 0.5, 0.6, 0.7]

# Capture baseline metrics for composite score normalization
base_metrics = compute_blend_metrics(fold_preds, alpha_Q, CR, CC)
mae_b = base_metrics['MAE']; rmse_b = base_metrics['RMSE']; r2_b = base_metrics['R2']
base_score = composite_score(base_metrics, mae_b, rmse_b, r2_b)

print(f"\n  Initial alpha_Q = {alpha_Q.tolist()}")
print(f"  Initial (MAE={base_metrics['MAE']:,.0f}, RMSE={base_metrics['RMSE']:,.0f}, R2={base_metrics['R2']:.4f})")

for _pass in range(3):   # 3 passes of coordinate descent
    improved = False
    for tq_idx, tq_name in enumerate(['Q1', 'Q2', 'Q3', 'Q4']):
        best_a = alpha_Q[tq_idx]
        for a_candidate in ALPHA_Q_BOUNDS:
            trial = alpha_Q.copy()
            trial[tq_idx] = a_candidate
            m = compute_blend_metrics(fold_preds, trial, CR, CC)
            score = composite_score(m, mae_b, rmse_b, r2_b)
            if score < base_score:
                best_a = a_candidate
                base_score = score
                base_metrics = m
                improved = True
        alpha_Q[tq_idx] = best_a
    print(f"  Pass {_pass + 1}: alpha_Q = {alpha_Q.tolist()}, "
          f"MAE={base_metrics['MAE']:,.0f}, RMSE={base_metrics['RMSE']:,.0f}, "
          f"R2={base_metrics['R2']:.4f}, composite={base_score:.4f}")
    if not improved:
        break

best_alpha_Q = alpha_Q.tolist()
print(f"\n  Best per-quarter alpha (Fold A): {best_alpha_Q}")

# --------------------------------------------------------------------------
# OBJECTIVE GRID SEARCH — compare L2, L1, and Huber on Fold A.
# --------------------------------------------------------------------------
print("\n" + "=" * 60)
print("LIGHTGBM OBJECTIVE GRID SEARCH (Fold A)")
print("=" * 60)

objective_candidates = [
    {'label': 'regression', 'params': LGB_PARAMS.copy()},
    {'label': 'regression_l1', 'params': {**LGB_PARAMS, 'objective': 'regression_l1'}},
]
for delta in [0.7, 1.0, 1.5]:
    params_trial = LGB_PARAMS_HUBER.copy()
    params_trial['alpha'] = delta
    objective_candidates.append({'label': f'huber_delta_{delta}', 'params': params_trial})

objective_results = []

for candidate in objective_candidates:
    params_trial = candidate['params']

    nnls_pred_candidate = {}
    for scheme in WEIGHT_SCHEMES:
        w = get_sample_weights(fold_train_dates_a, scheme=scheme)
        booster_r = train_lgb_two_stage(feat_tr_a, np.log(y_tr_r_a), w,
                                        lgb_params_override=params_trial)
        booster_c = train_lgb_two_stage(feat_tr_a, np.log(y_tr_c_a), w,
                                        lgb_params_override=params_trial)
        nnls_pred_candidate[scheme] = {
            'rev': np.exp(booster_r.predict(X_va_a)),
            'cog': np.exp(booster_c.predict(X_va_a)),
        }

    A_candidate_rev = np.column_stack([nnls_pred_candidate[s]['rev'] for s in WEIGHT_SCHEMES])
    A_candidate_cog = np.column_stack([nnls_pred_candidate[s]['cog'] for s in WEIGHT_SCHEMES])
    w_candidate_rev, _ = nnls(A_candidate_rev, y_va_r_a)
    w_candidate_cog, _ = nnls(A_candidate_cog, y_va_c_a)
    w_candidate_rev_norm = w_candidate_rev / w_candidate_rev.sum()
    w_candidate_cog_norm = w_candidate_cog / w_candidate_cog.sum()
    p_candidate_r = A_candidate_rev @ w_candidate_rev_norm
    p_candidate_c = A_candidate_cog @ w_candidate_cog_norm

    spec_r = np.zeros(n_val_a)
    spec_c = np.zeros(n_val_a)
    for tq in [1, 2, 3, 4]:
        tq_idx = np.where(Q_va_a == tq)[0]
        if len(tq_idx) == 0: continue
        w_r = get_specialist_weights(pd.Series(fold_train_dates_a), tq, w_tr_a)
        w_c = get_specialist_weights(pd.Series(fold_train_dates_a), tq, w_tr_a)
        lgb_sq_r = train_lgb_two_stage(feat_tr_a, np.log(y_tr_r_a), w_r,
                                       lgb_params_override=params_trial)
        lgb_sq_c = train_lgb_two_stage(feat_tr_a, np.log(y_tr_c_a), w_c,
                                       lgb_params_override=params_trial)
        spec_r[tq_idx] = np.exp(lgb_sq_r.predict(X_va_a[tq_idx]))
        spec_c[tq_idx] = np.exp(lgb_sq_c.predict(X_va_a[tq_idx]))

    fold_preds_candidate = {
        'ridge_rev': fold_preds['ridge_rev'], 'ridge_cog': fold_preds['ridge_cog'],
        'prophet_rev': fold_preds['prophet_rev'], 'prophet_cog': fold_preds['prophet_cog'],
        'lgb_rev': p_candidate_r, 'lgb_cog': p_candidate_c,
        'spec_rev': spec_r, 'spec_cog': spec_c,
    }

    m = compute_blend_metrics(fold_preds_candidate, alpha_Q, CR, CC)
    score = composite_score(m, mae_b, rmse_b, r2_b)
    objective_results.append({'label': candidate['label'], 'params': params_trial, 'score': score, **m})
    print(f"  {candidate['label']}: MAE={m['MAE']:,.0f}, RMSE={m['RMSE']:,.0f}, "
          f"R2={m['R2']:.4f}, composite={score:.4f}")

best_objective_result = min(objective_results, key=lambda x: x['score'])
SELECTED_LGB_LABEL = best_objective_result['label']
print(f"\n  Best objective (composite): {SELECTED_LGB_LABEL} -> "
      f"MAE={best_objective_result['MAE']:,.0f}, "
      f"RMSE={best_objective_result['RMSE']:,.0f}, "
      f"R2={best_objective_result['R2']:.4f}, composite={best_objective_result['score']:.4f}")

LGB_PARAMS = best_objective_result['params'].copy()
print(f"  LGB_PARAMS switched to {SELECTED_LGB_LABEL}")

# --------------------------------------------------------------------------
# IX.2: NNLS Ensemble Weights across LGB weight schemes
# --------------------------------------------------------------------------
print("\n--- IX.2: NNLS Ensemble Weights (Fold A) ---")

def train_lgb_fold_a(scheme, y_tr_log, y_va_log):
    """Train LGB base on Fold A for a given weight scheme."""
    w = get_sample_weights(fold_train_dates_a, scheme=scheme)
    booster = train_lgb_two_stage(feat_tr_a, y_tr_log, w)
    return np.exp(booster.predict(X_va_a))

# Collect predictions from all LGB weight schemes on Fold A validation
nnls_pred_sets = {}   # scheme -> predictions
for scheme in WEIGHT_SCHEMES:
    nnls_pred_sets[scheme] = {
        'rev': train_lgb_fold_a(scheme, np.log(y_tr_r_a), y_va_r_a),
        'cog': train_lgb_fold_a(scheme, np.log(y_tr_c_a), y_va_c_a),
    }
    print(f"  [{scheme}] Revenue mean: {nnls_pred_sets[scheme]['rev'].mean():,.0f}, "
          f"COGS mean: {nnls_pred_sets[scheme]['cog'].mean():,.0f}")

# Build design matrix A and target y for NNLS
# Each row = one day, each column = one weight scheme
n_schemes = len(WEIGHT_SCHEMES)
A_rev = np.column_stack([nnls_pred_sets[s]['rev'] for s in WEIGHT_SCHEMES])
A_cog = np.column_stack([nnls_pred_sets[s]['cog'] for s in WEIGHT_SCHEMES])

# NNLS: minimize ||A @ w - y_va||^2 subject to w >= 0
w_nnls_rev, _ = nnls(A_rev, y_va_r_a)
w_nnls_cog, _ = nnls(A_cog, y_va_c_a)

# Normalize so weights sum to 1 for interpretability
w_nnls_rev_norm = w_nnls_rev / w_nnls_rev.sum()
w_nnls_cog_norm = w_nnls_cog / w_nnls_cog.sum()

print(f"\n  NNLS Revenue weights ({WEIGHT_SCHEMES}): {w_nnls_rev_norm.round(3).tolist()}")
print(f"  NNLS COGS weights  ({WEIGHT_SCHEMES}): {w_nnls_cog_norm.round(3).tolist()}")

# Also compute NNLS on Fold A to compare MAE
p_lgb_nnls_rev_folda = A_rev @ w_nnls_rev_norm
p_lgb_nnls_cog_folda = A_cog @ w_nnls_cog_norm

# --- Final Blend: decide whether to use NNLS or best single scheme ---
# Compare NNLS blend MAE vs high_era MAE on Fold A
mae_nnls_rev = np.mean(np.abs(p_lgb_nnls_rev_folda - y_va_r_a))
mae_nnls_cog = np.mean(np.abs(p_lgb_nnls_cog_folda - y_va_c_a))
mae_high_rev = np.mean(np.abs(nnls_pred_sets['high_era']['rev'] - y_va_r_a))
mae_high_cog = np.mean(np.abs(nnls_pred_sets['high_era']['cog'] - y_va_c_a))
print(f"\n  high_era MAE Fold A — Rev: {mae_high_rev:,.0f}, COGS: {mae_high_cog:,.0f}")
print(f"  NNLS blend MAE Fold A — Rev: {mae_nnls_rev:,.0f}, COGS: {mae_nnls_cog:,.0f}")

# Choose the better one
use_nnls = (mae_nnls_rev + mae_nnls_cog) < (mae_high_rev + mae_high_cog)
if use_nnls:
    print("  -> Using NNLS blended LGB (better on Fold A)")
    p_lgb_rev_folda = p_lgb_nnls_rev_folda
    p_lgb_cog_folda = p_lgb_nnls_cog_folda
    LGB_BLEND_MODE = 'nnls'
else:
    print("  -> Keeping high_era single scheme (better on Fold A)")
    p_lgb_rev_folda = nnls_pred_sets['high_era']['rev']
    p_lgb_cog_folda = nnls_pred_sets['high_era']['cog']
    LGB_BLEND_MODE = 'high_era'

# --------------------------------------------------------------------------
# Rebuild Fold A bundle after the selected LightGBM objective is known.
# --------------------------------------------------------------------------
print("\n--- Rebuilding Fold A bundle with selected objective ---")

spec_r_selected = np.zeros(n_val_a)
spec_c_selected = np.zeros(n_val_a)
for tq in [1, 2, 3, 4]:
    tq_idx = np.where(Q_va_a == tq)[0]
    if len(tq_idx) == 0:
        continue
    w_r = get_specialist_weights(pd.Series(fold_train_dates_a), tq, w_tr_a)
    w_c = get_specialist_weights(pd.Series(fold_train_dates_a), tq, w_tr_a)
    lgb_sq_r = train_lgb_two_stage(feat_tr_a, np.log(y_tr_r_a), w_r)
    lgb_sq_c = train_lgb_two_stage(feat_tr_a, np.log(y_tr_c_a), w_c)
    spec_r_selected[tq_idx] = np.exp(lgb_sq_r.predict(X_va_a[tq_idx]))
    spec_c_selected[tq_idx] = np.exp(lgb_sq_c.predict(X_va_a[tq_idx]))

fold_preds = {
    'ridge_rev': fold_preds['ridge_rev'], 'ridge_cog': fold_preds['ridge_cog'],
    'prophet_rev': fold_preds['prophet_rev'], 'prophet_cog': fold_preds['prophet_cog'],
    'lgb_rev': p_lgb_rev_folda, 'lgb_cog': p_lgb_cog_folda,
    'spec_rev': spec_r_selected, 'spec_cog': spec_c_selected,
}

# Retune alpha_Q after objective and NNLS/high_era choice are locked.
print("\n--- Retuning alpha_Q after objective selection ---")
alpha_Q = np.array(best_alpha_Q, dtype=float)
base_metrics = compute_blend_metrics(fold_preds, alpha_Q, CR, CC)
mae_b = base_metrics['MAE']; rmse_b = base_metrics['RMSE']; r2_b = base_metrics['R2']
base_score = composite_score(base_metrics, mae_b, rmse_b, r2_b)
for _pass in range(3):
    improved = False
    for tq_idx in range(4):
        best_a = alpha_Q[tq_idx]
        for a_candidate in ALPHA_Q_BOUNDS:
            trial = alpha_Q.copy()
            trial[tq_idx] = a_candidate
            m = compute_blend_metrics(fold_preds, trial, CR, CC)
            score = composite_score(m, mae_b, rmse_b, r2_b)
            if score < base_score:
                best_a = a_candidate
                base_score = score
                base_metrics = m
                improved = True
        alpha_Q[tq_idx] = best_a
    print(f"  Pass {_pass + 1}: alpha_Q = {alpha_Q.tolist()}, "
          f"MAE={base_metrics['MAE']:,.0f}, RMSE={base_metrics['RMSE']:,.0f}, "
          f"R2={base_metrics['R2']:.4f}, composite={base_score:.4f}")
    if not improved:
        break
best_alpha_Q = alpha_Q.tolist()

# --------------------------------------------------------------------------
# CR/CC CALIBRATION SWEEP — retune on composite score after Huber switch
# --------------------------------------------------------------------------
print("\n--- CR/CC Calibration Sweep (Composite Score, Fold A) ---")
CR_CANDIDATES = np.linspace(1.00, 1.25, 11)
CC_CANDIDATES = np.linspace(1.00, 1.30, 13)

best_cal_score = float('inf')
best_cr, best_cc = CR, CC
for cr_t in CR_CANDIDATES:
    for cc_t in CC_CANDIDATES:
        m = compute_blend_metrics(fold_preds, alpha_Q, cr_t, cc_t)
        score = composite_score(m, mae_b, rmse_b, r2_b)
        if score < best_cal_score:
            best_cal_score = score
            best_cr, best_cc = cr_t, cc_t
print(f"  Previous CR={CR:.3f}, CC={CC:.3f}")
print(f"  Best CR={best_cr:.3f}, CC={best_cc:.3f}, composite={best_cal_score:.4f}")
print(f"  Delta vs previous: CR {CR:.3f} -> {best_cr:.3f}, CC {CC:.3f} -> {best_cc:.3f}")
CR, CC = best_cr, best_cc

# --------------------------------------------------------------------------
# Final full-data LGB retrain with selected objective before submission.
# --------------------------------------------------------------------------
print("\n--- Final LGB full-data retrain with selected objective ---")
lgb_base_preds = {}
for scheme in WEIGHT_SCHEMES:
    w_scheme = get_sample_weights(sales['Date'], scheme=scheme)
    print(f"  [{scheme}] Final LGB Revenue ({SELECTED_LGB_LABEL})...")
    booster_r = train_lgb_two_stage(feat_train_lgb, y_rev_log_all, w_scheme)
    print(f"  [{scheme}] Final LGB COGS ({SELECTED_LGB_LABEL})...")
    booster_c = train_lgb_two_stage(feat_train_lgb, y_cog_log_all, w_scheme)
    lgb_base_preds[scheme] = {
        'rev': np.exp(booster_r.predict(X_test)),
        'cog': np.exp(booster_c.predict(X_test)),
    }
    np.savez(CACHE_DIR + f'lgb_base_{scheme}.npz',
             p_lgb_rev=lgb_base_preds[scheme]['rev'],
             p_lgb_cog=lgb_base_preds[scheme]['cog'],
             objective=SELECTED_LGB_LABEL)

def nnls_blend_test(scheme_weights_norm, target):
    blended = np.zeros(len(test_dates))
    for i, scheme in enumerate(WEIGHT_SCHEMES):
        blended += scheme_weights_norm[i] * lgb_base_preds[scheme][target]
    return blended

p_lgb_nnls_rev_test = nnls_blend_test(w_nnls_rev_norm, 'rev')
p_lgb_nnls_cog_test = nnls_blend_test(w_nnls_cog_norm, 'cog')
if LGB_BLEND_MODE == 'nnls':
    p_lgb_rev_final = p_lgb_nnls_rev_test
    p_lgb_cog_final = p_lgb_nnls_cog_test
else:
    p_lgb_rev_final = lgb_base_preds['high_era']['rev']
    p_lgb_cog_final = lgb_base_preds['high_era']['cog']

np.savez(CACHE_DIR + 'lgb_base_test.npz',
         p_lgb_rev=p_lgb_rev_final, p_lgb_cog=p_lgb_cog_final,
         objective=SELECTED_LGB_LABEL, blend_mode=LGB_BLEND_MODE)

print("\n--- Final Q-specialist retrain with selected objective ---")
specialist_preds = {}
for target_q in [1, 2, 3, 4]:
    for target_var, y_log_arr, var_name in [
        ('Revenue', y_rev_log_all, 'rev'),
        ('COGS', y_cog_log_all, 'cog')
    ]:
        spec_weights = get_specialist_weights(pd.Series(all_dates.values), target_q, train_weights, qboost=QBOOST)
        booster = train_lgb_two_stage(feat_train_lgb, y_log_arr, spec_weights)
        specialist_preds[f'Q{target_q}_{var_name}'] = np.exp(booster.predict(X_test))

spec_rev_composed = np.zeros(len(test_dates))
spec_cog_composed = np.zeros(len(test_dates))
for q in [1, 2, 3, 4]:
    mask = Q_test == q
    spec_rev_composed[mask] = specialist_preds[f'Q{q}_rev'][mask]
    spec_cog_composed[mask] = specialist_preds[f'Q{q}_cog'][mask]

np.savez(CACHE_DIR + 'specialist_composed.npz',
         spec_rev_composed=spec_rev_composed, spec_cog_composed=spec_cog_composed,
         objective=SELECTED_LGB_LABEL)

# --------------------------------------------------------------------------
# Layer 1: Per-Quarter Blend (IX.1)
# --------------------------------------------------------------------------
print("\n--- Layer 1: Per-Quarter LGB Blend (IX.1) ---")

def apply_quarter_blend(p_base, p_spec_composed, alpha_Q, Q_arr):
    blended = np.zeros_like(p_base)
    for q in [1, 2, 3, 4]:
        mask = Q_arr == q
        blended[mask] = alpha_Q[q - 1] * p_spec_composed[mask] + (1 - alpha_Q[q - 1]) * p_base[mask]
    return blended

lgb_blend_rev = apply_quarter_blend(p_lgb_rev_final, spec_rev_composed, best_alpha_Q, Q_test)
lgb_blend_cog = apply_quarter_blend(p_lgb_cog_final, spec_cog_composed, best_alpha_Q, Q_test)

print(f"  Per-Q alpha: Q1={best_alpha_Q[0]}, Q2={best_alpha_Q[1]}, "
      f"Q3={best_alpha_Q[2]}, Q4={best_alpha_Q[3]}")
print(f"  LGB blend Revenue: mean={lgb_blend_rev.mean():,.0f}")
print(f"  LGB blend COGS:  mean={lgb_blend_cog.mean():,.0f}")

# --------------------------------------------------------------------------
# Layer 2: Merge across model families (still 0.10 / 0.10 / 0.80)
# --------------------------------------------------------------------------
print("\n--- Layer 2: Cross-Family Blend ---")
raw_rev = 0.10 * p_prophet_rev_test + 0.10 * p_ridge_rev_test + 0.80 * lgb_blend_rev
raw_cog = 0.10 * p_prophet_cog_test + 0.10 * p_ridge_cog_test + 0.80 * lgb_blend_cog
print(f"  Raw blend Revenue: mean={raw_rev.mean():,.0f}")
print(f"  Raw blend COGS:  mean={raw_cog.mean():,.0f}")

# --------------------------------------------------------------------------
# Layer 3: Calibration
# --------------------------------------------------------------------------
print("\n--- Layer 3: Calibration ---")
final_rev = CR * raw_rev
final_cog = CC * raw_cog
print(f"  CR (Revenue) = {CR}, CC (COGS) = {CC}")
print(f"  Final Revenue: mean={final_rev.mean():,.0f}")
print(f"  Final COGS:  mean={final_cog.mean():,.0f}")

ALPHA_Q = best_alpha_Q   # rename for final summary

# ============================================================
# STEP 10: FULL CV EVALUATION (all folds, extended ensemble)
# ============================================================
print("\n" + "=" * 60)
print("STEP 10: Full CV Evaluation — All Folds")
print("=" * 60)

def compute_extended_ensemble_cv(fold_cfg, alpha_Q, cr, cc, lgb_blend_mode='high_era'):
    """
    Compute full extended ensemble MAE on one validation fold.
    Uses the same alpha_Q per-quarter blend and NNLS weights from Fold A.
    """
    train_mask, val_mask = get_fold_indices(fold_cfg, all_dates)
    if val_mask.sum() == 0:
        return None

    X_tr = X_all[train_mask]
    X_va = X_all[val_mask]
    y_tr_r = y_rev_all[train_mask]
    y_va_r = y_rev_all[val_mask]
    y_tr_c = y_cog_all[train_mask]
    y_va_c = y_cog_all[val_mask]
    feat_tr = feat_train_lgb[train_mask].reset_index(drop=True)
    w_tr = train_weights[train_mask]
    fold_train_dates = all_dates[train_mask]
    fold_val_dates = all_dates[val_mask]
    Q_va = pd.Series(fold_val_dates).dt.quarter.values
    n_va = val_mask.sum()

    # Ridge
    ridge_r_m, ridge_r_s = train_ridge(X_tr, np.log(y_tr_r))
    p_ridge_r = np.exp(predict_ridge(ridge_r_m, X_va, ridge_r_s))
    ridge_c_m, ridge_c_s = train_ridge(X_tr, np.log(y_tr_c))
    p_ridge_c = np.exp(predict_ridge(ridge_c_m, X_va, ridge_c_s))

    # Prophet
    tdf_r = pd.DataFrame({'ds': fold_train_dates, 'y': np.log(y_tr_r)})
    tdf_r = tdf_r[tdf_r['ds'] >= '2020-01-01']
    m_r = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                  daily_seasonality=False, seasonality_mode='multiplicative',
                  changepoint_prior_scale=0.05)
    promo_r_df = build_promo_regressors(fold_train_dates)
    promo_r_df = promo_r_df[promo_r_df['ds'] >= '2020-01-01']
    tdf_r = tdf_r.merge(promo_r_df, on='ds', how='left')
    for col in [c for c in tdf_r.columns if c.startswith('promo_')]:
        m_r.add_regressor(col)
    m_r.fit(tdf_r)
    vdf_r = pd.DataFrame({'ds': fold_val_dates}).merge(
        build_promo_regressors(fold_val_dates), on='ds', how='left')
    p_prophet_r = np.exp(m_r.predict(vdf_r)['yhat'].values)

    tdf_c = pd.DataFrame({'ds': fold_train_dates, 'y': np.log(y_tr_c)})
    tdf_c = tdf_c[tdf_c['ds'] >= '2020-01-01']
    m_c = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                  daily_seasonality=False, seasonality_mode='multiplicative',
                  changepoint_prior_scale=0.05)
    promo_c_df = build_promo_regressors(fold_train_dates)
    promo_c_df = promo_c_df[promo_c_df['ds'] >= '2020-01-01']
    tdf_c = tdf_c.merge(promo_c_df, on='ds', how='left')
    for col in [c for c in tdf_c.columns if c.startswith('promo_')]:
        m_c.add_regressor(col)
    m_c.fit(tdf_c)
    vdf_c = pd.DataFrame({'ds': fold_val_dates}).merge(
        build_promo_regressors(fold_val_dates), on='ds', how='left')
    p_prophet_c = np.exp(m_c.predict(vdf_c)['yhat'].values)

    # LGB base. If NNLS was selected on Fold A, reuse those locked Fold A
    # weights here instead of refitting NNLS on this validation fold.
    if lgb_blend_mode == 'nnls':
        A_r = np.column_stack([
            np.exp(train_lgb_two_stage(
                feat_tr, np.log(y_tr_r),
                get_sample_weights(fold_train_dates, scheme=s)
            ).predict(X_va)) for s in WEIGHT_SCHEMES
        ])
        A_c = np.column_stack([
            np.exp(train_lgb_two_stage(
                feat_tr, np.log(y_tr_c),
                get_sample_weights(fold_train_dates, scheme=s)
            ).predict(X_va)) for s in WEIGHT_SCHEMES
        ])
        p_lgb_r = A_r @ w_nnls_rev_norm
        p_lgb_c = A_c @ w_nnls_cog_norm
    else:
        lgb_r = train_lgb_two_stage(feat_tr, np.log(y_tr_r), w_tr)
        p_lgb_r = np.exp(lgb_r.predict(X_va))
        lgb_c = train_lgb_two_stage(feat_tr, np.log(y_tr_c), w_tr)
        p_lgb_c = np.exp(lgb_c.predict(X_va))

    # Q-Specialists (high_era weights + quarter boost)
    spec_r_va = np.zeros(n_va)
    spec_c_va = np.zeros(n_va)
    fold_train_dates_series = pd.Series(fold_train_dates)
    for tq in [1, 2, 3, 4]:
        tq_idx = np.where(Q_va == tq)[0]
        if len(tq_idx) == 0:
            continue
        w_r = get_specialist_weights(fold_train_dates_series, tq, w_tr)
        w_c = get_specialist_weights(fold_train_dates_series, tq, w_tr)
        lgb_sq_r = train_lgb_two_stage(feat_tr, np.log(y_tr_r), w_r)
        lgb_sq_c = train_lgb_two_stage(feat_tr, np.log(y_tr_c), w_c)
        spec_r_va[tq_idx] = np.exp(lgb_sq_r.predict(X_va[tq_idx]))
        spec_c_va[tq_idx] = np.exp(lgb_sq_c.predict(X_va[tq_idx]))

    # Layer 1: per-quarter blend
    lgb_blend_r = apply_quarter_blend(p_lgb_r, spec_r_va, alpha_Q, Q_va)
    lgb_blend_c = apply_quarter_blend(p_lgb_c, spec_c_va, alpha_Q, Q_va)

    # Layer 2: cross-family
    raw_r = 0.10 * p_prophet_r + 0.10 * p_ridge_r + 0.80 * lgb_blend_r
    raw_c = 0.10 * p_prophet_c + 0.10 * p_ridge_c + 0.80 * lgb_blend_c

    # Layer 3: calibration
    pred_r = cr * raw_r
    pred_c = cc * raw_c

    mae_r = np.mean(np.abs(pred_r - y_va_r))
    mae_c = np.mean(np.abs(pred_c - y_va_c))
    rmse_r = np.sqrt(np.mean((pred_r - y_va_r)**2))
    rmse_c = np.sqrt(np.mean((pred_c - y_va_c)**2))
    sse_r = np.sum((pred_r - y_va_r)**2)
    sst_r = np.sum((y_va_r - y_va_r.mean())**2)
    sse_c = np.sum((pred_c - y_va_c)**2)
    sst_c = np.sum((y_va_c - y_va_c.mean())**2)
    r2_r = 1 - sse_r / sst_r
    r2_c = 1 - sse_c / sst_c
    rmse_total = np.sqrt(rmse_r**2 + rmse_c**2)
    r2_overall = 1 - (sse_r + sse_c) / (sst_r + sst_c)
    return {
        'MAE_Rev': mae_r, 'MAE_COG': mae_c, 'MAE_Total': mae_r + mae_c,
        'RMSE_Rev': rmse_r, 'RMSE_COG': rmse_c, 'RMSE_Total': rmse_total,
        'R2_Rev': r2_r, 'R2_COG': r2_c, 'R2_Overall': r2_overall,
    }

print(f"\n  Using alpha_Q = {best_alpha_Q}")
print(f"  Using CR = {CR}, CC = {CC}")
print(f"  LGB blend mode: {LGB_BLEND_MODE}")
print(f"\n  Fold A (primary — used for tuning):")
result_a = compute_extended_ensemble_cv(cv_folds['A'], best_alpha_Q, CR, CC, LGB_BLEND_MODE)
print(f"    MAE:  Rev={result_a['MAE_Rev']:,.0f}, COGS={result_a['MAE_COG']:,.0f}, Total={result_a['MAE_Total']:,.0f}")
print(f"    RMSE: Rev={result_a['RMSE_Rev']:,.0f}, COGS={result_a['RMSE_COG']:,.0f}")
print(f"    R2:   Rev={result_a['R2_Rev']:.4f}, COGS={result_a['R2_COG']:.4f}")

print(f"\n  Fold B (stability check):")
result_b = compute_extended_ensemble_cv(cv_folds['B'], best_alpha_Q, CR, CC, LGB_BLEND_MODE)
print(f"    MAE:  Rev={result_b['MAE_Rev']:,.0f}, COGS={result_b['MAE_COG']:,.0f}, Total={result_b['MAE_Total']:,.0f}")
print(f"    RMSE: Rev={result_b['RMSE_Rev']:,.0f}, COGS={result_b['RMSE_COG']:,.0f}")
print(f"    R2:   Rev={result_b['R2_Rev']:.4f}, COGS={result_b['R2_COG']:.4f}")

print(f"\n  Fold C (horizon simulation):")
result_c = compute_extended_ensemble_cv(cv_folds['C'], best_alpha_Q, CR, CC, LGB_BLEND_MODE)
print(f"    MAE:  Rev={result_c['MAE_Rev']:,.0f}, COGS={result_c['MAE_COG']:,.0f}, Total={result_c['MAE_Total']:,.0f}")
print(f"    RMSE: Rev={result_c['RMSE_Rev']:,.0f}, COGS={result_c['RMSE_COG']:,.0f}")
print(f"    R2:   Rev={result_c['R2_Rev']:.4f}, COGS={result_c['R2_COG']:.4f}")

# ============================================================
# STEP 11: POST-PROCESSING SANITY CHECK
# ============================================================
print("\n" + "=" * 60)
print("STEP 11: Post-Processing Sanity Check")
print("=" * 60)

margin = final_cog / final_rev
print(f"Margin ratio (COGS/Revenue) statistics:")
print(f"  Mean: {margin.mean():.4f}, Median: {np.median(margin):.4f}")
print(f"  Min: {margin.min():.4f}, Max: {margin.max():.4f}")
flagged = (margin < 0.70) | (margin > 1.15)
print(f"  Days with margin < 0.70 or > 1.15: {flagged.sum()} / {len(margin)}")

print(f"\nMargin by quarter:")
for q in [1, 2, 3, 4]:
    m_q = margin[Q_test == q]
    print(f"  Q{q}: mean={m_q.mean():.4f}, median={np.median(m_q):.4f}")

# ============================================================
# STEP 12: GENERATE SUBMISSION
# ============================================================
print("\n" + "=" * 60)
print("STEP 12: Generate Submission")
print("=" * 60)

submission = pd.DataFrame({
    'Date': pd.Series(test_dates.values).dt.strftime('%Y-%m-%d'),
    'Revenue': final_rev,
    'COGS': final_cog,
})
submission.to_csv(OUTPUT_DIR + 'submission.csv', index=False)

import json
margin_by_quarter = {}
for q in [1, 2, 3, 4]:
    m_q = margin[Q_test == q]
    margin_by_quarter[f'Q{q}'] = {
        'mean': float(m_q.mean()),
        'median': float(np.median(m_q)),
    }

run_summary = {
    'public_mae_guardrail': 883131.92017,
    'feature_count': int(len(feature_cols)),
    'selected_lgb_objective': SELECTED_LGB_LABEL,
    'lgb_blend_mode': LGB_BLEND_MODE,
    'weight_schemes': WEIGHT_SCHEMES,
    'nnls_revenue_weights': [float(x) for x in w_nnls_rev_norm],
    'nnls_cogs_weights': [float(x) for x in w_nnls_cog_norm],
    'alpha_Q': [float(x) for x in best_alpha_Q],
    'CR': float(CR),
    'CC': float(CC),
    'objective_search': [
        {
            'label': r['label'],
            'score': float(r['score']),
            'MAE_Total': float(r['MAE']),
            'RMSE_Total': float(r['RMSE']),
            'R2_Overall': float(r['R2']),
        }
        for r in objective_results
    ],
    'cv_metrics': {
        'A': {k: float(v) for k, v in result_a.items()},
        'B': {k: float(v) for k, v in result_b.items()},
        'C': {k: float(v) for k, v in result_c.items()},
    },
    'margin': {
        'mean': float(margin.mean()),
        'median': float(np.median(margin)),
        'min': float(margin.min()),
        'max': float(margin.max()),
        'flagged_outside_0.70_1.15': int(flagged.sum()),
        'quarters': margin_by_quarter,
    },
    'submission': {
        'rows': int(len(submission)),
        'date_min': str(submission['Date'].min()),
        'date_max': str(submission['Date'].max()),
        'total_revenue': float(final_rev.sum()),
        'total_cogs': float(final_cog.sum()),
        'avg_daily_revenue': float(final_rev.mean()),
        'avg_daily_cogs': float(final_cog.mean()),
    },
}
with open(OUTPUT_DIR + 'run_summary.json', 'w') as f:
    json.dump(run_summary, f, indent=2)

print(f"Submission saved: {OUTPUT_DIR}submission.csv")
print(f"Run summary saved: {OUTPUT_DIR}run_summary.json")
print(f"Shape: {submission.shape}")
print(f"\nFirst 10 rows:")
print(submission.head(10).to_string(index=False))
print(f"\nLast 5 rows:")
print(submission.tail(5).to_string(index=False))

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("FINAL ENSEMBLE CONFIGURATION")
print("=" * 60)
print(f"Feature columns: {len(feature_cols)}")
print(f"\n[IX.1] Per-Quarter Blend Fractions:")
print(f"  alpha_Q = {ALPHA_Q}  (Q1, Q2, Q3, Q4)")
print(f"\n[IX.2] NNLS Ensemble Weights:")
print(f"  LGB weight schemes: {WEIGHT_SCHEMES}")
print(f"  LGB blend mode: {LGB_BLEND_MODE}")
print(f"  NNLS Revenue weights: {w_nnls_rev_norm.round(3).tolist()}")
print(f"  NNLS COGS weights:   {w_nnls_cog_norm.round(3).tolist()}")
print(f"\nSample weighting (high_era): 2014-2018=1.0, rest=0.01")
print(f"Models: Ridge, LightGBM Base (multi-scheme), Prophet, 4 Q-Specialists")
print(f"Layer 1: Per-quarter specialist blend (alpha_Q)")
print(f"Layer 2: Ridge=0.10, Prophet=0.10, LGB_blend=0.80")
print(f"Layer 3 CR (Revenue) = {CR}, CC (COGS) = {CC}")
print(f"Total Revenue predicted: {final_rev.sum():,.0f}")
print(f"Total COGS predicted: {final_cog.sum():,.0f}")
print(f"Avg daily Revenue: {final_rev.mean():,.0f}")
print(f"Avg daily COGS: {final_cog.mean():,.0f}")
print(f"\nDone!")

# ============================================================
# STEP 13: SHAP EXPLAINABILITY
# ============================================================
print("\n" + "=" * 60)
print("STEP 13: SHAP Explainability")
print("=" * 60)
import shap
import matplotlib.pyplot as plt

w_high_era = get_sample_weights(sales['Date'], scheme='high_era')
lgb_for_shap_r = train_lgb_two_stage(feat_train_lgb, y_rev_log_all, w_high_era)
lgb_for_shap_c = train_lgb_two_stage(feat_train_lgb, y_cog_log_all, w_high_era)

X_train_np = feat_train[feature_cols].values
n_sample = min(500, len(X_train_np))
idx_sample = np.random.RandomState(42).choice(len(X_train_np), n_sample, replace=False)
X_sample = X_train_np[idx_sample]

# LightGBM SHAP
explainer_r = shap.TreeExplainer(lgb_for_shap_r)
explainer_c = shap.TreeExplainer(lgb_for_shap_c)
print(f"Computing SHAP for {n_sample} sampled training points...")
shap_values_r = explainer_r.shap_values(X_sample)
shap_values_c = explainer_c.shap_values(X_sample)

np.savez(CACHE_DIR + 'shap_values.npz',
         shap_r=shap_values_r, shap_c=shap_values_c,
         X_sample=X_sample, idx_sample=idx_sample)
print("SHAP values cached.")

# Summary plots
fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(shap_values_r, X_sample, feature_names=feature_cols,
                   show=False, max_display=15)
plt.title("SHAP Summary — Revenue (LightGBM, Huber)", fontsize=12)
plt.tight_layout()
plt.savefig(OUTPUT_DIR + 'shap_summary_revenue.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: shap_summary_revenue.png")

fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(shap_values_c, X_sample, feature_names=feature_cols,
                   show=False, max_display=15)
plt.title("SHAP Summary — COGS (LightGBM, Huber)", fontsize=12)
plt.tight_layout()
plt.savefig(OUTPUT_DIR + 'shap_summary_cogs.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: shap_summary_cogs.png")

# Ridge SHAP
ridge_r_m, ridge_r_s = train_ridge(X_train_np, y_rev_log_all)
ridge_c_m, ridge_c_s = train_ridge(X_train_np, y_cog_log_all)
ridge_explainer_r = shap.LinearExplainer(ridge_r_m, X_train_np[idx_sample])
ridge_shap_r = ridge_explainer_r.shap_values(X_sample)
ridge_explainer_c = shap.LinearExplainer(ridge_c_m, X_train_np[idx_sample])
ridge_shap_c = ridge_explainer_c.shap_values(X_sample)

fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(ridge_shap_r, X_sample, feature_names=feature_cols,
                  show=False, max_display=15)
plt.title("SHAP Summary — Revenue (Ridge)", fontsize=12)
plt.tight_layout()
plt.savefig(OUTPUT_DIR + 'shap_summary_revenue_ridge.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: shap_summary_revenue_ridge.png")

# Dependence plots (top 6 features by mean |SHAP|)
mean_abs_shap_r = np.abs(shap_values_r).mean(axis=0)
top_indices = np.argsort(mean_abs_shap_r)[-6:][::-1]
for idx in top_indices:
    feat_name = feature_cols[idx]
    safe_name = feat_name.replace('/', '_').replace(' ', '_')

    fig, ax = plt.subplots(figsize=(8, 5))
    shap.dependence_plot(idx, shap_values_r, X_sample,
                        feature_names=feature_cols,
                        interaction_index='auto', show=False, ax=ax)
    ax.set_title(f"SHAP Dependence — {feat_name} (Revenue)", fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}shap_dependence_rev_{safe_name}.png", dpi=150, bbox_inches='tight')
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    shap.dependence_plot(idx, shap_values_c, X_sample,
                        feature_names=feature_cols,
                        interaction_index='auto', show=False, ax=ax)
    ax.set_title(f"SHAP Dependence — {feat_name} (COGS)", fontsize=11)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}shap_dependence_cogs_{safe_name}.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: shap_dependence_rev_{safe_name}.png, shap_dependence_cogs_{safe_name}.png")

# Bar plots
fig, ax = plt.subplots(figsize=(10, 6))
shap.bar_plot(shap_values_r.mean(axis=0), feature_names=feature_cols,
              max_display=15, show=False)
plt.title("Mean |SHAP| — Revenue (LightGBM)", fontsize=12)
plt.tight_layout()
plt.savefig(OUTPUT_DIR + 'shap_bar_revenue.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: shap_bar_revenue.png")

fig, ax = plt.subplots(figsize=(10, 6))
shap.bar_plot(shap_values_c.mean(axis=0), feature_names=feature_cols,
              max_display=15, show=False)
plt.title("Mean |SHAP| — COGS (LightGBM)", fontsize=12)
plt.tight_layout()
plt.savefig(OUTPUT_DIR + 'shap_bar_cogs.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved: shap_bar_cogs.png")

# Top features table
feat_imp_r = pd.Series(mean_abs_shap_r, index=feature_cols).sort_values(ascending=False)
feat_imp_c = pd.Series(np.abs(shap_values_c).mean(axis=0), index=feature_cols).sort_values(ascending=False)
print("\nTop 10 — LGB Revenue:", feat_imp_r.head(10).to_dict())
print("Top 10 — LGB COGS:", feat_imp_c.head(10).to_dict())

print(f"\nSHAP complete. Plots saved to {OUTPUT_DIR}")
