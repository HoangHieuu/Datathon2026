"""Prediction utilities for Datathon 2026 — recursive forecasting and submission."""

import numpy as np
import pandas as pd
import lightgbm as lgb


def recursive_forecast(model, feature_df, date_col, target_col, lag_cols,
                      start_date, end_date, cat_cols=None):
    """Generate recursive multi-step forecasts for Revenue or COGS.

    Args:
        model: Trained model with predict() method.
        feature_df: Full historical DataFrame with features (used to seed lags).
        date_col: Name of the date column.
        target_col: Target column name (Revenue or COGS).
        lag_cols: List of lag column names.
        start_date: First date to forecast (str or Timestamp).
        end_date: Last date to forecast (str or Timestamp).
        cat_cols: List of categorical column names.

    Returns:
        DataFrame with columns [date_col, target_col].
    """
    import lightgbm as lgb

    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    history = feature_df.copy()
    history = history.sort_values(date_col).reset_index(drop=True)

    last_values = list(history[target_col].values)

    predictions = []
    for date in dates:
        row = _build_feature_row(date, history, date_col, target_col, lag_cols,
                                  last_values)

        model_type = type(model).__name__

        if model is None:
            # Seasonal naive: predict same day-of-year from 1 year ago
            preds_val = history[target_col].iloc[-365 + (len(predictions) % 365)] \
                if len(history) >= 365 else history[target_col].iloc[-1]
        elif model_type == 'SeasonalNaive':
            preds_val = history[target_col].iloc[-365] if len(history) >= 365 \
                else history[target_col].iloc[-1]
        elif model_type == 'CalendarRidge':
            preds_val = model.predict(row.fillna(0))[0]
        elif model_type == 'LGBMRegressor':
            feat_row = row.fillna(0)
            if cat_cols:
                for c in cat_cols:
                    if c in feat_row.columns:
                        feat_row[c] = feat_row[c].astype("category")
            preds_val = model.predict(feat_row)[0]
        else:
            preds_val = model.predict(row.fillna(0))[0]

        predictions.append({date_col: pd.Timestamp(date), target_col: float(preds_val)})
        last_values.append(float(preds_val))

    return pd.DataFrame(predictions)


def _build_feature_row(date, history, date_col, target_col, lag_cols, last_values):
    """Build a single feature row for a forecast date."""
    row = {}

    dt = pd.Timestamp(date)
    row["day_of_week"] = dt.dayofweek
    row["day_of_month"] = dt.day
    row["week_of_year"] = dt.isocalendar().week
    row["month"] = dt.month
    row["quarter"] = (dt.month - 1) // 3 + 1
    row["year"] = dt.year
    row["is_weekend"] = 1 if dt.dayofweek >= 5 else 0
    row["is_month_start"] = 1 if dt.is_month_start else 0
    row["is_month_end"] = 1 if dt.is_month_end else 0
    row["days_since_start"] = (dt - pd.Timestamp("2012-07-04")).days

    # Fourier
    t = (dt - pd.Timestamp("2012-07-04")).days
    annual_period = 365.25
    weekly_period = 7
    for k in range(1, 6):
        row[f"sin_annual_{k}"] = np.sin(2 * np.pi * k * t / annual_period)
        row[f"cos_annual_{k}"] = np.cos(2 * np.pi * k * t / annual_period)
    for k in range(1, 3):
        row[f"sin_weekly_{k}"] = np.sin(2 * np.pi * k * t / weekly_period)
        row[f"cos_weekly_{k}"] = np.cos(2 * np.pi * k * t / weekly_period)

    # Holiday flags
    month_day = dt.strftime("%m-%d")
    tet_dates = ["01-01", "01-02", "01-03", "01-04", "01-05", "01-06", "01-07",
                 "01-08", "01-09", "01-10"]
    row["tet_holiday"] = 1 if month_day in tet_dates else 0
    row["independence_day"] = 1 if month_day == "09-02" else 0
    row["kings_holiday"] = 1 if month_day in ["02-10", "03-10", "04-10"] else 0
    row["may_day"] = 1 if month_day == "05-01" else 0
    row["new_year_eve"] = 1 if month_day == "12-31" else 0
    row["is_holiday"] = row["tet_holiday"] or row["independence_day"] or \
                        row["kings_holiday"] or row["may_day"] or row["new_year_eve"]

    # Lag features from history/predictions
    for col in lag_cols:
        if col.startswith("lag_"):
            lag_num = int(col.split("_")[1])
            idx = len(last_values) - lag_num
            row[col] = last_values[idx] if idx >= 0 else np.nan

    # Rolling features
    recent = last_values[-90:] if len(last_values) >= 90 else last_values
    recent = [v for v in recent if not np.isnan(v)] if recent else [0]
    for w in [7, 28, 90]:
        lookback = last_values[-w:] if len(last_values) >= w else last_values
        lookback = [v for v in lookback if not np.isnan(v)]
        row[f"rolling_mean_{w}"] = np.mean(lookback) if lookback else np.nan
        row[f"rolling_std_{w}"] = np.std(lookback) if len(lookback) > 1 else 0

    # YoY growth
    if len(last_values) >= 730:
        val_365 = last_values[-365]
        val_730 = last_values[-730]
        if val_730 and val_730 != 0:
            row["yoy_growth"] = (val_365 - val_730) / val_730
        else:
            row["yoy_growth"] = np.nan
    else:
        row["yoy_growth"] = np.nan

    row["yoy_growth_7d_avg"] = row["yoy_growth"]

    return pd.DataFrame([row])


def build_submission(revenue_df, cogs_df, sample_sub_df, date_col="Date"):
    """Build submission DataFrame matching sample_submission.csv schema.

    Args:
        revenue_df: DataFrame with date_col and Revenue column.
        cogs_df: DataFrame with date_col and COGS column.
        sample_sub_df: Reference schema from sample_submission.csv.
        date_col: Date column name.

    Returns:
        Submission DataFrame ready to save.
    """
    sub = sample_sub_df[[date_col]].copy()
    sub = sub.merge(revenue_df, on=date_col, how="left")
    sub = sub.merge(cogs_df, on=date_col, how="left")
    sub = clip_predictions(sub, "Revenue")
    sub = clip_predictions(sub, "COGS")
    return sub


def clip_predictions(df, col, lower=0):
    """Clip predictions to be non-negative."""
    df = df.copy()
    df[col] = df[col].clip(lower=lower)
    return df
