"""Feature engineering utilities for Datathon 2026."""

import pandas as pd
import numpy as np


def add_calendar_features(df, date_col="Date"):
    """Add calendar-based features from a date column."""
    df = df.copy()
    dt = pd.to_datetime(df[date_col])
    df["day_of_week"] = dt.dt.dayofweek
    df["day_of_month"] = dt.dt.day
    df["week_of_year"] = dt.dt.isocalendar().week.astype(int)
    df["month"] = dt.dt.month
    df["quarter"] = dt.dt.quarter
    df["year"] = dt.dt.year
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_month_start"] = dt.dt.is_month_start.astype(int)
    df["is_month_end"] = dt.dt.is_month_end.astype(int)
    return df


def add_lag_features(df, target_col, lags):
    """Add lag features for a target column."""
    df = df.copy()
    for lag in lags:
        df[f"lag_{lag}"] = df[target_col].shift(lag)
    return df


def add_rolling_features(df, target_col, windows):
    """Add rolling mean/std for a target column."""
    df = df.copy()
    for w in windows:
        df[f"rolling_mean_{w}"] = df[target_col].shift(1).rolling(window=w, min_periods=1).mean()
        df[f"rolling_std_{w}"] = df[target_col].shift(1).rolling(window=w, min_periods=1).std()
    return df


def add_trend_features(df, start_date, date_col="Date", target_col="Revenue"):
    """Add trend index and YoY diff."""
    df = df.copy()
    dt = pd.to_datetime(df[date_col])
    start = pd.to_datetime(start_date)
    df["days_since_start"] = (dt - start).dt.days
    if target_col in df.columns:
        df["yoy_diff"] = df[target_col].shift(365) - df[target_col].shift(730)
    return df


def add_inventory_features(df, inventory_df, date_col="Date"):
    """Add shifted previous-month inventory features to daily data."""
    df = df.copy()
    inv = inventory_df.copy()
    inv["snapshot_date"] = pd.to_datetime(inv["snapshot_date"])
    inv["feature_date"] = (
        inv["snapshot_date"] + pd.offsets.MonthEnd(1) + pd.offsets.MonthBegin(0)
    ).dt.to_period("M").dt.to_timestamp(how="start")

    inv_monthly = (
        inv.groupby("feature_date")[["fill_rate", "stockout_flag",
                                     "sell_through_rate", "stockout_days",
                                     "overstock_flag", "reorder_flag"]]
        .mean()
        .reset_index()
        .rename(columns={
            "feature_date": date_col,
            "fill_rate": "prev_month_fill_rate",
            "stockout_flag": "prev_month_stockout_flag",
            "sell_through_rate": "prev_month_sell_through_rate",
            "stockout_days": "prev_month_stockout_days",
            "overstock_flag": "prev_month_overstock_flag",
            "reorder_flag": "prev_month_reorder_flag",
        })
    )
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.merge(inv_monthly, on=date_col, how="left")
    return df


def add_fourier_features(df, date_col="Date", annual_period=365.25, weekly_period=7):
    """Add Fourier terms for annual and weekly seasonality."""
    df = df.copy()
    dt = pd.to_datetime(df[date_col])
    t = (dt - pd.Timestamp("2012-07-04")).dt.days

    for k in range(1, 6):
        df[f"sin_annual_{k}"] = np.sin(2 * np.pi * k * t / annual_period)
        df[f"cos_annual_{k}"] = np.cos(2 * np.pi * k * t / annual_period)

    for k in range(1, 3):
        df[f"sin_weekly_{k}"] = np.sin(2 * np.pi * k * t / weekly_period)
        df[f"cos_weekly_{k}"] = np.cos(2 * np.pi * k * t / weekly_period)

    return df


def add_yoy_growth(df, target_col, date_col="Date"):
    """Add year-over-year growth rate."""
    df = df.copy()
    df["yoy_growth"] = df[target_col].pct_change(periods=365).replace([np.inf, -np.inf], np.nan)
    df["yoy_growth_7d_avg"] = (
        df[target_col].pct_change(periods=365)
        .rolling(7, min_periods=1)
        .mean()
        .replace([np.inf, -np.inf], np.nan)
    )
    return df


def add_vietnamese_holidays(df, date_col="Date"):
    """Add holiday flags for major Vietnamese holidays (approximate dates)."""
    df = df.copy()
    dt = pd.to_datetime(df[date_col])
    month_day = dt.dt.strftime("%m-%d")

    holidays = {
        "tet_holiday": ["01-01", "01-02", "01-03", "01-04", "01-05", "01-06", "01-07",
                        "01-08", "01-09", "01-10"],
        "independence_day": ["09-02"],
        "kings_holiday": ["02-10", "03-10", "04-10"],
        "may_day": ["05-01"],
        "new_year_eve": ["12-31"],
    }
    for name, dates in holidays.items():
        df[name] = month_day.isin(dates).astype(int)

    df["is_holiday"] = (df[list(holidays.keys())].max(axis=1) > 0).astype(int)
    return df


def add_promo_features(df, promo_df, date_col="Date"):
    """Add promo intensity signal from promotions table (monthly aggregated)."""
    df = df.copy()
    promo = promo_df.copy()
    promo["start_date"] = pd.to_datetime(promo["start_date"])
    promo["end_date"] = pd.to_datetime(promo["end_date"])
    promo["promo_month"] = promo["start_date"].dt.to_period("M").dt.to_timestamp()

    promo_monthly = (
        promo.groupby("promo_month")
        .size()
        .reset_index(name="promo_count")
        .rename(columns={"promo_month": date_col})
    )
    promo_monthly[date_col] = pd.to_datetime(promo_monthly[date_col])

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.merge(promo_monthly, on=date_col, how="left")
    df["promo_count"] = df["promo_count"].fillna(0)
    return df


def build_feature_matrix(sales_df, inventory_df=None, promo_df=None,
                        target_col="Revenue", date_col="Date"):
    """Build the full feature matrix for training or inference.

    Args:
        sales_df: DataFrame with at least Date, Revenue, COGS columns.
        inventory_df: Optional inventory DataFrame for shifted inventory features.
        promo_df: Optional promotions DataFrame for promo signals.
        target_col: Target column name.
        date_col: Date column name.

    Returns:
        DataFrame with all features added.
    """
    df = sales_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)

    df = add_calendar_features(df, date_col)
    df = add_lag_features(df, target_col, lags=[1, 7, 14, 28, 56, 365])
    df = add_rolling_features(df, target_col, windows=[7, 28, 90])
    df = add_trend_features(df, start_date="2012-07-04", date_col=date_col)
    df = add_fourier_features(df, date_col)
    df = add_yoy_growth(df, target_col, date_col)
    df = add_vietnamese_holidays(df, date_col)

    if inventory_df is not None:
        df = add_inventory_features(df, inventory_df, date_col)

    if promo_df is not None:
        df = add_promo_features(df, promo_df, date_col)

    return df
