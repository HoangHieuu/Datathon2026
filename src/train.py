"""Model training utilities for Datathon 2026 — baselines, CV, and LightGBM."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate(y_true, y_pred):
    """Compute MAE, RMSE, and R2."""
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "r2": r2_score(y_true, y_pred),
    }


# -------------------------------------------------------------------
# Baseline Models
# -------------------------------------------------------------------

class NaiveBaseline:
    """Last known value carried forward."""

    def fit(self, X, y):
        self.last_value = float(y.iloc[-1])
        return self

    def predict(self, X):
        return np.full(len(X), self.last_value)


class SeasonalNaive:
    """Same day-of-year from 1 year ago (lag_365)."""

    def fit(self, X, y):
        self.y = y.values
        self.dates = X["Date"].values if "Date" in X.columns else None
        return self

    def predict(self, X):
        n = len(X)
        preds = np.full(n, np.nan)
        for i in range(n):
            preds[i] = self.y[i] if i < len(self.y) else np.nan
        return preds


class WeekdayAverage:
    """Average Revenue by day_of_week from the last 8 weeks of training data."""

    def fit(self, X, y):
        train_df = X.copy()
        train_df["y"] = y.values
        last_8w = train_df.tail(56)
        self.weekday_avg = last_8w.groupby("day_of_week")["y"].mean().to_dict()
        self.overall_avg = last_8w["y"].mean()
        return self

    def predict(self, X):
        return X["day_of_week"].map(self.weekday_avg).fillna(self.overall_avg).values


class CalendarRidge:
    """Ridge regression on calendar + Fourier features only."""

    def fit(self, X, y):
        feat_cols = [c for c in X.columns
                     if c not in ["Date", "Revenue", "COGS"] and not c.startswith("lag_")
                     and not c.startswith("rolling_")]
        self.feat_cols = feat_cols
        self.model = Ridge(alpha=1.0, random_state=42)
        X_feat = X[feat_cols].fillna(0)
        self.model.fit(X_feat, y)
        return self

    def predict(self, X):
        X_feat = X[self.feat_cols].fillna(0)
        return self.model.predict(X_feat)


# -------------------------------------------------------------------
# Time-Based Cross-Validation
# -------------------------------------------------------------------

def get_time_cv_folds(df, date_col, target_col, fold_defs):
    """Yield train/val splits for expanding-window CV.

    Args:
        df: Full sorted DataFrame with date_col and target_col.
        date_col: Name of date column.
        target_col: Name of target column.
        fold_defs: List of (train_end, val_start, val_end) date strings.

    Yields:
        (X_train, y_train, X_val, y_val, val_dates) tuples.
    """
    for train_end, val_start, val_end in fold_defs:
        train_mask = df[date_col] <= train_end
        val_mask = (df[date_col] >= val_start) & (df[date_col] <= val_end)

        drop_cols = [date_col, target_col]
        X_train = df.loc[train_mask].drop(columns=[c for c in drop_cols if c in df.columns])
        y_train = df.loc[train_mask, target_col]
        X_val = df.loc[val_mask].drop(columns=[c for c in drop_cols if c in df.columns])
        y_val = df.loc[val_mask, target_col]
        val_dates = df.loc[val_mask, date_col]

        yield X_train, y_train, X_val, y_val, val_dates


def recursive_cv(model_class, model_params, df, date_col, target_col, fold_defs,
                lag_cols, cat_cols=None):
    """Run expanding-window CV with recursive (autoregressive) evaluation.

    Args:
        model_class: Untrained model class (e.g. SeasonalNaive, or None for baselines).
        model_params: Dict of init kwargs for model_class (empty dict if None).
        df: Full sorted DataFrame.
        date_col: Date column name.
        target_col: Target column name.
        fold_defs: List of (train_end, val_start, val_end) date strings.
        lag_cols: List of lag column names to update during recursion.
        cat_cols: Optional list of categorical columns for LightGBM.

    Returns:
        List of result dicts per fold.
    """
    results = []
    for fold_idx, (X_train, y_train, X_val, y_val, val_dates) in enumerate(
            get_time_cv_folds(df, date_col, target_col, fold_defs)):

        train_end = str(val_dates.min() - pd.Timedelta(days=1)).split("T")[0]
        print(f"\n  Fold {fold_idx+1}: train <= {train_end}, val {val_dates.min().date()} -> {val_dates.max().date()}")

        # Fit model on training fold
        if model_class is None:
            model = None
        else:
            model = model_class(**model_params)

        if model is not None:
            model.fit(X_train, y_train)

        # Recursive prediction on validation fold
        preds = _recursive_predict(model, X_val.copy(), y_train.copy(),
                                    lag_cols, cat_cols)

        # Align lengths
        min_len = min(len(y_val), len(preds))
        y_true = y_val.iloc[:min_len].values
        y_pred = preds[:min_len]
        val_dates_aligned = val_dates.iloc[:min_len]

        metrics = evaluate(y_true, y_pred)
        metrics["fold"] = fold_idx + 1
        results.append(metrics)
        print(f"    MAE: {metrics['mae']:,.0f}  RMSE: {metrics['rmse']:,.0f}  R2: {metrics['r2']:.4f}")

    return results


def _recursive_predict(model, X_val, y_train, lag_cols, cat_cols):
    """Recursively predict each row, feeding predictions back as lag inputs."""
    import lightgbm as lgb

    preds = []
    extended_y = list(y_train.values)

    for i in range(len(X_val)):
        row = X_val.iloc[i:i+1].copy()

        # Update lag columns using previously predicted values
        if lag_cols:
            for col in lag_cols:
                if col in row.columns:
                    lag_num = int(col.split("_")[1])
                    lookback_idx = len(extended_y) - lag_num
                    row[col] = extended_y[lookback_idx] if lookback_idx >= 0 else np.nan

        if model is None:
            # Seasonal naive: predict same day-of-year from training year
            dow = row["day_of_week"].values[0]
            preds_val = y_train.iloc[-365 + (i % 365)].item() if len(y_train) >= 365 else y_train.iloc[-1].item()
            preds.append(preds_val)
        elif isinstance(model, SeasonalNaive):
            preds_val = model.predict(row)[0]
            preds.append(preds_val)
        elif isinstance(model, CalendarRidge):
            preds_val = model.predict(row)[0]
            preds.append(preds_val)
        elif isinstance(model, lgb.LGBMRegressor):
            feat_row = row.fillna(0)
            if cat_cols:
                for c in cat_cols:
                    if c in feat_row.columns:
                        feat_row[c] = feat_row[c].astype("category")
            preds_val = model.predict(feat_row)[0]
            preds.append(preds_val)
        elif isinstance(model, WeekdayAverage):
            preds_val = model.predict(row)[0]
            preds.append(preds_val)
        else:
            preds_val = model.predict(row)[0]
            preds.append(preds_val)

        extended_y.append(preds_val)

    return np.array(preds)


# -------------------------------------------------------------------
# LightGBM Training
# -------------------------------------------------------------------

def train_lightgbm(X_train, y_train, X_val=None, y_val=None,
                   cat_cols=None, params=None):
    """Train a LightGBM regressor with optional validation set.

    Args:
        X_train, y_train: Training features and target.
        X_val, y_val: Optional validation set for early stopping.
        cat_cols: List of categorical column names.
        params: LightGBM hyperparameter dict.

    Returns:
        Trained LGBMRegressor model.
    """
    import lightgbm as lgb

    if params is None:
        params = {
            "objective": "regression",
            "metric": "mae",
            "n_estimators": 2000,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "max_depth": 8,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "verbose": -1,
        }

    model = lgb.LGBMRegressor(**params)

    if X_val is not None and y_val is not None:
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
    else:
        model.fit(X_train, y_train)

    return model


def ensemble_predictions(predictions_list, weights=None):
    """Combine multiple model predictions into a weighted average.

    Args:
        predictions_list: List of 1-D arrays.
        weights: List of weights (default: equal).

    Returns:
        Weighted average array.
    """
    if weights is None:
        weights = [1.0 / len(predictions_list)] * len(predictions_list)
    weights = np.array(weights) / np.sum(weights)
    return sum(w * p for w, p in zip(weights, predictions_list))
