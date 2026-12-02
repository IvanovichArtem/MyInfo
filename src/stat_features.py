import pandas as pd
import numpy as np


def make_stat_features(
    df: pd.DataFrame,
    sum_column: str,
    date_column: str,
    lags: tuple = (1, 2, 3, 7, 14, 21, 28, 30),
    windows: tuple = (7, 14, 21, 28, 30),
    min_coverage: int = 0.5,
):
    parsed_dates = pd.to_datetime(df[date_column], format="mixed")
    parsed_dates = pd.DatetimeIndex(parsed_dates).tz_localize(None).normalize()

    if parsed_dates.hasnans or parsed_dates.has_duplicates:
        raise ValueError("Date column contains NaN or duplicate values.")
    indexed = (
        df.assign(**{date_column: parsed_dates}).set_index(date_column).sort_index()
    )
    calendar = (
        pd.date_range(
            start=indexed.index.min(),
            end=indexed.index.max(),
            freq="D",
            name=date_column,
        )
        if len(indexed)
        else indexed.index
    )
    balance = (
        pd.to_numeric(indexed[sum_column], errors="coerce")
        .astype(float)
        .replace([np.inf, -np.inf], np.nan)
        .reindex(calendar)
    )

    past = balance.shift(1)
    past_change = past.diff()

    features: dict[str, pd.Series] = {}

    for lag in lags:
        delayed = balance.shift(lag)
        features[f"stat_lag_{lag}"] = delayed

        if lag > 1:
            delta = past - delayed
            features[f"stat_delta_lag1_vs_lag{lag}d"] = delta
            features[f"stat_rel_delta_lag1_vs_lag{lag}d"] = _safe_ratio(delta, past)

    date_series = pd.Series(calendar, index=calendar)
    last_observed = date_series.where(balance.notna()).shift(1).ffill()
    features["stat_days_since_last_observed"] = (date_series - last_observed).dt.days
    
    for days in windows:
        min_periods = max(1, int(np.ceil(days * min_coverage)))

        rolling_vals = past.rolling(days, min_periods=min_periods)
        rolling_chg = past_change.rolling(days, min_periods=min_periods)

        mean = rolling_vals.mean()
        std = rolling_vals.std()
        low = rolling_vals.min()
        high = rolling_vals.max()
        q25 = rolling_vals.quantile(0.25)
        q75 = rolling_vals.quantile(0.75)
        q5 = rolling_vals.quantile(0.05)
        q95 = rolling_vals.quantile(0.95)
        count = past.notna().rolling(days, min_periods=min_periods).sum()

        stats = {
            "count": count,
            "coverage": count / days,
            "mean": mean,
            "std": std,
            "median": rolling_vals.median(),
            "low": low,
            "high": high,
            "range": high - low,
            "q10": rolling_vals.quantile(0.1),
            "q25": q25,
            "q75": q75,
            "q5": q5,
            "q95": q95,
            "q90": rolling_vals.quantile(0.9),
            "iqr": q75 - q25,
            "skew": rolling_vals.skew(),
            "slope": rolling_vals.apply(_slope_per_day, raw=True),
            "lag1_minus_mean": past- mean,
            "lag1_zscore": _safe_ratio(past - mean, std),
            "change_mean": rolling_chg.mean(),
            "change_std": rolling_chg.std(),
            "change_abs_mean": past_change.abs().rolling(days, min_periods=min_periods).mean(),
            "change_up_share": _upshare(past_change, days, min_periods)
        }

        for name, values in stats.items():
            features[f"stat_{name}_{days}d"] = values

    for span in (7, 28, 90):
        ew = past.ewm(span=span, adjust=False, min_periods=2, ignore_na=False)
        features[f"stat_ewm_mean_{span}d"] = ew.mean()
        features[f"stat_ewm_std_{span}d"] = ew.std()

    for weeks in (4, 8):
        shifted = pd.concat([balance.shift(7 * i) for i in range(1, weeks + 1)], axis=1)
        count = shifted.notna().sum(axis=1)
        min_weeks = max(1, int(np.ceil(weeks * min_coverage)))
        enough = count.ge(min_weeks)

        prefix = f"stat_same_weekday_{weeks}w"
        features[f"{prefix}_count"] = count
        features[f"{prefix}_mean"] = shifted.mean(axis=1).where(enough)
        features[f"{prefix}_std"] = shifted.std(axis=1).where(enough)
        features[f"{prefix}_median"] = shifted.median(axis=1).where(enough)
    stat_df = pd.DataFrame(features, index=calendar).replace([np.inf, -np.inf], np.nan)

    return indexed.join(stat_df.reindex(indexed.index)).reset_index()


# Helpers

def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Compute the ratio of two series, returning NaN where the denominator is zero."""
    return numerator.div(denominator.abs().where(denominator.ne(0)))

def _slope_per_day(values: np.ndarray) -> float:
    valid = np.isfinite(values)
    if valid.sum() < 2:
        return np.nan
    x = np.flatnonzero(valid)
    x = x - x.mean()
    y = values[valid]
    return float(x @ (y - y.mean()) / (x @ x))

def _upshare(changes, days, min_periods):
    is_up = changes.gt(0).where(changes.notna())
    return is_up.rolling(days, min_periods=min_periods).mean()
