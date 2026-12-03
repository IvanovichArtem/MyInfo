
    
  
import numpy as np
import pandas as pd

import bel_ump_model as ump
from contextlib import redirect_stdout
from io import StringIO


def backtest_365(df, segment="fl_byn", *, bw=None, percentile=None):
    data = df.loc[:, ["date", "amount"]].copy()
    data["date"] = pd.to_datetime(data["date"], errors="raise").dt.normalize()
    data["amount"] = pd.to_numeric(data["amount"], errors="raise")
    data = data.sort_values("date").reset_index(drop=True)
    dates = pd.DatetimeIndex(data["date"])
    if data.empty or dates.hasnans or not np.isfinite(data["amount"]).all():
        raise ValueError("Нужен непустой ряд с конечными остатками и датами.")
    if not dates.equals(pd.date_range(dates[0], dates[-1], freq="D")):
        raise ValueError("Нужен один остаток на каждый календарный день без пропусков.")

    horizons = ump.DEFAULT_TIME
    buckets = ump.DEFAULT_BUCKETS
    schedule = {}
    last_day = len(data) - 1
    for i, horizon in enumerate(horizons):
        for step in range(1, 12 // (i + 1) + 1):
            origin = last_day - step * horizon
            schedule.setdefault(origin, []).append(i)
    first_origin = min(schedule)
    if first_origin < 364 + max(horizons[:-1]):
        raise ValueError("Недостаточно истории до первой калибровки для всех горизонтов.")

    default_bw, default_percentile = ump.get_bst_params(segment)
    bw = default_bw if bw is None else bw
    percentile = default_percentile if percentile is None else percentile
    calibration_date = dates[first_origin]
    amounts = data["amount"].to_numpy(dtype=float)
    records = []
    for origin in sorted(schedule):
        report_dt = dates[origin]
        with redirect_stdout(StringIO()):
            forecast = ump.build_model_gap(
                df=data.iloc[:origin + 1],
                calibration_date=calibration_date,
                report_dt=report_dt,
                bw=bw,
                percentile=percentile,
            )
        for i in schedule[origin]:
            bucket, horizon = buckets[i], horizons[i]
            end = origin + horizon
            previous_end = origin + (horizons[i - 1] if i else 0)
            previous_min = amounts[origin:previous_end + 1].min()
            actual_gap = amounts[origin:end + 1].min() - previous_min
            pred_gap = forecast.at[report_dt, bucket]
            records.append((report_dt, dates[end], bucket, horizon, actual_gap, pred_gap))

    details = pd.DataFrame(records, columns=[
        "origin_date", "target_date", "bucket", "horizon_days", "actual_gap", "pred_gap"
    ])
    details["abs_error"] = (details["pred_gap"] - details["actual_gap"]).abs()
    denominator = details["actual_gap"].abs().replace(0, np.nan)
    details["ape_pct"] = 100 * details["abs_error"] / denominator
    metrics = (
        details.groupby(["horizon_days", "bucket"], as_index=False)
        .agg(n=("abs_error", "size"), n_mape=("ape_pct", "count"),
             MAE=("abs_error", "mean"), MAPE_pct=("ape_pct", "mean"))
    )
    return metrics, details.sort_values(["target_date", "horizon_days"]).reset_index(drop=True)

