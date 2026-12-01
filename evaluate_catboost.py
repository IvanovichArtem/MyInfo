import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .stat_features import make_stat_features


def evaluate_catboost_30d(model, train, test, target_col="OST_VAL", *, update_row=None):
    """Recursive backtest of a fitted next-day level model on prepared daily rows.

    Project stat_* features are refreshed from available history. Other columns
    must be known at issue time. For custom lags/windows pass
    update_row(row, history, day), returning the updated one-row DataFrame.
    """
    if "REP_DT" in train.columns:
        train = train.set_index(pd.to_datetime(train["REP_DT"])).sort_index()
    if "REP_DT" in test.columns:
        test = test.set_index(pd.to_datetime(test["REP_DT"])).sort_index()
    if not isinstance(train.index, pd.DatetimeIndex) or not isinstance(test.index, pd.DatetimeIndex):
        raise ValueError("Нужны даты в REP_DT или DatetimeIndex.")
    if train.empty or test.empty or train.index.has_duplicates or test.index.has_duplicates:
        raise ValueError("Нужны непустые дневные ряды с уникальными датами.")
    history = train[target_col].sort_index().asfreq("D").copy()
    dates = pd.date_range(history.index[-1], periods=len(test) + 1, freq="D")[1:]
    if not test.index.equals(dates):
        raise ValueError("Для дневной рекурсии test должен идти сразу после train без пропуска дат.")

    names = model.feature_names_
    if target_col in names:
        raise ValueError("Ожидается однодневная модель уровня без текущего таргета во входах.")
    stats = [name for name in names if name.startswith("stat_")]
    forecast = pd.Series(index=dates, dtype=float)
    actual = test[target_col]
    for start in range(0, len(test), 30):
        block = dates[start:start + 30]
        for day in block:
            row = test.loc[[day], names].copy()
            if update_row is not None:
                row = update_row(row, history.copy(), day)
            elif stats:
                inputs = history.reindex(history.index.append(pd.DatetimeIndex([day])))
                frame = inputs.rename_axis("REP_DT").reset_index()
                fresh = make_stat_features(frame, target_col, "REP_DT")
                for name in stats:
                    row[name] = fresh[name].iat[-1]
            prediction = float(model.predict(row[names])[0])
            forecast.at[day] = prediction
            history.at[day] = prediction
        history.loc[block] = actual.loc[block]

    error = (actual - forecast).abs()
    mape = 100 * error.div(actual.abs().replace(0, np.nan)).mean()
    print(f"MAE = {error.mean():.2f}")
    print(f"MAPE = {mape:.2f}%" if pd.notna(mape) else "MAPE = н/д")
    _, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    actual.plot(ax=ax, label="Факт")
    forecast.plot(ax=ax, label="CatBoost", linestyle="--")
    ax.set(title="Прогноз блоками по 30 дней", xlabel="Дата", ylabel=target_col)
    ax.legend()
    plt.show()
