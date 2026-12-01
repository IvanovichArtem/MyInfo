import matplotlib.pyplot as plt
import pandas as pd


def evaluate_catboost_30d(model, train, valid, test, target_col="y_30"):
    """Evaluate a direct forecast of the balance one calendar month ahead.

    Rows are dated by forecast origin. Supply the actual training split and
    the validation/test splits with the same prepared features used for fit.
    """
    names = model.feature_names_
    if target_col in names:
        raise ValueError(f"{target_col} входит в признаки модели.")

    samples = {}
    for label, frame in (("train", train), ("valid", valid), ("test", test)):
        if "REP_DT" in frame:
            frame = frame.set_index(pd.to_datetime(frame["REP_DT"]), drop=False)
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.empty:
            raise ValueError(f"{label}: нужны даты в REP_DT или DatetimeIndex.")
        if frame.index.has_duplicates or frame.index.hasnans:
            raise ValueError(f"{label}: даты должны быть уникальными и заполненными.")
        target_dates = (pd.to_datetime(frame["target_date"]) if "target_date" in frame
                        else frame.index + pd.DateOffset(months=1))
        samples[label] = frame.assign(target_date=target_dates).sort_index()

    for left, right in (("train", "valid"), ("valid", "test")):
        earlier, later = samples[left], samples[right]
        if earlier.index.max() >= later.index.min():
            raise ValueError(f"Нарушена последовательность {left} и {right}.")
        latest_label_date = earlier.loc[earlier[target_col].notna(), "target_date"].max()
        if latest_label_date > later.index.min():
            print(f"Проверь границу {left}/{right}: часть меток {left} стала известна "
                  f"после первой даты прогноза {right}.")

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), layout="constrained")
    for label, ax in zip(("valid", "test"), axes):
        sample = samples[label]
        forecast = pd.Series(model.predict(sample[names]), index=sample.index)
        actual = sample[target_col]
        error = (actual - forecast).abs()
        mape = 100 * error.div(actual.abs().replace(0, float("nan"))).mean()
        pct = f"{mape:.2f}%" if pd.notna(mape) else "н/д"
        print(f"{label}: MAE = {error.mean():.2f}, MAPE = {pct}, дней с фактом = {actual.count()}")
        target_dates = sample["target_date"]
        ax.plot(target_dates, actual, label="Факт")
        ax.plot(target_dates, forecast, "--", label="CatBoost")
        ax.set(title=label, xlabel="Дата прогнозируемого остатка", ylabel=target_col)
        ax.legend()
    plt.show()
