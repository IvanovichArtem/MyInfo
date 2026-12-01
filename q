import matplotlib.pyplot as plt
import pandas as pd


def evaluate_catboost_30d(model, train, test, target_col="OST_VAL"):
    """Evaluate daily rows with a REP_DT column or date index in 30-day blocks.

    Each block's feature values must be available at its forecast origin.
    train supplies plot history. test contains model features and actuals.
    """
    if "REP_DT" in train.columns:
        train = train.assign(REP_DT=pd.to_datetime(train["REP_DT"])).set_index("REP_DT", drop=False).sort_index()
    if "REP_DT" in test.columns:
        test = test.assign(REP_DT=pd.to_datetime(test["REP_DT"])).set_index("REP_DT", drop=False).sort_index()
    dates = test.index
    if not isinstance(dates, pd.DatetimeIndex) or test.empty:
        raise ValueError("Для test нужен непустой индекс дат.")
    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("Даты test должны идти по порядку и без повторов.")

    features = test.loc[:, model.feature_names_]
    actual = test[target_col]
    parts = []
    for _, block in features.resample("30D", origin="start"):
        if not block.empty:
            parts.append(pd.Series(model.predict(block), index=block.index))
    forecast = pd.concat(parts)
    error = (actual - forecast).abs()
    denominator = actual.abs().replace(0, float("nan"))
    print(f"MAE = {error.mean():.2f}")
    mape = 100 * error.div(denominator).mean()
    print(f"MAPE = {mape:.2f}%" if pd.notna(mape) else "MAPE = н/д")

    _, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    past = train[target_col].tail(30)
    ax.plot(past.index, past, color="0.6", label="Train")
    ax.plot(actual.index, actual, label="Факт")
    ax.plot(forecast.index, forecast, "--", label="CatBoost")
    ax.set(title="Прогноз блоками по 30 дней", xlabel="Дата", ylabel=target_col)
    ax.legend()
    plt.show()
