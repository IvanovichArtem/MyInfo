import matplotlib.pyplot as plt
import pandas as pd
import torch


def evaluate_pytorch_30d(model, train, test, target_col="OST_VAL", *, feature_cols=None):
    """Evaluate daily rows with a REP_DT column or date index in 30-day blocks.

    Each block's feature values must be available at its forecast origin.
    train supplies plot history. test contains model features and actuals.
    The model takes a numeric [days, features] tensor and returns one level per day.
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

    if feature_cols is None:
        feature_cols = test.columns.drop([target_col, "REP_DT"], errors="ignore")
    if target_col in feature_cols:
        raise ValueError("Целевая колонка попала во входные признаки.")
    features = test.loc[:, feature_cols]
    actual = test[target_col]
    parts = []
    reference = next(model.parameters(), None)
    if reference is None:
        reference = next(model.buffers(), torch.empty(0))
    dtype = reference.dtype if reference.is_floating_point() else torch.float32
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for _, block in features.resample("30D", origin="start"):
                if block.empty:
                    continue
                inputs = torch.tensor(block.to_numpy(dtype=float), dtype=dtype, device=reference.device)
                output = model(inputs)
                if output.shape not in ((len(block),), (len(block), 1)):
                    raise ValueError("Ожидается один прогноз на день: [N] или [N, 1].")
                parts.append(pd.Series(output.reshape(-1).cpu().tolist(), index=block.index))
    finally:
        model.train(was_training)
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
    ax.plot(forecast.index, forecast, "--", label="PyTorch")
    ax.set(title="Прогноз блоками по 30 дней", xlabel="Дата", ylabel=target_col)
    ax.legend()
    plt.show()
