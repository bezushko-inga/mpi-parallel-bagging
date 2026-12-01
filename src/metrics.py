from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    root_mean_squared_log_error,
)

# подсчет трех метрик для оценки качества результата: mae, rmse, rmsle


def evaluate(y_true, y_pred):
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "rmsle": root_mean_squared_log_error(y_true, y_pred),
    }
