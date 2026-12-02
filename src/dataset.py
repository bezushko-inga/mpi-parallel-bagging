import pandas as pd
from sklearn.model_selection import train_test_split


def preprocess_data(df):
    # предобработка данных из датасета New York City Taxi Trip Duration
    # для запуска на своем датасете необходимо переписать предобработку данных под него
    df = df.copy()

    # извлекаем признаки из дат и времени начала поездки
    pickup_datetime = pd.to_datetime(df["pickup_datetime"])

    df["hour"] = pickup_datetime.dt.hour
    df["day_of_week"] = pickup_datetime.dt.dayofweek
    df["month"] = pickup_datetime.dt.month

    # выделяем целевую переменную
    y = df["trip_duration"].to_numpy()

    # удаляем неинформативные признаки, целевой признак и время окончания поездки
    X = df.drop(
        columns=[
            "id",
            "vendor_id",
            "pickup_datetime",
            "dropoff_datetime",
            "store_and_fwd_flag",
            "trip_duration",
        ]
    ).to_numpy()

    return X, y


def split_dataset(path, test_size=0.2, seed=42):
    # разделяем датасет на трейн и тест в соотношении 0.8 к 0.2 по умолчанию
    df = pd.read_csv(path)
    X, y = preprocess_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )

    return X_train, X_test, y_train, y_test
