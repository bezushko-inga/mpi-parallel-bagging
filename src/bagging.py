import numpy as np
from sklearn.base import clone


def bootstrap(X, y, seed):
    # генерация бутстрэп выборки
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(X), size=len(X))

    return X[indices], y[indices]


def train_base_estimator(X, y, estimator, seed):
    # обучение одного базового алгоритма
    X_bootstrap, y_bootstrap = bootstrap(X, y, seed)
    model = clone(estimator)

    if "random_state" in model.get_params():
        model.set_params(random_state=seed)

    model.fit(X_bootstrap, y_bootstrap)

    return model


def predict_base_estimator(model, X):
    # предсказание одного базового алгоритма
    return model.predict(X)


def aggregate(predictions, task, classes=None):
    # аггрегирование предсказаний базовых алгоритмов
    predictions = np.asarray(predictions)

    if task == "regression":
        return np.mean(predictions, axis=0)

    if task == "classification":
        if classes is None:
            raise ValueError("Classes must be specified for classification.")

        votes = np.stack(
            [np.sum(predictions == label, axis=0) for label in classes], axis=1
        )
        return classes[np.argmax(votes, axis=1)]

    raise ValueError("Unknown task.")
