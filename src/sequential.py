import numpy as np
from src.bagging import train_base_estimator, predict_base_estimator, aggregate

# последовательная модель бэггинга из п. 1.5 схема реализации последовательного алгоритма


class SequentialBagging:
    def __init__(self, estimator, n_estimators=100, task="classification", seed=42):
        if n_estimators <= 0:
            raise ValueError("n_estimators must be positive.")

        self.estimator = estimator
        self.n_estimators = n_estimators
        self.task = task
        self.seed = seed

        self.B = []
        self.classes = None

    def fit(self, X, y):
        # последовательное обучение ансамбля
        self.B = []

        if self.task == "classification":
            self.classes = np.unique(y)

        for t in range(self.n_estimators):
            seed_t = self.seed + t
            b_t = train_base_estimator(X, y, self.estimator, seed_t)
            self.B.append(b_t)

        return self

    def predict(self, X):
        # последовательное предсказание ансамбля
        predictions = []

        for b_t in self.B:
            predictions.append(predict_base_estimator(b_t, X))

        return aggregate(predictions, self.task, self.classes)
