import numpy as np
from mpi4py import MPI
from src.bagging import train_base_estimator, predict_base_estimator

# параллельная модель бэггинга с использованием mpi


class MPIBagging:
    def __init__(self, estimator, n_estimators=100, task="classification", seed=42):
        if n_estimators <= 0:
            raise ValueError("n_estimators must be positive.")

        self.estimator = estimator
        self.n_estimators = n_estimators
        self.task = task
        self.seed = seed

        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()

        self.B = []
        self.classes = None

    def fit(self, X, y):
        # параллельное обучение ансамбля
        self.B = []

        if self.task == "classification":
            self.classes = np.unique(y)

        for t in range(self.rank, self.n_estimators, self.size):
            seed_t = self.seed + t
            b_t = train_base_estimator(X, y, self.estimator, seed_t)
            self.B.append(b_t)

        return self

    def predict(self, X):
        # параллельное предсказание ансамбля
        if self.task == "regression":
            local_sum = np.zeros(len(X))

            for b_t in self.B:
                local_sum += predict_base_estimator(b_t, X)

            total_sum = np.zeros_like(local_sum) if self.rank == 0 else None
            self.comm.Reduce(local_sum, total_sum, op=MPI.SUM, root=0)

            if self.rank == 0:
                return total_sum / self.n_estimators

        elif self.task == "classification":
            local_votes = np.zeros((len(X), len(self.classes)), dtype=np.int64)

            for b_t in self.B:
                predictions = predict_base_estimator(b_t, X)

                for k, label in enumerate(self.classes):
                    local_votes[:, k] += predictions == label

            total_votes = np.zeros_like(local_votes) if self.rank == 0 else None

            self.comm.Reduce(local_votes, total_votes, op=MPI.SUM, root=0)

            if self.rank == 0:
                return self.classes[np.argmax(total_votes, axis=1)]

        else:
            raise ValueError("Unknown task.")

        return None
