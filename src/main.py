import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
from mpi4py import MPI
from sklearn.tree import DecisionTreeRegressor

from src.dataset import prepare_dataset
from src.metrics import evaluate
from src.sequential import SequentialBagging


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--implementation",
        choices=["sequential", "mpi_static"],
        default="sequential",
    )
    parser.add_argument("--data", default="data/train.csv")
    parser.add_argument("--n-estimators", type=int, default=32)
    parser.add_argument("--max-depth", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=3)

    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # выбор реализации алгоритма
    if args.implementation == "sequential":
        if size != 1:
            raise ValueError("Sequential implementation requires one process.")

        model_class = SequentialBagging
    else:
        from src.mpi_static import StaticMPIBagging

        model_class = StaticMPIBagging

    # загрузка и подготовка данных
    if rank == 0:
        dataset = prepare_dataset(
            path=args.data,
            seed=args.seed,
        )
    else:
        dataset = None

    # рассылка данных всем процессам
    X_train, X_test, y_train, y_test = comm.bcast(dataset, root=0)

    # базовый алгоритм (у нас это деревья решений)
    estimator = DecisionTreeRegressor(max_depth=args.max_depth)

    results = []

    for run in range(args.runs):
        model = model_class(
            estimator=estimator,
            n_estimators=args.n_estimators,
            task="regression",
            seed=args.seed,
        )

        # обучение
        comm.Barrier()

        start = perf_counter()
        model.fit(X_train, y_train)
        train_time = perf_counter() - start

        train_time = comm.reduce(train_time, op=MPI.MAX, root=0)

        # предсказание
        comm.Barrier()

        start = perf_counter()
        y_pred = model.predict(X_test)
        predict_time = perf_counter() - start

        predict_time = comm.reduce(predict_time, op=MPI.MAX, root=0)

        # результаты прогона
        if rank == 0:
            metrics = evaluate(y_test, y_pred)

            result = {
                "implementation": args.implementation,
                "run": run + 1,
                "n_processes": size,
                "n_samples": len(X_train),
                "n_test_samples": len(X_test),
                "n_features": X_train.shape[1],
                "n_estimators": args.n_estimators,
                "max_depth": args.max_depth,
                "seed": args.seed,
                "train_time": train_time,
                "predict_time": predict_time,
                "total_time": train_time + predict_time,
                **metrics,
            }

            results.append(result)
            print(result)

    # сохранение результатов
    if rank == 0:
        path = Path("results/benchmarks.csv")
        path.parent.mkdir(parents=True, exist_ok=True)

        pd.DataFrame(results).to_csv(
            path,
            mode="a",
            header=not path.exists(),
            index=False,
        )


if __name__ == "__main__":
    main()
