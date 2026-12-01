#!/bin/bash

set -e

cd "$(dirname "$0")/.."

MAX_DEPTH=15
SEED=42
RUNS=5

for T in 32 64 128
do
    # последовательная реализация
    echo "Sequential bagging: $T trees"

    python -m src.main \
        --implementation sequential \
        --n-estimators "$T" \
        --max-depth "$MAX_DEPTH" \
        --seed "$SEED" \
        --runs "$RUNS"

    # параллельная реализация
    for P in 1 2 4 8 16 32 64 128
    do
        if [ "$P" -gt "$T" ]; then
            continue
        fi

        echo "MPI bagging: $T trees, $P processes"

        mpiexec -n "$P" python -m src.main \
            --implementation mpi_static \
            --n-estimators "$T" \
            --max-depth "$MAX_DEPTH" \
            --seed "$SEED" \
            --runs "$RUNS"
    done
done

echo "All experiments completed."