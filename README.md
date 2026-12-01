# Parallel Implementation and Performance Analysis of the Bagging Algorithm Using MPI on the Lomonosov-2 Supercomputer

Sequential and parallel implementations of the stochastic ensemble method (bagging) using Python and MPI, with an experimental analysis of execution time, speedup, and parallel efficiency on the Lomonosov-2 supercomputer. The experiments use decision trees as base estimators for a regression task on the New York City Taxi Trip Duration dataset from Kaggle.

Developed as part of the Supercomputers and Parallel Data Processing course at the Faculty of Computational Mathematics and Cybernetics, Lomonosov Moscow State University.

## AlgoWiki Article

As part of this project, I authored an AlgoWiki article describing the stochastic ensemble method (bagging), its mathematical foundations, computational complexity, information graph, and parallelization properties.

Article: [Stochastic Ensemble Method (Bagging)](https://algowiki-project.org/pool/Метод_стохастического_ансамблирования#Схема_реализации_последовательного_алгоритма)

## Installation and Local Execution

### Installation

**1. Create and activate a virtual environment**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**2. Update pip**

```bash
python -m pip install --upgrade pip
```

**3. Install MPI**

```bash
sudo apt update
sudo apt install openmpi-bin libopenmpi-dev
```

**4. Install Python dependencies**

```bash
pip install -r requirements.txt
```

### Dataset preparation 

**1. Download the 'New York City Taxi Trip Duration'**

A Kaggle account is required to download the dataset. Make sure that you have accepted the competition rules before running the script.

```bash
python scripts/download_data.py
```

The downloaded archives are stored in the `data/` directory.

**2. Extract the training dataset**

```bash
unzip data/train.zip -d data/
```

### Running the algorithms

| Argument | Description | Default value |
|---|---|---|
| `--implementation` | Algorithm implementation (`sequential` or `mpi_static`) | `sequential` |
| `--data` | Path to the training dataset | `data/train.csv` |
| `--n-estimators` | Number of base estimators in the ensemble | `32` |
| `--max-depth` | Maximum depth of decision trees | `15` |
| `--seed` | Random seed for reproducibility | `42` |
| `--runs` | Number of repetitions per experimental configuration | `3` |
| `-n` | Number of MPI processes (specified in `mpiexec`) | — |

**1. Sequential implementation**

```bash
python -m src.main \
    --implementation sequential \
    --n-estimators 32 \
    --max-depth 15 \
    --seed 42 \
    --runs 5
```

**2. Parallel MPI implementation**

```bash
mpiexec -n 4 python -m src.main \
    --implementation mpi_static \
    --n-estimators 32 \
    --max-depth 15 \
    --seed 42 \
    --runs 5
```

### Performance experiments

**1. Grant execution permission**

```bash
chmod +x scripts/run_experiments.sh
```

**2. Run all experiments**

The experiments evaluate strong scaling for ensembles of 32, 64, and 128 estimators using up to 128 MPI processes, with five runs per configuration.

```bash
./scripts/run_experiments.sh
```

### Results visualization

The script generates nine scaling plots: execution time, speedup, parallel efficiency for training, prediction and total.

```bash
python scripts/plot_results.py
```
