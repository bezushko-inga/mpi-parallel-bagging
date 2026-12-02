from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

COLORS = {
    32: "#AFB8CD",
    64: "#8D8B4C",
    128: "#D8A4AF",
}

IDEAL_COLOR = "#6B403B"

PROCESSES = [1, 2, 4, 8, 16, 32, 64, 128]

STAGES = {
    "train": {
        "time": "Время обучения ансамбля",
        "speedup": "Ускорение обучения",
        "efficiency": "Эффективность распараллеливания обучения",
    },
    "predict": {
        "time": "Время предсказания ансамбля",
        "speedup": "Ускорение предсказания",
        "efficiency": "Эффективность распараллеливания предсказания",
    },
    "total": {
        "time": "Суммарное время выполнения",
        "speedup": "Суммарное ускорение",
        "efficiency": "Общая эффективность распараллеливания",
    },
}

Y_LABELS = {
    "time": "Время, с",
    "speedup": "Ускорение",
    "efficiency": "Эффективность, %",
}


def calculate_statistics(df):
    # статистика по повторным прогонам
    stats = df.groupby(["implementation", "n_estimators", "n_processes"])[
        ["train_time", "predict_time", "total_time"]
    ].agg(["mean", "min", "max", "std"])

    stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]

    return stats.reset_index()


def calculate_scaling(stats):
    # ускорение и эффективность MPI-реализации
    stats = stats[stats["implementation"] == "mpi_static"].copy()

    for T in stats["n_estimators"].unique():
        mask = stats["n_estimators"] == T

        baseline = stats[mask & (stats["n_processes"] == 1)].iloc[0]

        for stage in STAGES:
            t1 = baseline[f"{stage}_time_mean"]

            # ускорение
            stats.loc[mask, f"{stage}_speedup_mean"] = (
                t1 / stats.loc[mask, f"{stage}_time_mean"]
            )

            stats.loc[mask, f"{stage}_speedup_min"] = (
                t1 / stats.loc[mask, f"{stage}_time_max"]
            )

            stats.loc[mask, f"{stage}_speedup_max"] = (
                t1 / stats.loc[mask, f"{stage}_time_min"]
            )

            # эффективность
            for stat in ["mean", "min", "max"]:
                stats.loc[mask, f"{stage}_efficiency_{stat}"] = (
                    stats.loc[mask, f"{stage}_speedup_{stat}"]
                    / stats.loc[mask, "n_processes"]
                    * 100
                )

    return stats


def plot_metric(stats, metric):
    fig, axes = plt.subplots(1, 3, figsize=(24, 6))

    processes = [p for p in PROCESSES if p <= stats["n_processes"].max()]

    for ax, stage in zip(axes, STAGES):
        column = f"{stage}_{metric}"

        for T in sorted(stats["n_estimators"].unique()):
            data = stats[stats["n_estimators"] == T].sort_values("n_processes")

            x = data["n_processes"]
            mean = data[f"{column}_mean"]
            minimum = data[f"{column}_min"]
            maximum = data[f"{column}_max"]

            ax.plot(
                x,
                mean,
                color=COLORS[T],
                linewidth=2.5,
                label=f"{T} дерева" if T == 32 else f"{T} деревьев",
            )

            ax.fill_between(
                x,
                minimum,
                maximum,
                color=COLORS[T],
                alpha=0.2,
            )

        # теоретическое ускорение
        if metric == "speedup":
            ax.plot(
                processes,
                processes,
                color=IDEAL_COLOR,
                linestyle="--",
                linewidth=1.8,
                label="Идеальное ускорение",
            )

        # теоретическая эффективность
        elif metric == "efficiency":
            ax.axhline(
                y=100,
                color=IDEAL_COLOR,
                linestyle="--",
                linewidth=1.8,
                label="Идеальная эффективность",
            )

        # оформление графика
        ax.set_title(
            STAGES[stage][metric],
            fontsize=15,
            pad=15,
        )

        ax.set_xlabel("Количество MPI-процессов", fontsize=12)
        ax.set_ylabel(Y_LABELS[metric], fontsize=12)

        ax.set_xscale("log", base=2)
        ax.set_xticks(processes)
        ax.set_xticklabels(processes)

        if metric == "efficiency":
            ax.set_ylim(0, 110)
            ax.set_yticks(range(0, 101, 20))
        else:
            ax.set_ylim(bottom=0)

        ax.grid(
            True,
            linestyle="--",
            linewidth=0.6,
            alpha=0.3,
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.legend(frameon=False, fontsize=11)

    fig.tight_layout()

    # сохранение графиков
    fig.savefig(
        PLOTS_DIR / f"{metric}.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RESULTS_DIR / "benchmarks.csv")

    # статистика времени выполнения
    stats = calculate_statistics(df)
    stats.to_csv(RESULTS_DIR / "summary.csv", index=False)

    # ускорение и эффективность
    scaling = calculate_scaling(stats)
    scaling.to_csv(RESULTS_DIR / "scaling.csv", index=False)

    # построение трёх групп графиков
    for metric in Y_LABELS:
        plot_metric(scaling, metric)


if __name__ == "__main__":
    main()
