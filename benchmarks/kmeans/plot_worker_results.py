import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def plot_execution_time(summary, output_dir):

    plt.figure(figsize=(10, 6))

    for mode in ["multicore", "dask"]:

        data = summary[summary["mode"] == mode]
        data = data.sort_values("workers")

        plt.plot(
            data["workers"],
            data["avg_run_time"],
            marker="o",
            label=mode
        )

    sequential_time = summary[
        summary["mode"] == "sequential"
    ]["avg_run_time"].iloc[0]

    plt.axhline(
        y=sequential_time,
        color="blue",
        linestyle="--",
        label="sequential baseline"
    )

    plt.xlabel("Number of Workers")
    plt.ylabel("Average Execution Time (seconds)")
    plt.title("K-Means Execution Time vs Number of Workers")

    plt.xticks([1, 2, 3])
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(output_dir / "worker_execution_time.png", dpi=300)
    plt.close()


def plot_total_time(summary, output_dir):

    plt.figure(figsize=(10, 6))

    for mode in ["multicore", "dask"]:

        data = summary[summary["mode"] == mode]
        data = data.sort_values("workers")

        plt.plot(
            data["workers"],
            data["avg_total_time"],
            marker="o",
            label=mode
        )

    sequential_time = summary[
        summary["mode"] == "sequential"
    ]["avg_total_time"].iloc[0]

    plt.axhline(
        y=sequential_time,
        color="blue",
        linestyle="--",
        label="sequential baseline"
    )

    plt.xlabel("Number of Workers")
    plt.ylabel("Average Total Time (seconds)")
    plt.title("K-Means Total Time vs Number of Workers")

    plt.xticks([1, 2, 3])
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(output_dir / "worker_total_time.png", dpi=300)
    plt.close()

def plot_speedup(summary, output_dir):

    plt.figure(figsize=(10, 6))

    for mode in ["multicore", "dask"]:

        mode_data = summary[
            summary["mode"] == mode
        ].sort_values("workers")

        plt.plot(
            mode_data["workers"],
            mode_data["speedup"],
            marker="o",
            label=mode
        )

    plt.axhline(
        y=1,
        color="blue",
        linestyle="--",
        label="sequential baseline"
    )

    plt.xlabel("Number of Workers")
    plt.ylabel("Speedup")
    plt.title("K-Means Speedup vs Number of Workers")

    plt.xticks([1, 2, 3])
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        output_dir / "worker_speedup.png",
        dpi=300
    )

    plt.close()


def plot_efficiency(summary, output_dir):

    plt.figure(figsize=(10, 6))

    for mode in ["multicore", "dask"]:

        mode_data = summary[
            summary["mode"] == mode
        ].sort_values("workers")

        plt.plot(
            mode_data["workers"],
            mode_data["efficiency"],
            marker="o",
            label=mode
        )

    plt.axhline(
        y=100,
        color="blue",
        linestyle="--",
        label="sequential baseline"
    )

    plt.xlabel("Number of Workers")
    plt.ylabel("Efficiency (%)")
    plt.title("K-Means Efficiency vs Number of Workers")

    plt.xticks([1, 2, 3])
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        output_dir / "worker_efficiency.png",
        dpi=300
    )

    plt.close()

if __name__ == "__main__":

    results_dir = Path("results/kmeans")

    summary_file = results_dir / "worker_count_summary.csv"

    summary = pd.read_csv(
    results_dir / "worker_count" / "worker_count_summary.csv")

    output_dir = results_dir / "plots" / "worker_count"

    output_dir.mkdir(parents=True, exist_ok=True)

    plot_execution_time(summary, output_dir)
    plot_total_time(summary, output_dir)
    plot_speedup(summary, output_dir)
    plot_efficiency(summary, output_dir)