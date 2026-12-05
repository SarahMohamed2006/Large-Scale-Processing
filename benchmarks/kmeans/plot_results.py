import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def plot_execution_time(summary, output_dir):

    plt.figure(figsize=(10, 6))

    for mode in ["sequential", "multicore", "dask"]:

        data = summary[summary["mode"] == mode]
        data = data.sort_values("dataset_size")

        plt.plot(
            data["dataset_size"],
            data["avg_run_time"],
            marker="o",
            label=mode
        )

    plt.xlabel("Dataset Size")
    plt.ylabel("Average Execution Time (seconds)")
    plt.title("K-Means Execution Time vs Dataset Size")

    plt.xscale("log")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(output_dir / "execution_time.png", dpi=300)
    plt.close()


def plot_total_time(summary, output_dir):

    plt.figure(figsize=(10, 6))

    for mode in ["sequential", "multicore", "dask"]:

        data = summary[summary["mode"] == mode]
        data = data.sort_values("dataset_size")

        plt.plot(
            data["dataset_size"],
            data["avg_total_time"],
            marker="o",
            label=mode
        )

    plt.xlabel("Dataset Size")
    plt.ylabel("Average Total Time (seconds)")
    plt.title("K-Means Total Time vs Dataset Size")

    plt.xscale("log")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(output_dir / "total_time.png", dpi=300)
    plt.close()

def plot_speedup(summary, output_dir):

    plt.figure(figsize=(10, 6))

    for mode in ["sequential", "multicore", "dask"]:

        data = summary[summary["mode"] == mode]
        data = data.sort_values("dataset_size")

        plt.plot(
            data["dataset_size"],
            data["speedup"],
            marker="o",
            label=mode
        )

    plt.xlabel("Dataset Size")
    plt.ylabel("Speedup")
    plt.title("K-Means Speedup vs Dataset Size")

    plt.xscale("log")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(output_dir / "speedup.png", dpi=300)
    plt.close()


def plot_efficiency(summary, output_dir):

    plt.figure(figsize=(10, 6))

    for mode in ["sequential", "multicore", "dask"]:

        data = summary[summary["mode"] == mode]
        data = data.sort_values("dataset_size")

        plt.plot(
            data["dataset_size"],
            data["efficiency"],
            marker="o",
            label=mode
        )

    plt.xlabel("Dataset Size")
    plt.ylabel("Efficiency (%)")
    plt.title("K-Means Efficiency vs Dataset Size")

    plt.xscale("log")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(output_dir / "efficiency.png", dpi=300)
    plt.close()    


if __name__ == "__main__":

    results_dir = Path("results/kmeans")

    summary_file = results_dir / "dataset_size_summary.csv"

    summary = pd.read_csv(
    results_dir / "dataset_size" / "dataset_size_summary.csv")

    output_dir = results_dir / "plots" / "dataset_size"

    output_dir.mkdir(parents=True, exist_ok=True)

    plot_execution_time(summary, output_dir)
    plot_total_time(summary, output_dir)
    plot_speedup(summary, output_dir)
    plot_efficiency(summary, output_dir)

    print("Execution time plot saved successfully.")