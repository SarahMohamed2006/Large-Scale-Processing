from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def plot_execution_time(summary, output_dir):

    plt.figure(figsize=(10, 6))

    for mode in ["sequential", "multicore", "dask"]:

        mode_data = summary[
            summary["mode"] == mode
        ].sort_values("chunk_size")

        plt.plot(
            mode_data["chunk_size"],
            mode_data["avg_run_time"],
            marker="o",
            label=mode
        )

    plt.xscale("log")

    plt.xlabel("Chunk Size")
    plt.ylabel("Average Execution Time (seconds)")
    plt.title("K-Means Execution Time vs Chunk Size")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        output_dir / "chunk_execution_time.png",
        dpi=300
    )

    plt.close()

def plot_total_time(summary, output_dir):

    plt.figure(figsize=(10, 6))

    for mode in ["sequential", "multicore", "dask"]:

        mode_data = summary[
            summary["mode"] == mode
        ].sort_values("chunk_size")

        plt.plot(
            mode_data["chunk_size"],
            mode_data["avg_total_time"],
            marker="o",
            label=mode
        )

    plt.xscale("log")

    plt.xlabel("Chunk Size")
    plt.ylabel("Average Total Time (seconds)")
    plt.title("K-Means Total Time vs Chunk Size")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        output_dir / "chunk_total_time.png",
        dpi=300
    )

    plt.close()


def plot_speedup(summary, output_dir):

    plt.figure(figsize=(10, 6))

    for mode in ["sequential", "multicore", "dask"]:

        mode_data = summary[
            summary["mode"] == mode
        ].sort_values("chunk_size")

        plt.plot(
            mode_data["chunk_size"],
            mode_data["speedup"],
            marker="o",
            label=mode
        )

    plt.xscale("log")

    plt.xlabel("Chunk Size")
    plt.ylabel("Speedup")
    plt.title("K-Means Speedup vs Chunk Size")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        output_dir / "chunk_speedup.png",
        dpi=300
    )

    plt.close()

def plot_efficiency(summary, output_dir):

    plt.figure(figsize=(10, 6))

    for mode in ["sequential", "multicore", "dask"]:

        mode_data = summary[
            summary["mode"] == mode
        ].sort_values("chunk_size")

        plt.plot(
            mode_data["chunk_size"],
            mode_data["efficiency"],
            marker="o",
            label=mode
        )

    plt.xscale("log")

    plt.xlabel("Chunk Size")
    plt.ylabel("Efficiency (%)")
    plt.title("K-Means Efficiency vs Chunk Size")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        output_dir / "chunk_efficiency.png",
        dpi=300
    )

    plt.close()


def main():

    results_dir = Path("results/kmeans")
    output_dir = results_dir / "plots" / "chunk_size"   

    output_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(
    results_dir / "chunk_size" / "chunk_size_summary.csv")

    plot_execution_time(summary, output_dir)
    plot_total_time(summary, output_dir)
    plot_speedup(summary, output_dir)
    plot_efficiency(summary, output_dir)

    print("Execution time plot saved successfully.")


if __name__ == "__main__":
    main()