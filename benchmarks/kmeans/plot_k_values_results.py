from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def plot_execution_time(summary, output_dir):

    plt.figure(figsize=(10, 6))

    for mode in ["sequential", "multicore", "dask"]:

        mode_data = summary[
            summary["mode"] == mode
        ].sort_values("k")

        plt.plot(
            mode_data["k"],
            mode_data["avg_run_time"],
            marker="o",
            label=mode
        )

    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Average Execution Time (seconds)")
    plt.title("K-Means Execution Time vs K")

    plt.xticks([3, 5, 10])
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        output_dir / "k_execution_time.png",
        dpi=300
    )

    plt.close()

def plot_total_time(summary, output_dir):

    plt.figure(figsize=(10, 6))

    for mode in ["sequential", "multicore", "dask"]:

        mode_data = summary[
            summary["mode"] == mode
        ].sort_values("k")

        plt.plot(
            mode_data["k"],
            mode_data["avg_total_time"],
            marker="o",
            label=mode
        )

    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Average Total Time (seconds)")
    plt.title("K-Means Total Time vs K")

    plt.xticks([3, 5, 10])
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        output_dir / "k_total_time.png",
        dpi=300
    )

    plt.close()

def plot_speedup(summary, output_dir):

    plt.figure(figsize=(10, 6))

    for mode in ["sequential", "multicore", "dask"]:

        mode_data = summary[
            summary["mode"] == mode
        ].sort_values("k")

        plt.plot(
            mode_data["k"],
            mode_data["speedup"],
            marker="o",
            label=mode
        )

    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Speedup")
    plt.title("K-Means Speedup vs K")

    plt.xticks([3, 5, 10])
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        output_dir / "k_speedup.png",
        dpi=300
    )

    plt.close()

def plot_efficiency(summary, output_dir):

    plt.figure(figsize=(10, 6))

    for mode in ["sequential", "multicore", "dask"]:

        mode_data = summary[
            summary["mode"] == mode
        ].sort_values("k")

        plt.plot(
            mode_data["k"],
            mode_data["efficiency"],
            marker="o",
            label=mode
        )

    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Efficiency (%)")
    plt.title("K-Means Efficiency vs K")

    plt.xticks([3, 5, 10])
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        output_dir / "k_efficiency.png",
        dpi=300
    )

    plt.close()

def plot_sse(summary, output_dir):

    plt.figure(figsize=(10, 6))

    for mode in ["sequential", "multicore", "dask"]:

        mode_data = summary[
            summary["mode"] == mode
        ].sort_values("k")

        plt.plot(
            mode_data["k"],
            mode_data["avg_sse"],
            marker="o",
            label=mode
        )

    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Average SSE")
    plt.title("K-Means SSE vs K")

    plt.xticks([3, 5, 10])
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        output_dir / "k_sse.png",
        dpi=300
    )

    plt.close()

def plot_iterations(summary, output_dir):

    plt.figure(figsize=(10, 6))

    for mode in ["sequential", "multicore", "dask"]:

        mode_data = summary[
            summary["mode"] == mode
        ].sort_values("k")

        plt.plot(
            mode_data["k"],
            mode_data["avg_iterations"],
            marker="o",
            label=mode
        )

    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Average Number of Iterations")
    plt.title("K-Means Iterations vs K")

    plt.xticks([3, 5, 10])
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        output_dir / "k_iterations.png",
        dpi=300
    )

    plt.close()

def main():

    results_dir = Path("results/kmeans")

    output_dir = results_dir / "plots" / "k_values"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(
        results_dir / "k_values" / "k_values_summary.csv"
    )

    plot_execution_time(summary, output_dir)
    plot_total_time(summary, output_dir)
    plot_speedup(summary, output_dir)
    plot_efficiency(summary, output_dir)
    plot_sse(summary, output_dir)
    plot_iterations(summary, output_dir)


if __name__ == "__main__":
    main()