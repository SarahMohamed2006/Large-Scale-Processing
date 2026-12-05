from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_execution_time(summary, output_dir):

    strategies = ["static", "dynamic", "balanced"]

    x = np.arange(len(strategies))

    width = 0.35

    plt.figure(figsize=(10, 6))

    for mode, offset in [
        ("multicore", -width / 2),
        ("dask", width / 2)
    ]:

        mode_data = summary[
            summary["mode"] == mode
        ].set_index("scheduling").loc[strategies]

        plt.bar(
            x + offset,
            mode_data["avg_run_time"],
            width,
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

    plt.xticks(x, strategies)

    plt.xlabel("Scheduling Strategy")
    plt.ylabel("Average Execution Time (seconds)")
    plt.title("K-Means Execution Time vs Scheduling Strategy")

    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "scheduling_execution_time.png",
        dpi=300
    )

    plt.close()

def plot_total_time(summary, output_dir):

    strategies = ["static", "dynamic", "balanced"]

    x = np.arange(len(strategies))

    width = 0.35

    plt.figure(figsize=(10, 6))

    for mode, offset in [
        ("multicore", -width / 2),
        ("dask", width / 2)
    ]:

        mode_data = summary[
            summary["mode"] == mode
        ].set_index("scheduling").loc[strategies]

        plt.bar(
            x + offset,
            mode_data["avg_total_time"],
            width,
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

    plt.xticks(x, strategies)

    plt.xlabel("Scheduling Strategy")
    plt.ylabel("Average Total Time (seconds)")
    plt.title("K-Means Total Time vs Scheduling Strategy")

    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "scheduling_total_time.png",
        dpi=300
    )

    plt.close()

def plot_speedup(summary, output_dir):

    strategies = ["static", "dynamic", "balanced"]

    x = np.arange(len(strategies))

    width = 0.35

    plt.figure(figsize=(10, 6))

    for mode, offset in [
        ("multicore", -width / 2),
        ("dask", width / 2)
    ]:

        mode_data = summary[
            summary["mode"] == mode
        ].set_index("scheduling").loc[strategies]

        plt.bar(
            x + offset,
            mode_data["speedup"],
            width,
            label=mode
        )

    plt.axhline(
        y=1,
        color="blue",
        linestyle="--",
        label="sequential baseline"
    )

    plt.xticks(x, strategies)

    plt.xlabel("Scheduling Strategy")
    plt.ylabel("Speedup")
    plt.title("K-Means Speedup vs Scheduling Strategy")

    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "scheduling_speedup.png",
        dpi=300
    )

    plt.close()

def plot_efficiency(summary, output_dir):

    strategies = ["static", "dynamic", "balanced"]

    x = np.arange(len(strategies))
    width = 0.35

    plt.figure(figsize=(10, 6))

    for mode, offset in [
        ("multicore", -width / 2),
        ("dask", width / 2)
    ]:
        mode_data = (
            summary[summary["mode"] == mode]
            .set_index("scheduling")
            .loc[strategies]
        )

        plt.bar(
            x + offset,
            mode_data["efficiency"],
            width,
            label=mode
        )

    plt.axhline(
        y=100,
        color="blue",
        linestyle="--",
        label="sequential baseline"
    )

    plt.xticks(x, strategies)
    plt.xlabel("Scheduling Strategy")
    plt.ylabel("Efficiency (%)")
    plt.title("K-Means Efficiency vs Scheduling Strategy")

    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "scheduling_efficiency.png",
        dpi=300
    )

    plt.close()

def main():

    results_dir = Path("results/kmeans")

    output_dir = results_dir / "plots" / "scheduling"

    output_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(
        results_dir / "scheduling" / "scheduling_summary.csv"
    )

    plot_execution_time(summary, output_dir)
    plot_total_time(summary, output_dir)
    plot_speedup(summary, output_dir)
    plot_efficiency(summary, output_dir)

    print("Execution time plot saved successfully.")


if __name__ == "__main__":
    main()