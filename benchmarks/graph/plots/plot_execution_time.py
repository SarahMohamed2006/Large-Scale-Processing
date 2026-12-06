
import matplotlib.pyplot as plt
from ._common import load_csv, save_figure

ALGORITHMS = ("bfs", "degree", "pagerank")


def _plot_scalability(algorithm):
    x_column = "workers" if algorithm == "bfs" else "nodes"
    x_label = "Number of workers" if algorithm == "bfs" else "Number of nodes"

    df = load_csv(
        f"{algorithm}_scalability",
        [x_column, "mode", "average_time"]
    )

    if df is None:
        return

    df[x_column] = df[x_column].astype(float)

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for mode, group in df.groupby("mode"):
        group = (
            group.groupby(x_column, as_index=False)["average_time"]
            .mean()
            .sort_values(x_column)
        )

        ax.plot(
            group[x_column],
            group["average_time"],
            marker="o",
            label=str(mode)
        )

    ax.set_title(f"{algorithm.upper()} - Execution Time vs {x_label}")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Average execution time (seconds)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    save_figure(fig, f"{algorithm}_execution_time_scalability.png")


def _plot_density(algorithm):
    df = load_csv(
        f"{algorithm}_density",
        ["density", "mode", "average_time"]
    )

    if df is None:
        return

    df["density"] = df["density"].astype(float)

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for mode, group in df.groupby("mode"):
        group = (
            group.groupby("density", as_index=False)["average_time"]
            .mean()
            .sort_values("density")
        )

        ax.plot(
            group["density"],
            group["average_time"],
            marker="o",
            label=str(mode)
        )

    ax.set_title(f"{algorithm.upper()} - Execution Time vs Graph Density")
    ax.set_xlabel("Graph density (%)")
    ax.set_ylabel("Average execution time (seconds)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    save_figure(fig, f"{algorithm}_execution_time_density.png")


def main():
    for algorithm in ALGORITHMS:
        _plot_scalability(algorithm)
        _plot_density(algorithm)


if __name__ == "__main__":
    main()
