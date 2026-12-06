
import matplotlib.pyplot as plt
from ._common import load_csv, save_figure

ALGORITHMS = ("bfs", "degree", "pagerank")


def _plot(algorithm, dataset, x_column, x_label):
    df = load_csv(
        f"{algorithm}_{dataset}",
        [x_column, "mode", "efficiency"]
    )

    if df is None:
        return

    df[x_column] = df[x_column].astype(float)

    # Sequential is a baseline, not a parallel efficiency result.
    df = df[
        ~df["mode"].astype(str).str.lower().eq("sequential")
    ]

    if df.empty:
        print(f"[SKIP] No parallel efficiency rows for {algorithm}/{dataset}")
        return

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for mode, group in df.groupby("mode"):
        group = (
            group.groupby(x_column, as_index=False)["efficiency"]
            .mean()
            .sort_values(x_column)
        )

        ax.plot(
            group[x_column],
            group["efficiency"],
            marker="o",
            label=str(mode)
        )

    ax.set_title(f"{algorithm.upper()} - Parallel Efficiency vs {x_label}")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Efficiency (speedup / workers)")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend()

    save_figure(fig, f"{algorithm}_efficiency_{dataset}.png")


def main():
    for algorithm in ALGORITHMS:
        x_column = "workers" if algorithm == "bfs" else "nodes"
        x_label = "Number of workers" if algorithm == "bfs" else "Number of nodes"

        _plot(algorithm, "scalability", x_column, x_label)
        _plot(algorithm, "density", "density", "Graph density (%)")


if __name__ == "__main__":
    main()
