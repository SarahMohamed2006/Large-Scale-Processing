from pathlib import Path
import pandas as pd

from problems.kmeans_problem import KMeansProblem

from benchmarks.kmeans.benchmark import (
    run_experiment,
    summarize_results
)

def benchmark_chunk_sizes():

    dataset_size = 1_000_000
    workers = 3
    k = 3
    scheduling = "dynamic"
    repeats = 3

    chunk_sizes = [1000, 10000, 50000, 100000, 500000]

    modes = ["sequential", "multicore", "dask"]

    problem = KMeansProblem.generated(
        n_samples=dataset_size,
        k=k,
        n_features=2,
        n_clusters=3,
        seed=42
    )

    results = []

    for chunk_size in chunk_sizes:

        for repeat in range(1, repeats + 1):

            for mode in modes:

                result = run_experiment(
                    problem,
                    mode,
                    workers,
                    chunk_size,
                    scheduling
                )

                result["dataset_size"] = dataset_size
                result["k"] = k
                result["repeat"] = repeat

                results.append(result)

    return pd.DataFrame(results)


def calculate_chunk_metrics(summary):

    summary = summary.copy()

    sequential_times = summary[
        summary["mode"] == "sequential"
    ].set_index("chunk_size")["avg_run_time"]

    summary["sequential_time"] = summary[
        "chunk_size"
    ].map(sequential_times)

    summary["speedup"] = (
        summary["sequential_time"] /
        summary["avg_run_time"]
    )

    summary["efficiency"] = (
        summary["speedup"] /
        summary["workers"]
    ) * 100

    return summary



def main():

    output_dir = Path("results/kmeans/chunk_size")
    output_dir.mkdir(parents=True, exist_ok=True)

    results = benchmark_chunk_sizes()

    results.to_csv(
        output_dir / "chunk_size_benchmark.csv",
        index=False
    )

    summary = summarize_results(results)

    summary = calculate_chunk_metrics(summary)

    summary.to_csv(
        output_dir / "chunk_size_summary.csv",
        index=False
    )

    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()