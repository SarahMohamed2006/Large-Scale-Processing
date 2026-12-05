from pathlib import Path
import pandas as pd

from problems.kmeans_problem import KMeansProblem

from benchmarks.kmeans.benchmark import (
    run_experiment,
    summarize_results,
    calculate_metrics
)

def benchmark_scheduling():

    dataset_size = 1_000_000
    workers = 3
    chunk_size = 50_000
    k = 3
    repeats = 3

    strategies = ["static", "dynamic", "balanced"]

    modes = ["multicore", "dask"]

    problem = KMeansProblem.generated(
        n_samples=dataset_size,
        k=k,
        n_features=2,
        n_clusters=3,
        seed=42
    )

    results = []

    configurations = [("sequential", "dynamic")]

    for strategy in strategies:
        for mode in modes:
            configurations.append((mode, strategy))

    for repeat in range(1, repeats + 1):

        for mode, scheduling in configurations:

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



def main():

    output_dir = Path("results/kmeans/scheduling")
    output_dir.mkdir(parents=True, exist_ok=True)

    results = benchmark_scheduling()

    results.to_csv(
        output_dir / "scheduling_benchmark.csv",
        index=False
    )

    summary = summarize_results(results)

    summary = calculate_metrics(summary)

    summary.to_csv(
        output_dir / "scheduling_summary.csv",
        index=False
    )

    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()