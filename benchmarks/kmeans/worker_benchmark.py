import pandas as pd
from pathlib import Path

from problems.kmeans_problem import KMeansProblem

from benchmarks.kmeans.benchmark import (
    run_experiment,
    summarize_results,
    calculate_metrics
)


DATASET_SIZE = 1_000_000

WORKER_COUNTS = [1, 2, 3]

MODES = ["multicore", "dask"]

K = 3
N_FEATURES = 2
CHUNK_SIZE = 10_000
SCHEDULING = "dynamic"
SEED = 42
REPEATS = 3

def benchmark_worker_counts():

    results = []

    problem = KMeansProblem.generated(
        n_samples=DATASET_SIZE,
        k=K,
        n_features=N_FEATURES,
        n_clusters=K,
        seed=SEED
    )

    configurations = [("sequential", 1)]

    for workers in WORKER_COUNTS:
        for mode in MODES:
            configurations.append((mode, workers))

    for repeat in range(1, REPEATS + 1):

        for mode, workers in configurations:

            print(
                f"Mode: {mode} | "
                f"Workers: {workers} | "
                f"Repeat: {repeat}/{REPEATS}",
                flush=True
            )

            result = run_experiment(
                problem,
                mode,
                workers,
                CHUNK_SIZE,
                SCHEDULING
            )

            result["dataset_size"] = DATASET_SIZE
            result["k"] = K
            result["repeat"] = repeat

            results.append(result)

    return pd.DataFrame(results)





if __name__ == "__main__":

    output_dir = Path("results/kmeans/worker_count")

    output_dir.mkdir(parents=True, exist_ok=True)

    raw_file = output_dir / "worker_count_benchmark.csv"

    results = benchmark_worker_counts()

    results.to_csv(raw_file, index=False)

    summary = summarize_results(results)

    summary = calculate_metrics(summary)

    summary_file = output_dir / "worker_count_summary.csv"

    summary.to_csv(summary_file, index=False)

    print(summary.to_string(index=False))