import pandas as pd
import numpy as np
from pathlib import Path
from engine.engine import Engine
from problems.kmeans_problem import KMeansProblem


DATASET_SIZES = [10_000, 100_000, 1_000_000]

MODES = ["sequential", "multicore", "dask"]

K = 3
N_FEATURES = 2
N_WORKERS = 3
CHUNK_SIZE = 10_000
SCHEDULING = "dynamic"
SEED = 42
MAX_ITER = 1000
REPEATS = 3


def run_experiment(problem, mode, workers, chunk_size, scheduling):

    engine = Engine()

    result = engine.run(
        problem,
        mode,
        workers,
        chunk_size,
        scheduling,
        max_iter=MAX_ITER
    )

    return {
        "mode": mode,
        "workers": 1 if mode == "sequential" else workers,
        "chunk_size": chunk_size,
        "scheduling": scheduling,
        "setup_time": result.setup_time,
        "run_time": result.run_time,
        "total_time": result.total_time,
        "iterations": result.iterations,
        "sse": result.result["sse"]
    }

def benchmark_dataset_sizes():

    results = []

    for n in DATASET_SIZES:

        problem = KMeansProblem.generated(
            n_samples=n,
            k=K,
            n_features=N_FEATURES,
            n_clusters=K,
            seed=SEED
        )

        for repeat in range(1, REPEATS + 1):

            for mode in MODES:

                print(
                    f"Dataset: {n:,} | "
                    f"Mode: {mode} | "
                    f"Repeat: {repeat}/{REPEATS}",
                    flush=True
                )

                result = run_experiment(
                    problem,
                    mode,
                    N_WORKERS,
                    CHUNK_SIZE,
                    SCHEDULING
                )

                result["dataset_size"] = n
                result["k"] = K
                result["repeat"] = repeat

                results.append(result)

    return pd.DataFrame(results)

    results = []

    for n in DATASET_SIZES:

        problem = KMeansProblem.generated(
            n_samples=n,
            k=K,
            n_features=N_FEATURES,
            n_clusters=K,
            seed=SEED
        )

        for mode in MODES:

            for repeat in range(1, REPEATS + 1):

                print(
                    f"Dataset: {n:,} | "
                    f"Mode: {mode} | "
                    f"Repeat: {repeat}/{REPEATS}",
                    flush=True
                )

                result = run_experiment(
                    problem,
                    mode,
                    N_WORKERS,
                    CHUNK_SIZE,
                    SCHEDULING
                )

                result["dataset_size"] = n
                result["k"] = K
                result["repeat"] = repeat

                results.append(result)

    return pd.DataFrame(results)

def summarize_results(results):

    summary = results.groupby(
        ["dataset_size", "mode", "workers",
         "chunk_size", "scheduling", "k"],
        as_index=False
    ).agg(
        avg_setup_time=("setup_time", "mean"),
        avg_run_time=("run_time", "mean"),
        avg_total_time=("total_time", "mean"),
        std_run_time=("run_time", "std"),
        avg_iterations=("iterations", "mean"),
        avg_sse=("sse", "mean")
    )

    return summary

def calculate_metrics(summary):

    summary = summary.copy()

    sequential_times = summary[
        summary["mode"] == "sequential"
    ].set_index("dataset_size")["avg_run_time"]

    summary["sequential_time"] = summary[
        "dataset_size"
    ].map(sequential_times)

    summary["speedup"] = (
        summary["sequential_time"]
        / summary["avg_run_time"]
    )

    summary["efficiency"] = (
        summary["speedup"]
        / summary["workers"]
    ) * 100

    return summary


if __name__ == "__main__":

    output_dir = Path("results/kmeans/dataset_size")

    output_dir.mkdir(parents=True, exist_ok=True)

    raw_file = output_dir / "dataset_size_benchmark.csv"

    results = benchmark_dataset_sizes()

    results.to_csv(raw_file, index=False)

    summary = summarize_results(results)

    summary = calculate_metrics(summary)

    summary_file = output_dir / "dataset_size_summary.csv"

    summary.to_csv(summary_file, index=False)

    print(summary.to_string(index=False))