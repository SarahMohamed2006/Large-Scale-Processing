from pathlib import Path
import pandas as pd

from engine.engine import Engine
from problems.kmeans_problem import KMeansProblem
from datasets.kmeans_data import generate_dataset

DATASET_SIZE = 100_000
N_FEATURES = 2
N_CLUSTERS = 3

K_VALUES = [3, 5, 10]

WORKERS = 3
CHUNK_SIZE = 10_000
SCHEDULING = "dynamic"

MODES = ["sequential", "multicore", "dask"]

REPEATS = 3
SEED = 42
MAX_ITER = 1000

def run_single_experiment(engine, problem, mode):

    result = engine.run(
        problem,
        mode,
        WORKERS,
        CHUNK_SIZE,
        SCHEDULING,
        max_iter=MAX_ITER
    )

    return {
        "mode": mode,
        "workers": 1 if mode == "sequential" else WORKERS,
        "chunk_size": CHUNK_SIZE,
        "scheduling": SCHEDULING,
        "setup_time": result.setup_time,
        "run_time": result.run_time,
        "total_time": result.total_time,
        "iterations": result.iterations,
        "sse": result.result["sse"],
        "dataset_size": len(problem.data),
        "k": problem.k
    }

def run_benchmark():

    engine = Engine()

    data = generate_dataset(
        n_samples=DATASET_SIZE,
        n_features=N_FEATURES,
        n_clusters=N_CLUSTERS,
        seed=SEED
    )

    records = []

    for k in K_VALUES:

        problem = KMeansProblem(
            data=data,
            k=k,
            seed=SEED
        )

        for mode in MODES:

            for repeat in range(1, REPEATS + 1):

                record = run_single_experiment(
                    engine,
                    problem,
                    mode
                )

                record["repeat"] = repeat

                records.append(record)

                print(f"K={k}, Mode={mode}, Repeat={repeat}")

    return pd.DataFrame(records)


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

    sequential_times = (
        summary[summary["mode"] == "sequential"]
        [["dataset_size", "k", "avg_run_time"]]
        .rename(columns={"avg_run_time": "sequential_time"})
    )

    summary = summary.merge(
        sequential_times,
        on=["dataset_size", "k"],
        how="left"
    )

    summary["speedup"] = (
        summary["sequential_time"] / summary["avg_run_time"]
    )

    summary["efficiency"] = (
        summary["speedup"] / summary["workers"]
    ) * 100

    return summary


def main():

    output_dir = Path("results/kmeans/k_values")

    output_dir.mkdir(parents=True, exist_ok=True)

    results = run_benchmark()

    results.to_csv(
        output_dir / "k_values_benchmark.csv",
        index=False
    )

    summary = summarize_results(results)

    summary.to_csv(
        output_dir / "k_values_summary.csv",
        index=False
    )

    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()