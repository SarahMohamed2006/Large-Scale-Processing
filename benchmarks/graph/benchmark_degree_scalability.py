
import time
import csv
import os

from algorithms.graph.degree_centrality import degree_centrality
from algorithms.graph.multicore import run_degree_centrality_parallel
from algorithms.graph.distributed import run_degree_centrality_distributed

from algorithms.graph.graph_generator import generate_random_graph


def average_time(function, runs=3):
    times = []

    result = None

    for run in range(runs):
        start = time.perf_counter()
        result = function()
        end = time.perf_counter()

        elapsed = end - start
        times.append(elapsed)

        print(f"Run {run + 1}: {elapsed:.4f} seconds")

    return sum(times) / len(times), result


def main():
    graph_sizes = [
        (300, 900),
        (1000, 5000),
        (2000, 15000)
    ]

    workers = 4
    runs = 3

    os.makedirs("results/graph", exist_ok=True)

    results = []

    for num_nodes, num_edges in graph_sizes:

        print("\n====================================")
        print(f"Graph: {num_nodes} nodes, {num_edges} edges")
        print("====================================")

        graph = generate_random_graph(
            num_nodes=num_nodes,
            num_edges=num_edges,
            directed=False,
            seed=42
        )

        density = (2 * num_edges) / (num_nodes * (num_nodes - 1))

        print(f"Density: {density * 100:.4f}%")

        print("\nSequential:")
        seq_time, seq_result = average_time(
            lambda: degree_centrality(graph),
            runs
        )

        print("\nMultiprocessing:")
        mp_time, mp_result = average_time(
            lambda: run_degree_centrality_parallel(
                graph,
                num_workers=workers
            ),
            runs
        )

        print("\nDask:")
        dask_time, dask_result = average_time(
            lambda: run_degree_centrality_distributed(
                graph,
                num_workers=workers
            ),
            runs
        )

        # Correctness validation
        assert seq_result == mp_result
        assert seq_result == dask_result

        print("\nAll results are correct!")

        configurations = [
            ("Sequential", 1, seq_time),
            ("Multiprocessing", workers, mp_time),
            ("Dask", workers, dask_time)
        ]

        for mode, worker_count, avg_time in configurations:

            speedup = seq_time / avg_time
            efficiency = speedup / worker_count

            results.append({
                "Nodes": num_nodes,
                "Edges": num_edges,
                "Density": density,
                "Mode": mode,
                "Workers": worker_count,
                "Average Time": avg_time,
                "Speedup": speedup,
                "Efficiency": efficiency
            })

            print(
                f"{mode}: "
                f"Time={avg_time:.4f}s, "
                f"Speedup={speedup:.4f}, "
                f"Efficiency={efficiency:.4f}"
            )

    output_file = "results/graph/degree_scalability.csv"

    with open(output_file, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    main()
