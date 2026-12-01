
import time
import statistics
import csv
import os

from algorithms.graph.graph_generator import generate_random_graph
from algorithms.graph.sequential import run_multiple_bfs
from algorithms.graph.multicore import run_multiple_bfs_parallel
from algorithms.graph.distributed import run_multiple_bfs_distributed


def measure_execution_time(function, *args, **kwargs):
    start_time = time.perf_counter()
    result = function(*args, **kwargs)
    end_time = time.perf_counter()

    return result, end_time - start_time


def benchmark_density():

    num_nodes = 2000
    sources = list(range(50))
    num_workers = 4
    num_runs = 3

    # Different graph densities
    edge_counts = {
        "Sparse": 2000,
        "Medium": 10000,
        "Dense": 50000
    }

    results = []

    print("\n========== BFS GRAPH DENSITY EXPERIMENT ==========")

    for graph_type, num_edges in edge_counts.items():

        print(f"\n========== {graph_type} GRAPH ==========")

        # Generate graph outside timing
        graph = generate_random_graph(
            num_nodes,
            num_edges,
            directed=False,
            seed=42
        )

        density = (2 * num_edges) / (num_nodes * (num_nodes - 1))

        print(f"Nodes: {num_nodes}")
        print(f"Edges: {num_edges}")
        print(f"Density: {density:.4%}")

        # Sequential
        sequential_times = []

        print("\nRunning Sequential BFS...")

        for run in range(num_runs):
            result, elapsed = measure_execution_time(
                run_multiple_bfs,
                graph,
                sources
            )

            sequential_times.append(elapsed)

            if run == 0:
                sequential_result = result

            print(f"Run {run + 1}: {elapsed:.4f} seconds")

        sequential_avg = statistics.mean(sequential_times)

        # Multiprocessing
        parallel_times = []

        print("\nRunning Multiprocessing BFS...")

        for run in range(num_runs):
            result, elapsed = measure_execution_time(
                run_multiple_bfs_parallel,
                graph,
                sources,
                num_workers=num_workers
            )

            parallel_times.append(elapsed)

            if result != sequential_result:
                raise AssertionError(
                    "Multiprocessing BFS results are incorrect!"
                )

            print(f"Run {run + 1}: {elapsed:.4f} seconds")

        parallel_avg = statistics.mean(parallel_times)

        # Dask
        distributed_times = []

        print("\nRunning Distributed BFS...")

        for run in range(num_runs):
            result, elapsed = measure_execution_time(
                run_multiple_bfs_distributed,
                graph,
                sources,
                num_workers=num_workers
            )

            distributed_times.append(elapsed)

            if result != sequential_result:
                raise AssertionError(
                    "Distributed BFS results are incorrect!"
                )

            print(f"Run {run + 1}: {elapsed:.4f} seconds")

        distributed_avg = statistics.mean(distributed_times)

        # Calculate metrics
        configurations = [
            ("Sequential", 1, sequential_avg),
            ("Multiprocessing", num_workers, parallel_avg),
            ("Distributed", num_workers, distributed_avg)
        ]

        for mode, workers, avg_time in configurations:

            speedup = sequential_avg / avg_time
            efficiency = speedup / workers

            results.append({
                "graph_type": graph_type,
                "nodes": num_nodes,
                "edges": num_edges,
                "density": density,
                "mode": mode,
                "workers": workers,
                "average_time": avg_time,
                "speedup": speedup,
                "efficiency": efficiency
            })

            print(
                f"\n{mode}: "
                f"Average={avg_time:.4f}s, "
                f"Speedup={speedup:.4f}, "
                f"Efficiency={efficiency:.4f}"
            )

    # Save CSV
    os.makedirs("results/graph", exist_ok=True)

    csv_path = "results/graph/bfs_density.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "graph_type",
                "nodes",
                "edges",
                "density",
                "mode",
                "workers",
                "average_time",
                "speedup",
                "efficiency"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n========== FINAL DENSITY RESULTS ==========")

    for row in results:
        print(
            f"{row['graph_type']:8} | "
            f"{row['mode']:15} | "
            f"Time: {row['average_time']:.4f}s | "
            f"Speedup: {row['speedup']:.4f}"
        )

    print(f"\nResults saved to: {csv_path}")
    print("\nAll BFS results are correct!")


if __name__ == "__main__":
    benchmark_density()
