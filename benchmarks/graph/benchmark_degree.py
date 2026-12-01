
import time
import statistics
import csv
import os

from algorithms.graph.graph_generator import generate_random_graph
from algorithms.graph.degree_centrality import degree_centrality
from algorithms.graph.multicore import run_degree_centrality_parallel
from algorithms.graph.distributed import run_degree_centrality_distributed


def measure_execution_time(function, *args, **kwargs):
    start_time = time.perf_counter()
    result = function(*args, **kwargs)
    end_time = time.perf_counter()

    return result, end_time - start_time


def benchmark_degree():

    num_nodes = 2000
    num_runs = 3
    num_workers = 4

    edge_counts = {
        "Sparse": 2000,
        "Medium": 10000,
        "Dense": 50000
    }

    results = []

    print("\n========== DEGREE CENTRALITY BENCHMARK ==========")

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
        print(f"Workers: {num_workers}")

        # Sequential
        print("\nRunning Sequential Degree Centrality...")

        sequential_times = []

        for run in range(num_runs):

            result, elapsed = measure_execution_time(
                degree_centrality,
                graph
            )

            sequential_times.append(elapsed)

            if run == 0:
                sequential_result = result

            print(f"Run {run + 1}: {elapsed:.4f} seconds")

        sequential_avg = statistics.mean(sequential_times)

        # Multiprocessing
        print("\nRunning Multiprocessing Degree Centrality...")

        parallel_times = []

        for run in range(num_runs):

            result, elapsed = measure_execution_time(
                run_degree_centrality_parallel,
                graph,
                num_workers=num_workers
            )

            parallel_times.append(elapsed)

            if result.keys() != sequential_result.keys():
                raise AssertionError("Multiprocessing returned different nodes!")

            for node in sequential_result:
                if abs(result[node] - sequential_result[node]) > 1e-9:
                    raise AssertionError(
                        "Multiprocessing Degree Centrality is incorrect!"
                    )

            print(f"Run {run + 1}: {elapsed:.4f} seconds")

        parallel_avg = statistics.mean(parallel_times)

        # Dask Distributed
        print("\nRunning Distributed Degree Centrality...")

        distributed_times = []

        for run in range(num_runs):

            result, elapsed = measure_execution_time(
                run_degree_centrality_distributed,
                graph,
                num_workers=num_workers
            )

            distributed_times.append(elapsed)

            if result.keys() != sequential_result.keys():
                raise AssertionError("Dask returned different nodes!")

            for node in sequential_result:
                if abs(result[node] - sequential_result[node]) > 1e-9:
                    raise AssertionError(
                        "Distributed Degree Centrality is incorrect!"
                    )

            print(f"Run {run + 1}: {elapsed:.4f} seconds")

        distributed_avg = statistics.mean(distributed_times)

        # Calculate performance metrics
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

    # Save results to CSV
    os.makedirs("results/graph", exist_ok=True)

    csv_path = "results/graph/degree_density.csv"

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

    print("\n========== FINAL DEGREE CENTRALITY RESULTS ==========")

    for row in results:
        print(
            f"{row['graph_type']:8} | "
            f"{row['mode']:15} | "
            f"Time: {row['average_time']:.4f}s | "
            f"Speedup: {row['speedup']:.4f} | "
            f"Efficiency: {row['efficiency']:.4f}"
        )

    print(f"\nResults saved to: {csv_path}")
    print("\nAll Degree Centrality results are correct!")


if __name__ == "__main__":
    benchmark_degree()
