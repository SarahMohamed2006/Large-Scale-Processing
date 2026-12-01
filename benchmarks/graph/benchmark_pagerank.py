
import csv
import os
import time

from algorithms.graph.graph_generator import generate_random_graph
from algorithms.graph.pagerank import pagerank
from algorithms.graph.multicore import run_pagerank_parallel
from algorithms.graph.distributed import run_pagerank_distributed


def measure_execution_time(function, *args, **kwargs):
    start = time.perf_counter()
    result = function(*args, **kwargs)
    end = time.perf_counter()

    return result, end - start


def calculate_average(times):
    return sum(times) / len(times)


def check_results(reference, actual, tolerance=1e-6):
    if reference.keys() != actual.keys():
        return False

    for node in reference:
        if abs(reference[node] - actual[node]) > tolerance:
            return False

    return True


def benchmark_pagerank():

    print("\n========== PAGERANK BENCHMARK ==========")

    num_nodes = 300
    num_runs = 3
    num_workers = 4

    damping = 0.85
    tolerance = 1e-6
    max_iterations = 50

    graph_types = {
        "Sparse": 900,
        "Medium": 3000,
        "Dense": 9000
    }

    all_results = []

    for graph_name, num_edges in graph_types.items():

        print(f"\n========== {graph_name} GRAPH ==========")

        graph = generate_random_graph(
            num_nodes,
            num_edges,
            directed=False,
            seed=42
        )

        density = (2 * num_edges) / (num_nodes * (num_nodes - 1))

        print(f"Nodes: {num_nodes}")
        print(f"Edges: {num_edges}")
        print(f"Density: {density * 100:.4f}%")
        print(f"Workers: {num_workers}")
        print(f"Maximum iterations: {max_iterations}")

        sequential_times = []
        multiprocessing_times = []
        distributed_times = []

        sequential_result = None

        # Sequential PageRank
        print("\nRunning Sequential PageRank...")

        for run in range(num_runs):

            result, elapsed = measure_execution_time(
                pagerank,
                graph,
                damping,
                tolerance,
                max_iterations
            )

            sequential_result = result
            sequential_times.append(elapsed)

            print(f"Run {run + 1}: {elapsed:.4f} seconds")

        # Multiprocessing PageRank
        print("\nRunning Multiprocessing PageRank...")

        for run in range(num_runs):

            result, elapsed = measure_execution_time(
                run_pagerank_parallel,
                graph,
                num_workers,
                damping,
                tolerance,
                max_iterations
            )

            if not check_results(sequential_result, result):
                raise AssertionError(
                    "Multiprocessing PageRank results do not match Sequential!"
                )

            multiprocessing_times.append(elapsed)

            print(f"Run {run + 1}: {elapsed:.4f} seconds")

        # Distributed PageRank
        print("\nRunning Distributed PageRank...")

        for run in range(num_runs):

            result, elapsed = measure_execution_time(
                run_pagerank_distributed,
                graph,
                num_workers,
                damping,
                tolerance,
                max_iterations
            )

            if not check_results(sequential_result, result):
                raise AssertionError(
                    "Distributed PageRank results do not match Sequential!"
                )

            distributed_times.append(elapsed)

            print(f"Run {run + 1}: {elapsed:.4f} seconds")

        # Calculate averages
        sequential_avg = calculate_average(sequential_times)
        multiprocessing_avg = calculate_average(multiprocessing_times)
        distributed_avg = calculate_average(distributed_times)

        # Calculate speedup
        mp_speedup = sequential_avg / multiprocessing_avg
        dask_speedup = sequential_avg / distributed_avg

        # Calculate efficiency
        mp_efficiency = mp_speedup / num_workers
        dask_efficiency = dask_speedup / num_workers

        print("\n========== RESULTS ==========")

        print(
            f"Sequential: Average={sequential_avg:.4f}s, "
            f"Speedup=1.0000, Efficiency=1.0000"
        )

        print(
            f"Multiprocessing: Average={multiprocessing_avg:.4f}s, "
            f"Speedup={mp_speedup:.4f}, "
            f"Efficiency={mp_efficiency:.4f}"
        )

        print(
            f"Distributed: Average={distributed_avg:.4f}s, "
            f"Speedup={dask_speedup:.4f}, "
            f"Efficiency={dask_efficiency:.4f}"
        )

        # Store results
        results = [
            ("Sequential", sequential_avg, 1.0, 1.0),
            ("Multiprocessing", multiprocessing_avg,
             mp_speedup, mp_efficiency),
            ("Distributed", distributed_avg,
             dask_speedup, dask_efficiency)
        ]

        for mode, avg_time, speedup, efficiency in results:

            all_results.append({
                "graph_type": graph_name,
                "nodes": num_nodes,
                "edges": num_edges,
                "density": density,
                "mode": mode,
                "workers": 1 if mode == "Sequential" else num_workers,
                "average_time": avg_time,
                "speedup": speedup,
                "efficiency": efficiency
            })

    # Save results to CSV
    os.makedirs("results/graph", exist_ok=True)

    output_file = "results/graph/pagerank_density.csv"

    with open(output_file, "w", newline="") as file:

        fieldnames = [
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

        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(all_results)

    print("\n========== FINAL PAGERANK RESULTS ==========")

    for result in all_results:

        print(
            f"{result['graph_type']:8} | "
            f"{result['mode']:15} | "
            f"Time: {result['average_time']:.4f}s | "
            f"Speedup: {result['speedup']:.4f} | "
            f"Efficiency: {result['efficiency']:.4f}"
        )

    print(f"\nResults saved to: {output_file}")
    print("\nAll PageRank results are correct!")


if __name__ == "__main__":
    benchmark_pagerank()
