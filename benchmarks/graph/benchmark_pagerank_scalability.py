
import csv
import os
import time

from algorithms.graph.graph_generator import generate_random_graph
from algorithms.graph.pagerank import pagerank
from algorithms.graph.multicore import run_pagerank_parallel
from algorithms.graph.distributed import run_pagerank_distributed


def measure_time(function, *args, **kwargs):
    start = time.perf_counter()
    result = function(*args, **kwargs)
    elapsed = time.perf_counter() - start

    return result, elapsed


def calculate_average(times):
    return sum(times) / len(times)


def results_match(reference, actual, tolerance=1e-6):

    if reference.keys() != actual.keys():
        return False

    for node in reference:
        if abs(reference[node] - actual[node]) > tolerance:
            return False

    return True


def benchmark_pagerank_scalability():

    print("\n========== PAGERANK SCALABILITY BENCHMARK ==========")

    graph_sizes = {
        "Small": (300, 900),
        "Medium": (1000, 5000),
        "Large": (2000, 15000)
    }

    num_workers = 4
    num_runs = 3

    damping = 0.85
    tolerance = 1e-6
    max_iterations = 50

    all_results = []

    for graph_name, (num_nodes, num_edges) in graph_sizes.items():

        print(f"\n========== {graph_name} GRAPH ==========")

        graph = generate_random_graph(
            num_nodes,
            num_edges,
            directed=False,
            seed=42
        )

        density = (
            2 * num_edges
        ) / (
            num_nodes * (num_nodes - 1)
        )

        print(f"Nodes: {num_nodes}")
        print(f"Edges: {num_edges}")
        print(f"Density: {density * 100:.4f}%")
        print(f"Workers: {num_workers}")

        modes = [
            ("Sequential", pagerank, {}),
            (
                "Multiprocessing",
                run_pagerank_parallel,
                {"num_workers": num_workers}
            ),
            (
                "Distributed",
                run_pagerank_distributed,
                {"num_workers": num_workers}
            )
        ]

        reference_result = None

        for mode, function, extra_kwargs in modes:

            print(f"\nRunning {mode} PageRank...")

            times = []

            for run in range(num_runs):

                if mode == "Sequential":

                    result, elapsed = measure_time(
                        function,
                        graph,
                        damping,
                        tolerance,
                        max_iterations
                    )

                    reference_result = result

                else:

                    result, elapsed = measure_time(
                        function,
                        graph,
                        **extra_kwargs,
                        damping=damping,
                        tolerance=tolerance,
                        max_iterations=max_iterations
                    )

                    if not results_match(reference_result, result):
                        raise AssertionError(
                            f"{mode} results do not match Sequential!"
                        )

                times.append(elapsed)

                print(f"Run {run + 1}: {elapsed:.4f} seconds")

            average_time = calculate_average(times)

            if mode == "Sequential":
                speedup = 1.0
                efficiency = 1.0
            else:
                sequential_avg = next(
                    item["average_time"]
                    for item in all_results
                    if item["graph_type"] == graph_name
                    and item["mode"] == "Sequential"
                )

                speedup = sequential_avg / average_time
                efficiency = speedup / num_workers

            print(f"Average time: {average_time:.4f} seconds")
            print(f"Speedup: {speedup:.4f}")
            print(f"Efficiency: {efficiency:.4f}")

            all_results.append({
                "graph_type": graph_name,
                "nodes": num_nodes,
                "edges": num_edges,
                "density": density,
                "mode": mode,
                "workers": 1 if mode == "Sequential" else num_workers,
                "average_time": average_time,
                "speedup": speedup,
                "efficiency": efficiency
            })

    os.makedirs("results/graph", exist_ok=True)

    output_file = "results/graph/pagerank_scalability.csv"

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

    print("\n========== FINAL SCALABILITY RESULTS ==========")

    for item in all_results:

        print(
            f"{item['graph_type']:8} | "
            f"{item['mode']:15} | "
            f"Time: {item['average_time']:.4f}s | "
            f"Speedup: {item['speedup']:.4f} | "
            f"Efficiency: {item['efficiency']:.4f}"
        )

    print(f"\nResults saved to: {output_file}")
    print("\nAll PageRank scalability results are correct!")


if __name__ == "__main__":
    benchmark_pagerank_scalability()
