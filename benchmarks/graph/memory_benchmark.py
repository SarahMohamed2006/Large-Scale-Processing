
import csv
import os
import time
import threading
import psutil

from algorithms.graph.graph_generator import generate_random_graph
from algorithms.graph.sequential import run_multiple_bfs
from algorithms.graph.multicore import run_multiple_bfs_parallel
from algorithms.graph.distributed import run_multiple_bfs_distributed


def measure_memory(function, *args, **kwargs):
    process = psutil.Process(os.getpid())

    peak_memory = 0
    running = True

    def monitor_memory():
        nonlocal peak_memory

        while running:
            try:
                total_memory = process.memory_info().rss

                for child in process.children(recursive=True):
                    try:
                        total_memory += child.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass

                peak_memory = max(peak_memory, total_memory)

            except psutil.NoSuchProcess:
                pass

            time.sleep(0.01)

    initial_memory = process.memory_info().rss

    monitor = threading.Thread(target=monitor_memory)
    monitor.start()

    try:
        result = function(*args, **kwargs)
    finally:
        running = False
        monitor.join()

    final_memory = process.memory_info().rss

    peak_memory = max(peak_memory, initial_memory, final_memory)

    return result, peak_memory / (1024 * 1024)


def benchmark_memory():

    print("\n========== GRAPH MEMORY BENCHMARK ==========")

    num_nodes = 5000
    num_edges = 30000
    num_workers = 4
    sources = list(range(100))

    graph = generate_random_graph(
        num_nodes,
        num_edges,
        directed=False,
        seed=42
    )

    modes = [
        ("Sequential", run_multiple_bfs, (graph, sources), {}),
        (
            "Multiprocessing",
            run_multiple_bfs_parallel,
            (graph, sources),
            {"num_workers": num_workers}
        ),
        (
            "Distributed",
            run_multiple_bfs_distributed,
            (graph, sources),
            {"num_workers": num_workers}
        )
    ]

    results = []

    for mode, function, args, kwargs in modes:

        print(f"\nRunning {mode} BFS...")

        result, peak_memory = measure_memory(
            function,
            *args,
            **kwargs
        )

        print(f"Peak total memory: {peak_memory:.2f} MB")

        results.append({
            "algorithm": "BFS",
            "mode": mode,
            "nodes": num_nodes,
            "edges": num_edges,
            "workers": 1 if mode == "Sequential" else num_workers,
            "peak_total_memory_mb": peak_memory
        })

    os.makedirs("results/graph", exist_ok=True)

    output_file = "results/graph/memory_usage.csv"

    with open(output_file, "w", newline="") as file:

        fieldnames = [
            "algorithm",
            "mode",
            "nodes",
            "edges",
            "workers",
            "peak_total_memory_mb"
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\n========== MEMORY RESULTS ==========")

    for result in results:
        print(
            f"{result['mode']:15} | "
            f"Peak Memory: {result['peak_total_memory_mb']:.2f} MB"
        )

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    benchmark_memory()
