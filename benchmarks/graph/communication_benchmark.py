
import csv
import os
import pickle

from algorithms.graph.graph_generator import generate_random_graph
from algorithms.graph.bfs import bfs


def get_size_mb(data):
    return len(pickle.dumps(data)) / (1024 * 1024)


def create_chunks(items, num_workers):
    return [
        items[i::num_workers]
        for i in range(num_workers)
    ]


def measure_bfs(graph, num_workers):
    sources = list(range(min(50, len(graph))))
    chunks = create_chunks(sources, num_workers)

    sent_mb = 0
    received_mb = 0

    for chunk in chunks:
        if not chunk:
            continue

        # Data sent to one worker
        task = (graph, chunk)
        sent_mb += get_size_mb(task)

        # Simulate the worker's returned results
        worker_result = {
            source: bfs(graph, source)
            for source in chunk
        }

        received_mb += get_size_mb(worker_result)

    return sent_mb, received_mb


def measure_degree(graph, num_workers):
    nodes = list(graph.keys())
    chunks = create_chunks(nodes, num_workers)

    sent_mb = 0
    received_mb = 0

    num_nodes = len(graph)

    for chunk in chunks:
        if not chunk:
            continue

        # Data sent to one worker
        task = (graph, chunk)
        sent_mb += get_size_mb(task)

        # Simulate the worker's returned results
        if num_nodes <= 1:
            worker_result = {
                node: 0.0 for node in chunk
            }
        else:
            worker_result = {
                node: len(graph[node]) / (num_nodes - 1)
                for node in chunk
            }

        received_mb += get_size_mb(worker_result)

    return sent_mb, received_mb


def measure_pagerank(graph, num_workers, damping=0.85,
                     tolerance=1e-6, max_iterations=100):

    num_nodes = len(graph)

    if num_nodes == 0:
        return 0, 0, 0

    rank = {
        node: 1 / num_nodes
        for node in graph
    }

    chunks = create_chunks(list(graph.keys()), num_workers)

    total_sent_mb = 0
    total_received_mb = 0
    iterations = 0

    for iteration in range(max_iterations):

        dangling_sum = sum(
            rank[node]
            for node in graph
            if len(graph[node]) == 0
        )

        partial_results = []

        for chunk in chunks:
            if not chunk:
                continue

            # Data sent to one worker
            task = (graph, chunk, rank)
            total_sent_mb += get_size_mb(task)

            # Simulate the worker's contribution calculation
            contributions = {
                node: 0.0 for node in graph
            }

            for node in chunk:
                neighbors = graph[node]

                if not neighbors:
                    continue

                contribution = rank[node] / len(neighbors)

                for neighbor in neighbors:
                    contributions[neighbor] += contribution

            # Data returned by this worker
            total_received_mb += get_size_mb(contributions)

            partial_results.append(contributions)

        # Main process combines worker results
        new_rank = {
            node: (1 - damping) / num_nodes
            + damping * dangling_sum / num_nodes
            for node in graph
        }

        for partial in partial_results:
            for node in graph:
                new_rank[node] += damping * partial[node]

        difference = max(
            abs(new_rank[node] - rank[node])
            for node in graph
        )

        rank = new_rank
        iterations += 1

        if difference < tolerance:
            break

    return iterations, total_sent_mb, total_received_mb


def benchmark_communication():

    print("\n========== GRAPH COMMUNICATION BENCHMARK ==========")

    num_nodes = 300
    num_edges = 3000
    num_workers = 4

    graph = generate_random_graph(
        num_nodes,
        num_edges,
        directed=False,
        seed=42
    )

    graph_size = get_size_mb(graph)

    print(f"\nNodes: {num_nodes}")
    print(f"Edges: {num_edges}")
    print(f"Workers: {num_workers}")
    print(f"Graph serialized size: {graph_size:.4f} MB")

    results = []

    # BFS
    bfs_sent, bfs_received = measure_bfs(
        graph, num_workers
    )

    results.append({
        "algorithm": "BFS",
        "iterations": 1,
        "input_mb": bfs_sent,
        "output_mb": bfs_received,
        "total_communication_mb": bfs_sent + bfs_received
    })

    # Degree Centrality
    degree_sent, degree_received = measure_degree(
        graph, num_workers
    )

    results.append({
        "algorithm": "Degree Centrality",
        "iterations": 1,
        "input_mb": degree_sent,
        "output_mb": degree_received,
        "total_communication_mb": degree_sent + degree_received
    })

    # PageRank
    iterations, pagerank_sent, pagerank_received = (
        measure_pagerank(graph, num_workers)
    )

    results.append({
        "algorithm": "PageRank",
        "iterations": iterations,
        "input_mb": pagerank_sent,
        "output_mb": pagerank_received,
        "total_communication_mb": (
            pagerank_sent + pagerank_received
        )
    })

    print("\n========== RESULTS ==========")

    for result in results:
        print(f"\n{result['algorithm']}")
        print(f"Iterations: {result['iterations']}")
        print(f"Input transferred: {result['input_mb']:.4f} MB")
        print(f"Output transferred: {result['output_mb']:.4f} MB")
        print(
            "Total communication: "
            f"{result['total_communication_mb']:.4f} MB"
        )

    os.makedirs("results/graph", exist_ok=True)

    output_file = "results/graph/communication_overhead.csv"

    with open(output_file, "w", newline="") as file:

        fieldnames = [
            "algorithm",
            "iterations",
            "input_mb",
            "output_mb",
            "total_communication_mb"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    benchmark_communication()
