try:
    from algorithms.graph.degree_centrality import degree_centrality
except ModuleNotFoundError:
    from degree_centrality import degree_centrality
try:
    from algorithms.graph.bfs import bfs
except ModuleNotFoundError:
    from bfs import bfs

from dask.distributed import Client


def run_bfs_task(task):
    """
    Run BFS for a group of source nodes.
    """
    graph, sources = task

    results = {}

    for source in sources:
        results[source] = bfs(graph, source)

    return results


def run_multiple_bfs_distributed(graph, sources, num_workers=4):
    """
    Run BFS from multiple sources using Dask Distributed.
    """

    if num_workers <= 0:
        raise ValueError("Number of workers must be positive")

    if not sources:
        return {}

    # Divide source nodes into chunks
    chunks = [
        sources[i::num_workers]
        for i in range(num_workers)
    ]

    chunks = [chunk for chunk in chunks if chunk]
    actual_workers = min(num_workers, len(chunks))

    # Start Dask client and workers
    with Client(
        processes=True,
        n_workers=actual_workers,
        threads_per_worker=1
    ) as client:

        # Submit tasks to workers
        futures = [
            client.submit(run_bfs_task, (graph, chunk))
            for chunk in chunks
        ]

        # Collect results
        partial_results = client.gather(futures)

    # Combine results
    results = {}

    for partial_result in partial_results:
        results.update(partial_result)

    return results


def calculate_degree_chunk(task):
    """
    Calculate degree centrality for a chunk of nodes.
    """
    graph, nodes_chunk, num_nodes = task

    results = {}

    for node in nodes_chunk:

        degree = len(graph[node])

        if num_nodes <= 1:
            results[node] = 0.0
        else:
            results[node] = degree / (num_nodes - 1)

    return results


def run_degree_centrality_distributed(graph, num_workers=4):

    if num_workers <= 0:
        raise ValueError("Number of workers must be positive")

    num_nodes = len(graph)

    if num_nodes == 0:
        return {}

    nodes = list(graph.keys())

    # Divide nodes into chunks
    chunks = [
        nodes[i::num_workers]
        for i in range(num_workers)
    ]

    chunks = [chunk for chunk in chunks if chunk]

    actual_workers = min(num_workers, num_nodes)

    with Client(
        processes=True,
        n_workers=actual_workers,
        threads_per_worker=1
    ) as client:

        futures = [
            client.submit(
                calculate_degree_chunk,
                (graph, chunk, num_nodes)
            )
            for chunk in chunks
        ]

        partial_results = client.gather(futures)

    results = {}

    for partial_result in partial_results:
        results.update(partial_result)

    return results

def calculate_pagerank_chunk(task):
    """
    Calculate PageRank contributions for a chunk of source nodes.
    """

    graph, nodes_chunk, current_rank = task

    contributions = {
        node: 0.0
        for node in graph
    }

    for node in nodes_chunk:

        neighbors = graph[node]

        # Dangling nodes are handled by the main process
        if len(neighbors) == 0:
            continue

        contribution = current_rank[node] / len(neighbors)

        for neighbor in neighbors:
            contributions[neighbor] += contribution

    return contributions


def calculate_pagerank_chunk(task):
    """
    Calculate PageRank contributions for a chunk of source nodes.
    """

    graph, nodes_chunk, current_rank = task

    contributions = {
        node: 0.0
        for node in graph
    }

    for node in nodes_chunk:
        neighbors = graph[node]

        # Dangling nodes are handled by the main process
        if len(neighbors) == 0:
            continue

        contribution = current_rank[node] / len(neighbors)

        for neighbor in neighbors:
            contributions[neighbor] += contribution

    return contributions


def run_pagerank_distributed(
    graph,
    num_workers=4,
    damping=0.85,
    tolerance=1e-6,
    max_iterations=100
):
    """
    Run PageRank using Dask distributed workers.
    """

    num_nodes = len(graph)

    if num_nodes == 0:
        return {}

    if num_workers <= 0:
        raise ValueError("Number of workers must be positive")

    if not 0 <= damping <= 1:
        raise ValueError("Damping must be between 0 and 1")

    if tolerance <= 0:
        raise ValueError("Tolerance must be positive")

    if max_iterations <= 0:
        raise ValueError("Maximum iterations must be positive")

    # Initialize ranks equally
    rank = {
        node: 1 / num_nodes
        for node in graph
    }

    nodes = list(graph.keys())

    # Divide nodes into chunks
    chunks = [
        nodes[i::num_workers]
        for i in range(num_workers)
    ]

    # Remove empty chunks
    chunks = [chunk for chunk in chunks if chunk]

    # Avoid creating unnecessary workers
    actual_workers = min(num_workers, len(chunks))

    with Client(
        processes=True,
        n_workers=actual_workers,
        threads_per_worker=1
    ) as client:

        for iteration in range(max_iterations):

            # Calculate total rank of dangling nodes
            dangling_sum = sum(
                rank[node]
                for node in graph
                if len(graph[node]) == 0
            )

            # Prepare tasks for workers
            tasks = [
                (graph, chunk, rank)
                for chunk in chunks
            ]

            # Execute tasks using Dask
            futures = [
                client.submit(calculate_pagerank_chunk, task)
                for task in tasks
            ]

            partial_results = client.gather(futures)

            # Initialize new ranks
            new_rank = {
                node: (1 - damping) / num_nodes
                       + damping * dangling_sum / num_nodes
                for node in graph
            }

            # Combine contributions from all workers
            for partial_result in partial_results:

                for node, contribution in partial_result.items():
                    new_rank[node] += damping * contribution

            # Check convergence
            difference = max(
                abs(new_rank[node] - rank[node])
                for node in graph
            )

            rank = new_rank

            if difference < tolerance:
                break

    return rank




if __name__ == "__main__":

    graph = {
        0: [1, 2],
        1: [2],
        2: [0],
        3: [2]
    }

    result = run_pagerank_distributed(
        graph,
        num_workers=2
    )

    print("Distributed PageRank:")
    print(result)