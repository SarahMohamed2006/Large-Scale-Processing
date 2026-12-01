
from concurrent.futures import ProcessPoolExecutor
from algorithms.graph.degree_centrality import degree_centrality

try:
    from algorithms.graph.bfs import bfs
except ModuleNotFoundError:
    from bfs import bfs

def run_bfs_task(task):
    """
    Execute one BFS task in a separate process.
    """
    graph, source = task
    return source, bfs(graph, source)


def run_multiple_bfs_parallel(graph, sources, num_workers=4):
    """
    Run BFS from multiple sources using multiprocessing.
    """

    if num_workers <= 0:
        raise ValueError("Number of workers must be positive")

    results = {}

    # Prepare one task for each source
    tasks = [(graph, source) for source in sources]

    # Create a pool of worker processes
    with ProcessPoolExecutor(max_workers=num_workers) as executor:

        # Execute tasks in parallel
        for source, distances in executor.map(run_bfs_task, tasks):
            results[source] = distances

    return results

def calculate_degree_chunk(task):
    """
    Calculate degree centrality for a chunk of nodes.
    """
    graph, nodes, num_nodes = task

    results = {}

    for node in nodes:
        degree = len(graph[node])

        if num_nodes <= 1:
            results[node] = 0.0
        else:
            results[node] = degree / (num_nodes - 1)

    return results


def run_degree_centrality_parallel(graph, num_workers=4):

    if num_workers <= 0:
        raise ValueError("Number of workers must be positive")

    num_nodes = len(graph)

    if num_nodes == 0:
        return {}

    # Divide nodes into chunks
    nodes = list(graph.keys())

    chunks = [
        nodes[i::num_workers]
        for i in range(num_workers)
    ]

    # Create one task for each non-empty chunk
    tasks = [
        (graph, chunk, num_nodes)
        for chunk in chunks
        if chunk
    ]

    results = {}

    with ProcessPoolExecutor(max_workers=num_workers) as executor:

        for partial_result in executor.map(calculate_degree_chunk, tasks):
            results.update(partial_result)

    return results



if __name__ == "__main__":

    graph = {
        0: [1, 2],
        1: [0, 2, 3],
        2: [0, 1, 3],
        3: [1, 2]
    }

    sources = [0, 1, 2, 3]

    results = run_multiple_bfs_parallel(
        graph,
        sources,
        num_workers=4
    )

    for source, distances in results.items():
        print(f"Source: {source}")
        print(f"Distances: {distances}")
        print()
