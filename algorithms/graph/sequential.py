try:
    from algorithms.graph.bfs import bfs
except ModuleNotFoundError:
    from bfs import bfs

def run_multiple_bfs(graph, sources):
    """
    Run BFS from multiple source nodes sequentially.
    """

    results = {}

    for source in sources:
        results[source] = bfs(graph, source)

    return results


if __name__ == "__main__":

    graph = {
        0: [1, 2],
        1: [0, 3],
        2: [0, 3],
        3: [1, 2]
    }

    sources = [0, 1, 2, 3]

    results = run_multiple_bfs(graph, sources)

    for source, distances in results.items():
        print(f"Source: {source}")
        print(f"Distances: {distances}")
        print()
