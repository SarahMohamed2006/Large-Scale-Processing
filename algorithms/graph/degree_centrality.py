
def degree_centrality(graph):

    num_nodes = len(graph)

    # Handle an empty graph or a graph with one node
    if num_nodes <= 1:
        return {node: 0.0 for node in graph}

    centrality = {}

    # Calculate centrality for every node
    for node in graph:

        degree = len(graph[node])

        centrality[node] = degree / (num_nodes - 1)

    return centrality


if __name__ == "__main__":

    graph = {
        0: [1, 2],
        1: [0, 2, 3],
        2: [0, 1, 3],
        3: [1, 2]
    }

    result = degree_centrality(graph)

    for node, value in result.items():
        print(f"Node {node}: {value:.4f}")
