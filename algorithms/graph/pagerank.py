
def pagerank(graph, damping=0.85, tolerance=1e-6, max_iterations=100):

    num_nodes = len(graph)

    if num_nodes == 0:
        return {}

    # Initialize all nodes with equal rank
    rank = {
        node: 1 / num_nodes
        for node in graph
    }

    for iteration in range(max_iterations):

        # Calculate total rank from dangling nodes
        dangling_sum = sum(
            rank[node]
            for node in graph
            if len(graph[node]) == 0
        )

        # Initialize new ranks
        new_rank = {
            node: (1 - damping) / num_nodes
                   + damping * dangling_sum / num_nodes
            for node in graph
        }

        # Distribute rank through outgoing links
        for node in graph:

            neighbors = graph[node]

            if len(neighbors) == 0:
                continue

            contribution = rank[node] / len(neighbors)

            for neighbor in neighbors:
                new_rank[neighbor] += damping * contribution

        # Calculate the maximum difference
        difference = max(
            abs(new_rank[node] - rank[node])
            for node in graph
        )

        rank = new_rank

        # Stop if values have converged
        if difference < tolerance:
            break

    return rank


if __name__ == "__main__":

    graph = {
        0: [1, 2],
        1: [2],
        2: [0]
    }

    result = pagerank(graph)

    for node, value in result.items():
        print(f"Node {node}: {value:.6f}")
