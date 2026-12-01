import random


def generate_random_graph(num_nodes, num_edges, directed=False, seed=None):

    # Check that the input is valid
    if num_nodes < 0:
        raise ValueError("Number of nodes cannot be negative")

    if num_edges < 0:
        raise ValueError("Number of edges cannot be negative")

    # Calculate the maximum possible number of edges
    if directed:
        max_edges = num_nodes * (num_nodes - 1)
    else:
        max_edges = num_nodes * (num_nodes - 1) // 2

    if num_edges > max_edges:
        raise ValueError("Too many edges for this graph")

    # Create an empty adjacency list
    graph = {node: [] for node in range(num_nodes)}

    # Use a seed to make graph generation reproducible
    rng = random.Random(seed)

    # Store edges to avoid duplicates
    edges = set()

    while len(edges) < num_edges:

        u = rng.randrange(num_nodes)
        v = rng.randrange(num_nodes)

        # Avoid self-loops
        if u == v:
            continue

        # For undirected graphs, (u, v) and (v, u) are the same edge
        if not directed:
            u, v = min(u, v), max(u, v)

        edges.add((u, v))

    # Build the adjacency list
    for u, v in edges:
        graph[u].append(v)

        # Add the reverse edge for undirected graphs
        if not directed:
            graph[v].append(u)

    # Sort neighbors for consistent output
    for node in graph:
        graph[node].sort()

    return graph


# Test the generator
if __name__ == "__main__":

    graph = generate_random_graph(
        num_nodes=5,
        num_edges=6,
        directed=False,
        seed=42
    )

    print("Generated Graph:")

    for node, neighbors in graph.items():
        print(node, ":", neighbors)

    print("Number of nodes:", len(graph))

    print(
        "Number of edges:",
        sum(len(neighbors) for neighbors in graph.values()) // 2
    )