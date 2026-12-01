
import networkx as nx

from algorithms.graph.bfs import bfs
from algorithms.graph.degree_centrality import degree_centrality
from algorithms.graph.pagerank import pagerank

from algorithms.graph.graph_generator import generate_random_graph


def validate_bfs(graph):
    G = nx.from_dict_of_lists(graph)

    for source in graph:
        our_result = bfs(graph, source)

        nx_result = nx.single_source_shortest_path_length(G, source)

        expected = [
            nx_result.get(node, -1)
            for node in graph
        ]

        assert our_result == expected, f"BFS mismatch at source {source}"

    print("BFS validation: PASSED")


def validate_degree(graph):
    G = nx.from_dict_of_lists(graph)

    our_result = degree_centrality(graph)
    nx_result = nx.degree_centrality(G)

    for node in graph:
        assert abs(our_result[node] - nx_result[node]) < 1e-9, (
            f"Degree Centrality mismatch at node {node}"
        )

    print("Degree Centrality validation: PASSED")


def validate_pagerank(graph):
    G = nx.from_dict_of_lists(graph)

    our_result = pagerank(
        graph,
        damping=0.85,
        tolerance=1e-8,
        max_iterations=200
    )

    nx_result = nx.pagerank(
        G,
        alpha=0.85,
        tol=1e-8,
        max_iter=200
    )

    for node in graph:
        assert abs(our_result[node] - nx_result[node]) < 1e-5, (
            f"PageRank mismatch at node {node}: "
            f"ours={our_result[node]}, NetworkX={nx_result[node]}"
        )

    print("PageRank validation: PASSED")


if __name__ == "__main__":
    graph = generate_random_graph(
        num_nodes=100,
        num_edges=300,
        directed=False,
        seed=42
    )

    print("Validating graph algorithms against NetworkX...\n")

    validate_bfs(graph)
    validate_degree(graph)
    validate_pagerank(graph)

    print("\nAll NetworkX validations passed!")
