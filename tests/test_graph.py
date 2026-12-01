
import unittest

from algorithms.graph.bfs import bfs
from algorithms.graph.degree_centrality import degree_centrality
from algorithms.graph.pagerank import pagerank


class TestGraphAlgorithms(unittest.TestCase):

    def setUp(self):
        # Undirected graph for BFS and Degree Centrality
        self.graph = {
            0: [1, 2],
            1: [0, 2, 3],
            2: [0, 1, 3],
            3: [1, 2]
        }

        # Directed graph for PageRank
        self.directed_graph = {
            0: [1, 2],
            1: [2],
            2: [0]
        }

    def test_bfs(self):
        result = bfs(self.graph, 0)

        expected = [0, 1, 1, 2]

        self.assertEqual(result, expected)

    def test_bfs_disconnected_node(self):
        graph = {
            0: [1],
            1: [0],
            2: []
        }

        result = bfs(graph, 0)

        self.assertEqual(result, [0, 1, -1])

    def test_degree_centrality(self):
        result = degree_centrality(self.graph)

        self.assertAlmostEqual(result[0], 2 / 3)
        self.assertAlmostEqual(result[1], 1.0)
        self.assertAlmostEqual(result[2], 1.0)
        self.assertAlmostEqual(result[3], 2 / 3)

    def test_pagerank_sum(self):
        result = pagerank(self.directed_graph)

        # The sum of PageRank values should be approximately 1
        self.assertAlmostEqual(sum(result.values()), 1.0, places=6)

    def test_pagerank_values_are_positive(self):
        result = pagerank(self.directed_graph)

        for value in result.values():
            self.assertGreater(value, 0)

    def test_pagerank_empty_graph(self):
        result = pagerank({})

        self.assertEqual(result, {})


if __name__ == "__main__":
    unittest.main()
