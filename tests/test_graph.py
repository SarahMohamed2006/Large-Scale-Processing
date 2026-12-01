
import unittest

from algorithms.graph.bfs import bfs
from algorithms.graph.degree_centrality import degree_centrality
from algorithms.graph.pagerank import pagerank
from algorithms.graph.multicore import run_multiple_bfs_parallel
from algorithms.graph.multicore import run_pagerank_parallel
from algorithms.graph.multicore import (
    run_degree_centrality_parallel
)
from algorithms.graph.distributed import run_multiple_bfs_distributed

from algorithms.graph.sequential import run_multiple_bfs
from algorithms.graph.distributed import run_degree_centrality_distributed
from algorithms.graph.distributed import run_pagerank_distributed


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

    def test_parallel_bfs_matches_sequential(self):

        sources = [0, 1, 2, 3]

        sequential_results = {
            source: bfs(self.graph, source)
            for source in sources
        }

        parallel_results = run_multiple_bfs_parallel(
            self.graph,
            sources,
            num_workers=2
        )

        self.assertEqual(parallel_results, sequential_results)    


    def test_parallel_degree_matches_sequential(self):


        sequential_result = degree_centrality(self.graph)

        parallel_result = run_degree_centrality_parallel(
            self.graph,
            num_workers=2
        )

        self.assertEqual(
            set(parallel_result.keys()),
            set(sequential_result.keys())
        )

        for node in sequential_result:
            self.assertAlmostEqual(
                parallel_result[node],
                sequential_result[node]
            )

    def test_degree_more_workers_than_nodes(self):

        result = run_degree_centrality_parallel(
            self.graph,
            num_workers=10
        )

        expected = degree_centrality(self.graph)

        self.assertEqual(result, expected)


    def test_degree_single_node_graph(self):

        single_node_graph = {0: []}

        result = run_degree_centrality_parallel(
            single_node_graph,
            num_workers=4
        )

        self.assertEqual(result, {0: 0.0})

    def test_parallel_pagerank_matches_sequential(self):

        sequential_result = pagerank(self.directed_graph)

        parallel_result = run_pagerank_parallel(
            self.directed_graph,
            num_workers=2
        )

        for node in sequential_result:
            self.assertAlmostEqual(
                sequential_result[node],
                parallel_result[node],
                delta=1e-6
            )


    def test_parallel_pagerank_with_dangling_node(self):

        graph = {
            0: [1],
            1: []
        }

        sequential_result = pagerank(graph)

        parallel_result = run_pagerank_parallel(
            graph,
            num_workers=2
        )

        for node in sequential_result:
            self.assertAlmostEqual(
                sequential_result[node],
                parallel_result[node],
                delta=1e-6
            )

        self.assertAlmostEqual(
            sum(parallel_result.values()),
            1.0,
            places=6
        )

    def test_distributed_bfs_matches_sequential(self):
        sources = [0, 1, 2, 3]

        expected = run_multiple_bfs(self.graph, sources)

        actual = run_multiple_bfs_distributed(
            self.graph,
            sources,
            num_workers=2
        )

        self.assertEqual(actual, expected)


    def test_distributed_bfs_more_workers_than_sources(self):
        sources = [0, 1]

        expected = run_multiple_bfs(self.graph, sources)

        actual = run_multiple_bfs_distributed(
            self.graph,
            sources,
            num_workers=5
        )

        self.assertEqual(actual, expected)
    
    def test_distributed_degree_matches_sequential(self):

        expected = degree_centrality(self.graph)

        actual = run_degree_centrality_distributed(
            self.graph,
            num_workers=2
        )

        self.assertEqual(actual, expected)


    def test_distributed_degree_more_workers_than_nodes(self):

        expected = degree_centrality(self.graph)

        actual = run_degree_centrality_distributed(
            self.graph,
            num_workers=10
        )

        self.assertEqual(actual, expected)

    def test_distributed_pagerank_matches_sequential(self):

        graph = {
            0: [1, 2],
            1: [2],
            2: [0],
            3: [2]
        }

        expected = pagerank(graph)

        actual = run_pagerank_distributed(
            graph,
            num_workers=2
        )

        for node in graph:
            self.assertAlmostEqual(
                actual[node],
                expected[node],
                delta=1e-6
            )

    def test_distributed_pagerank_with_dangling_node(self):

        graph = {
            0: [1],
            1: [2],
            2: [],
            3: [0]
        }

        expected = pagerank(graph)

        actual = run_pagerank_distributed(
            graph,
            num_workers=2
        )

        for node in graph:
            self.assertAlmostEqual(
                actual[node],
                expected[node],
                delta=1e-6
            )

        self.assertAlmostEqual(
            sum(actual.values()),
            1.0,
            delta=1e-6
        )


    def test_distributed_pagerank_more_workers_than_nodes(self):

        graph = {
            0: [1],
            1: [2],
            2: [0]
        }

        expected = pagerank(graph)

        actual = run_pagerank_distributed(
            graph,
            num_workers=10
        )

        for node in graph:
            self.assertAlmostEqual(
                actual[node],
                expected[node],
                delta=1e-6
            )

        



if __name__ == "__main__":
    unittest.main()
