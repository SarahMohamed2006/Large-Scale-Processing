"""Graph algorithms plugged into the engine (Problem interface).

  BFSProblem              one-shot   chunk = a group of BFS source nodes
  DegreeCentralityProblem one-shot   chunk = a range of nodes
  PageRankProblem         iterative  chunk = a range of nodes; the ranks (state) go to every worker
                                     in every round, the graph itself is sent ONCE (shared)

The graph is an adjacency dict {node: [neighbors]} with nodes 0..n-1 (what graph_generator makes).
BFS reuses the team's bfs(); Degree/PageRank are the team's formulas written on arrays so a chunk
can be processed alone (checked equal to the team's functions in tests/test_graph_engine.py).
"""
import numpy as np

from engine.engine_common import Problem
from algorithms.graph.bfs import bfs


def _ranges(n, chunk_size):
    if chunk_size < 1:
        raise ValueError("Invalid chunk size")
    return [(lo, min(lo + chunk_size, n)) for lo in range(0, n, chunk_size)]


class BFSProblem(Problem):
    """Shortest distances from many sources. Result: {source: [dist to every node]} (-1 = unreachable)."""
    name = "bfs"

    def __init__(self, graph, sources):
        self.graph, self.sources = graph, list(sources)

    def __getstate__(self):                      # the graph travels through shared(), not twice
        d = self.__dict__.copy()
        d["graph"] = None
        return d

    def shared(self):
        return self.graph

    def split(self, chunk_size):
        if chunk_size < 1:
            raise ValueError("Invalid chunk size")
        return [self.sources[i:i + chunk_size] for i in range(0, len(self.sources), chunk_size)]

    def process(self, chunk, graph, state):
        return [(s, bfs(graph, s)) for s in chunk]

    def update(self, state, partials):
        return {s: dist for part in partials for s, dist in part}, True


class DegreeCentralityProblem(Problem):
    """degree / (n - 1) for every node (0.0 when n <= 1), same as the team's degree_centrality()."""
    name = "degree"

    def __init__(self, graph):
        self.nodes = list(graph)
        self.deg = np.fromiter((len(graph[u]) for u in self.nodes), dtype=np.int64, count=len(self.nodes))

    def __getstate__(self):
        d = self.__dict__.copy()
        d["deg"] = None
        return d

    def shared(self):
        return self.deg

    def split(self, chunk_size):
        return _ranges(len(self.nodes), chunk_size)

    def process(self, chunk, deg, state):
        lo, hi = chunk
        n = len(deg)
        if n <= 1:
            return np.zeros(hi - lo)
        return deg[lo:hi] / (n - 1)

    def update(self, state, partials):
        return (np.concatenate(partials) if partials else np.zeros(0)), True

    def finalize(self, values):
        return {node: float(v) for node, v in zip(self.nodes, values)}


class PageRankProblem(Problem):
    """Same algorithm as the team's pagerank(): damping, dangling nodes, stop when max change < tol.
    Use engine max_iter (default 100) as the team's max_iterations."""
    name = "pagerank"

    def __init__(self, graph, damping=0.85, tol=1e-6):
        if not 0 <= damping <= 1:
            raise ValueError("Damping must be between 0 and 1")
        self.damping, self.tol = damping, tol
        self.nodes = list(graph)
        self.n = len(self.nodes)
        idx = {u: i for i, u in enumerate(self.nodes)}
        self.deg = np.fromiter((len(graph[u]) for u in self.nodes), dtype=np.int64, count=self.n)
        self.indptr = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(self.deg, out=self.indptr[1:])
        self.indices = np.fromiter((idx[v] for u in self.nodes for v in graph[u]),
                                   dtype=np.int64, count=int(self.indptr[-1]))
        self.dangling = np.flatnonzero(self.deg == 0)

    def __getstate__(self):                      # workers get the arrays through shared()
        d = self.__dict__.copy()
        d["indptr"] = d["indices"] = d["deg"] = None
        return d

    def shared(self):
        return (self.indptr, self.indices, self.deg)

    def split(self, chunk_size):
        return _ranges(self.n, chunk_size)

    def init_state(self):
        return np.full(self.n, 1.0 / self.n) if self.n else np.zeros(0)

    def process(self, chunk, shared, rank):
        """Contributions of the nodes lo..hi: (target nodes, summed contribution) - sparse."""
        lo, hi = chunk
        indptr, indices, deg = shared
        d = deg[lo:hi]
        e0, e1 = indptr[lo], indptr[hi]
        if e1 == e0:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        share = np.divide(rank[lo:hi], d, out=np.zeros(hi - lo), where=d > 0)
        vals = np.repeat(share, d)
        targets, inv = np.unique(indices[e0:e1], return_inverse=True)
        return targets, np.bincount(inv.ravel(), weights=vals, minlength=len(targets))

    def update(self, rank, partials):
        if self.n == 0:
            return rank, True
        contrib = np.zeros(self.n)
        for targets, sums in partials:           # partials arrive ordered by chunk id
            contrib[targets] += sums
        dangling_sum = rank[self.dangling].sum()
        new = (1 - self.damping) / self.n + self.damping * dangling_sum / self.n + self.damping * contrib
        diff = float(np.max(np.abs(new - rank)))
        return new, diff < self.tol

    def finalize(self, rank):
        return {node: float(r) for node, r in zip(self.nodes, rank)}
