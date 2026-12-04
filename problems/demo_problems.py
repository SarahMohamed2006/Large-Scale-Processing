"""Example problems showing how teammates plug their algorithms into the engine."""
import time
import numpy as np
from engine.engine_common import Problem


class SumSquares(Problem):
    """One-shot problem (like BFS / Monte Carlo): sum of squares, optional slow tasks."""
    name = "sumsquares"

    def __init__(self, n=100_003, delay=0.0, seed=0):
        self.data = np.random.default_rng(seed).random(n)
        self.delay = delay

    def shared(self):
        return self.data

    def split(self, chunk_size):
        n = len(self.data)
        return [(lo, min(lo + chunk_size, n)) for lo in range(0, n, chunk_size)]

    def process(self, chunk, shared, state):
        time.sleep(self.delay)
        lo, hi = chunk
        return float(np.sum(shared[lo:hi] ** 2)), hi - lo

    def update(self, state, partials):
        return (sum(p[0] for p in partials), sum(p[1] for p in partials)), True


class KMeansToy(Problem):
    """Iterative problem (like K-Means / PageRank)."""
    name = "kmeans"

    def __init__(self, n=20_011, k=4, seed=0, max_iter=50):
        rng = np.random.default_rng(seed)
        self.X = rng.normal(size=(n, 2)) + rng.integers(0, 4, (n, 1)) * 5
        self.k, self.max_iter, self.it = k, max_iter, 0
        self.c0 = self.X[rng.choice(n, k, replace=False)].copy()

    def shared(self):
        return self.X

    def split(self, chunk_size):
        n = len(self.X)
        return [(lo, min(lo + chunk_size, n)) for lo in range(0, n, chunk_size)]

    def init_state(self):
        self.it = 0
        return self.c0.copy()

    def process(self, chunk, shared, centers):
        lo, hi = chunk
        pts = shared[lo:hi]
        lab = np.argmin(((pts[:, None] - centers[None]) ** 2).sum(-1), axis=1)
        sums = np.zeros_like(centers)
        np.add.at(sums, lab, pts)
        return sums, np.bincount(lab, minlength=len(centers))

    def update(self, centers, partials):
        self.it += 1
        sums = sum(p[0] for p in partials)
        cnt = sum(p[1] for p in partials)
        new = np.where(cnt[:, None] > 0, sums / np.maximum(cnt, 1)[:, None], centers)
        return new, bool(np.allclose(new, centers, atol=1e-9)) or self.it >= self.max_iter


class SkewedIterative(Problem):
    """Iterative problem with very uneven chunk costs (for the load-balancing test).
    Even chunks are slow, odd chunks are fast -> round-robin static scheduling is badly balanced."""
    name = "skewed"

    def __init__(self, n_chunks=8, slow=0.2, fast=0.005, rounds=3):
        self.costs = [slow if i % 2 == 0 else fast for i in range(n_chunks)]
        self.rounds, self.it = rounds, 0

    def split(self, chunk_size):
        return list(range(len(self.costs)))

    def init_state(self):
        self.it = 0
        return 0

    def process(self, chunk, shared, state):
        time.sleep(self.costs[chunk])
        return chunk

    def update(self, state, partials):
        self.it += 1
        return sum(partials), self.it >= self.rounds
