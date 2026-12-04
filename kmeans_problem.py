"""K-Means plugged into the engine (Problem interface).

Uses the team's own K-Means functions (algorithms/kmeans) and datasets (datasets/kmeans_data.py).
The engine runs it in all three modes (sequential / multicore / dask) from the SAME initial centers.

  split()    -> (lo, hi) ranges        (the dataset itself is sent ONCE per worker via shared())
  process()  -> partial sums + counts of one chunk        (teammate's process_chunk)
  update()   -> combine partials, new centers, converged?  (teammate's aggregate/update/convergence)
"""
import numpy as np

from engine.engine_common import Problem
from algorithms.kmeans.kmeans import (
    initialize_centroids, assign_clusters, calculate_sse, check_convergence,
)
from algorithms.kmeans.chunk_processing import (
    process_chunk, aggregate_results, update_global_centroids,
)
from datasets.kmeans_data import generate_dataset, load_dataset

FINAL_BLOCK = 100_000  # final labelling/SSE is done block by block (no huge (n, k, d) array)


class KMeansProblem(Problem):
    name = "kmeans"

    def __init__(self, data, k, seed=42, tol=1e-4, initial_centroids=None):
        self.data = np.ascontiguousarray(data, dtype=float)
        self.k, self.tol, self.seed = k, tol, seed
        # same initial centers for every mode (spec section 3)
        self.c0 = (np.array(initial_centroids, dtype=float).copy() if initial_centroids is not None
                   else initialize_centroids(self.data, k, seed))

    # ---- constructors: generate or load ----
    @classmethod
    def generated(cls, n_samples=100_000, k=3, n_features=2, n_clusters=3, data_seed=42, **kw):
        data = generate_dataset(n_samples, n_features, n_clusters, data_seed)
        return cls(data, k, **kw)

    @classmethod
    def from_csv(cls, path, k, **kw):
        return cls(load_dataset(path), k, **kw)

    # workers get the data through shared(); don't pickle it a second time inside the problem
    def __getstate__(self):
        d = self.__dict__.copy()
        d["data"] = None
        return d

    # ---- engine interface ----
    def shared(self):
        return self.data

    def split(self, chunk_size):
        if chunk_size < 1:
            raise ValueError("Invalid chunk size")
        n = len(self.data)
        return [(lo, min(lo + chunk_size, n)) for lo in range(0, n, chunk_size)]

    def init_state(self):
        return self.c0.copy()

    def process(self, chunk, shared, centroids):
        lo, hi = chunk
        return process_chunk(shared[lo:hi], centroids)          # (sums, counts)

    def update(self, centroids, partials):
        sums, counts = aggregate_results(partials, centroids)
        new = update_global_centroids(sums, counts, centroids)
        return new, bool(check_convergence(centroids, new, self.tol))

    def finalize(self, centroids):
        n = len(self.data)
        labels = np.empty(n, dtype=np.int64)
        sse = 0.0
        for lo in range(0, n, FINAL_BLOCK):
            block = self.data[lo:lo + FINAL_BLOCK]
            lab = assign_clusters(block, centroids)
            labels[lo:lo + FINAL_BLOCK] = lab
            sse += calculate_sse(block, lab, centroids)
        return {"centroids": centroids, "labels": labels, "sse": sse}
