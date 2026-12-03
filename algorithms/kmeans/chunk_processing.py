import numpy as np
from algorithms.kmeans.kmeans import (
    initialize_centroids,
    assign_clusters,
    check_convergence,
    calculate_sse
)

def split_into_chunks(data, chunk_size):

    if chunk_size < 1:
        raise ValueError("Invalid chunk size")

    chunks = []

    for i in range(0, len(data), chunk_size):

        chunk = data[i:i + chunk_size]

        chunks.append(chunk)

    return chunks

def process_chunk(chunk, centroids):

    k = len(centroids)
    n_features = chunk.shape[1]

    labels = assign_clusters(chunk, centroids)

    sums = np.zeros((k, n_features))
    counts = np.zeros(k, dtype=int)

    for i in range(k):

        cluster_points = chunk[labels == i]

        sums[i] = np.sum(cluster_points, axis=0)

        counts[i] = len(cluster_points)

    return sums, counts

def aggregate_results(results, centroids):

    total_sums = np.zeros_like(centroids, dtype=float)

    total_counts = np.zeros(len(centroids), dtype=int)

    for sums, counts in results:

        total_sums += sums

        total_counts += counts

    return total_sums, total_counts

def update_global_centroids(total_sums, total_counts, centroids):

    new_centroids = centroids.astype(float).copy()

    for i in range(len(centroids)):

        if total_counts[i] > 0:

            new_centroids[i] = (
                total_sums[i] / total_counts[i]
            )

    return new_centroids



def chunked_kmeans(data, k, chunk_size,
                   max_iter=1000, tol=1e-4,
                   seed=42, initial_centroids=None):

    if max_iter < 1:
        raise ValueError("Invalid maximum iterations")

    if initial_centroids is None:
        centroids = initialize_centroids(data, k, seed)
    else:
        centroids = initial_centroids.copy()

    chunks = split_into_chunks(data, chunk_size)

    for iteration in range(1, max_iter + 1):

        results = []

        for chunk in chunks:

            result = process_chunk(chunk, centroids)

            results.append(result)

        total_sums, total_counts = aggregate_results(
            results, centroids
        )

        new_centroids = update_global_centroids(
            total_sums, total_counts, centroids
        )

        converged = check_convergence(
            centroids, new_centroids, tol
        )

        centroids = new_centroids

        if converged:
            break

    labels = assign_clusters(data, centroids)

    sse = calculate_sse(data, labels, centroids)

    return {
        "centroids": centroids,
        "labels": labels,
        "sse": sse,
        "iterations": iteration
    }