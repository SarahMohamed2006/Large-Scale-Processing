import numpy as np


def initialize_centroids(data, k, seed=42):

    if k < 1 or k > len(data):
        raise ValueError("Invalid number of clusters")

    rng = np.random.default_rng(seed)

    indices = rng.choice(
        len(data),
        size=k,
        replace=False
    )

    return data[indices].copy()

def calculate_distances(data, centroids):

    differences = data[:, np.newaxis, :] - centroids

    squared_distances = np.sum(
        differences ** 2,
        axis=2
    )

    return squared_distances

def assign_clusters(data, centroids):

    distances = calculate_distances(data, centroids)

    labels = np.argmin(distances, axis=1)

    return labels

def update_centroids(data, labels, centroids):

    new_centroids = centroids.astype(float).copy()

    for i in range(len(centroids)):

        cluster_points = data[labels == i]

        if len(cluster_points) > 0:

            new_centroids[i] = np.mean(
                cluster_points,
                axis=0
            )

    return new_centroids

def check_convergence(old_centroids, new_centroids, tol=1e-4):

    return np.allclose(
        old_centroids,
        new_centroids,
        atol=tol,
        rtol=0
    )

def calculate_sse(data, labels, centroids):

    assigned_centroids = centroids[labels]

    differences = data - assigned_centroids

    sse = np.sum(differences ** 2)

    return float(sse)


def sequential_kmeans(data, k, max_iter=1000,
                      tol=1e-4, seed=42,
                      initial_centroids=None):

    if max_iter < 1:
        raise ValueError("Invalid maximum iterations")

    if initial_centroids is None:
        centroids = initialize_centroids(data, k, seed)
    else:
        centroids = initial_centroids.copy()

    for iteration in range(1, max_iter + 1):

        labels = assign_clusters(data, centroids)

        new_centroids = update_centroids(
            data, labels, centroids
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