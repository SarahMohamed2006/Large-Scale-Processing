import numpy as np
from sklearn.cluster import KMeans
from datasets.kmeans_data import generate_dataset
from algorithms.kmeans.chunk_processing import chunked_kmeans
from algorithms.kmeans.kmeans import (
    initialize_centroids,
    sequential_kmeans ,
    update_centroids
     )

def test_against_sklearn():

    data = generate_dataset(n_samples=10000)
    k = 3
    initial_centers = initialize_centroids(
        data, k, seed=42)

    our_result = sequential_kmeans(
        data,
        k=k,
        max_iter=1000,
        tol=1e-4,
        initial_centroids=initial_centers)

    sklearn_model = KMeans(
        n_clusters=k,
        init=initial_centers.copy(),
        n_init=1,
        max_iter=1000,
        tol=1e-4,
        algorithm="lloyd",
        random_state=42)

    sklearn_model.fit(data)

    print("Our Centroids:")
    print(our_result["centroids"])

    print("\nScikit-learn Centroids:")
    print(sklearn_model.cluster_centers_)

    print("\nOur SSE:", our_result["sse"])
    print("Scikit-learn SSE:", sklearn_model.inertia_)

    print("\nOur Iterations:", our_result["iterations"])
    print("Scikit-learn Iterations:", sklearn_model.n_iter_)

    assert np.allclose(
        our_result["centroids"],
        sklearn_model.cluster_centers_,
        atol=1e-4,
        rtol=0)

    assert np.isclose(
        our_result["sse"],
        sklearn_model.inertia_,
        atol=1e-4,
        rtol=0)


def test_single_cluster():

    data = np.array([
        [2, 4],
        [4, 6],
        [6, 8]
    ])

    result = sequential_kmeans(data, k=1)

    assert np.allclose(
        result["centroids"],
        [[4, 6]]
    )

    assert np.array_equal(
        result["labels"],
        [0, 0, 0]
    )

    assert np.isclose(result["sse"], 16)

def test_invalid_k():

    data = np.array([
        [2, 4],
        [4, 6],
        [6, 8]
    ])

    try:
        sequential_kmeans(data, k=5)

    except ValueError:
        return

    raise AssertionError("Invalid K was accepted")


def test_empty_cluster():

    data = np.array([
        [2, 4],
        [4, 6],
        [6, 8]
    ])

    labels = np.array([0, 0, 0])

    centroids = np.array([
        [2, 4],
        [100, 100]
    ])

    new_centroids = update_centroids(
        data, labels, centroids
    )

    assert np.allclose(
        new_centroids,
        [[4, 6], [100, 100]]
    )

    assert np.isfinite(new_centroids).all()

def test_reproducibility():

    data = generate_dataset(n_samples=10000)

    result1 = sequential_kmeans(data, k=3, seed=42)

    result2 = sequential_kmeans(data, k=3, seed=42)

    assert np.array_equal(
        result1["centroids"],
        result2["centroids"]
    )

    assert np.array_equal(
        result1["labels"],
        result2["labels"]
    )

    assert result1["sse"] == result2["sse"]

    assert result1["iterations"] == result2["iterations"]


def test_chunked_against_sequential():

    data = generate_dataset(n_samples=10000)

    k = 3

    centers = initialize_centroids(data, k, seed=42)

    seq = sequential_kmeans(
        data,
        k=k,
        initial_centroids=centers
    )

    ch = chunked_kmeans(
        data,
        k=k,
        chunk_size=3000,
        initial_centroids=centers
    )

    assert np.allclose(
        seq["centroids"],
        ch["centroids"],
        atol=1e-4,
        rtol=0
    )

    assert np.array_equal(
        seq["labels"],
        ch["labels"]
    )

    assert np.isclose(
        seq["sse"],
        ch["sse"],
        atol=1e-4,
        rtol=0
    )

    assert seq["iterations"] == ch["iterations"]

if __name__ == "__main__":
    test_against_sklearn()
    test_single_cluster()
    test_invalid_k()
    test_empty_cluster()
    test_reproducibility()
    test_empty_cluster()        
    test_chunked_against_sequential()