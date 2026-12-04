
import numpy as np
from sklearn.cluster import KMeans

from engine.engine import Engine
from problems.kmeans_problem import KMeansProblem
from algorithms.kmeans.kmeans import sequential_kmeans


def check(name, ok):
    print("PASS" if ok else "FAIL", name)
    assert ok, name


def same(a, b, tol=1e-9):
    return np.allclose(a.result["centroids"], b.result["centroids"], atol=tol, rtol=0) \
        and a.iterations == b.iterations


if __name__ == "__main__":
    eng = Engine()
    prob = KMeansProblem.generated(20_011, k=3)          # 20,011: does not divide evenly
    seq = eng.run(prob, "sequential", chunk_size=3_000)

    # 1. same initial centers -> same final centers + same iterations, in all modes
    for mode in ("multicore", "dask"):
        for sched in ("static", "dynamic", "balanced"):
            r = eng.run(prob, mode, 3, 3_000, sched)
            check(f"{mode} {sched}: same centers & iterations as sequential", same(r, seq))
            check(f"{mode} {sched}: same SSE", np.isclose(r.result["sse"], seq.result["sse"], rtol=1e-12))

    # 2. matches the team's own sequential K-Means and scikit-learn (same initial centers)
    ref = sequential_kmeans(prob.data, 3, max_iter=1000, tol=1e-4, initial_centroids=prob.c0)
    check("engine == team's sequential_kmeans (centers)",
          np.allclose(seq.result["centroids"], ref["centroids"], atol=1e-4, rtol=0))
    check("engine == team's sequential_kmeans (iterations)", seq.iterations == ref["iterations"])
    sk = KMeans(n_clusters=3, init=prob.c0.copy(), n_init=1, max_iter=1000, tol=1e-4,
                algorithm="lloyd").fit(prob.data)
    check("engine == scikit-learn (centers)",
          np.allclose(seq.result["centroids"], sk.cluster_centers_, atol=1e-4, rtol=0))

    # 3. no point lost or counted twice: labels cover every point, counts add up
    lab = seq.result["labels"]
    check("every point has a label (no point lost)", len(lab) == 20_011 and lab.min() >= 0 and lab.max() < 3)
    r = eng.run(prob, "multicore", 3, 7_777)
    check("chunk size 7,777 (uneven): same result", same(r, seq))

    # 4. one worker, more workers than chunks, tiny and bigger datasets
    check("multicore 1 worker", same(eng.run(prob, "multicore", 1, 3_000), seq))
    check("multicore 40 workers > chunks", same(eng.run(prob, "multicore", 40, 3_000), seq))
    check("dask 1 worker", same(eng.run(prob, "dask", 1, 3_000), seq))
    small = KMeansProblem.generated(50, k=3)
    s_small = eng.run(small, "sequential", chunk_size=7)
    check("tiny dataset (50 points): multicore == sequential", same(eng.run(small, "multicore", 4, 7), s_small))
    check("tiny dataset (50 points): dask == sequential", same(eng.run(small, "dask", 2, 7), s_small))

    # 5. fault tolerance: kill a worker while K-Means runs, result must still be correct
    big = KMeansProblem.generated(300_000, k=5, n_clusters=5, data_seed=7)
    ref_big = eng.run(big, "sequential", chunk_size=10_000)
    for mode in ("dask", "multicore"):
        r = eng.run(big, mode, 3, 10_000, "dynamic", inject_fault_at=1.0)
        types = [e["type"] for e in r.events]
        check(f"{mode} fault: worker_failed reported", "worker_failed" in types)
        check(f"{mode} fault: centers/iterations still correct", same(r, ref_big))
    print("ALL K-MEANS ENGINE TESTS PASSED")
