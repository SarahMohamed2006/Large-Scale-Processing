
import argparse

import numpy as np

from engine.engine import Engine
from problems.kmeans_problem import KMeansProblem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000, help="generated points")
    ap.add_argument("--features", type=int, default=2)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--csv", default=None, help="load a CSV (with header) instead of generating")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=10_000)
    ap.add_argument("--scheduling", default="dynamic", choices=["static", "dynamic", "balanced"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--modes", default="sequential,multicore,dask")
    a = ap.parse_args()

    prob = (KMeansProblem.from_csv(a.csv, a.k, seed=a.seed) if a.csv
            else KMeansProblem.generated(a.n, a.k, a.features, a.k, seed=a.seed))
    print(f"points={len(prob.data):,}  features={prob.data.shape[1]}  k={a.k}  workers={a.workers}  "
          f"chunk={a.chunk:,}  scheduling={a.scheduling}\n")

    eng, ref = Engine(), None
    print(f"{'mode':<11}{'setup(s)':>9}{'run(s)':>9}{'total(s)':>9}{'iters':>7}{'SSE':>18}{'speedup':>9}{'same as seq':>13}")
    t_seq = None
    for mode in a.modes.split(","):
        r = eng.run(prob, mode, a.workers, a.chunk, a.scheduling, max_iter=a.max_iter)
        out = r.result
        if ref is None:
            ref, t_seq = r, r.run_time
        same = np.allclose(out["centroids"], ref.result["centroids"], atol=1e-9, rtol=0) \
            and r.iterations == ref.iterations
        print(f"{mode:<11}{r.setup_time:>9.2f}{r.run_time:>9.3f}{r.total_time:>9.2f}{r.iterations:>7}"
              f"{out['sse']:>18.4f}{t_seq / r.run_time:>8.2f}x{str(same):>13}")


if __name__ == "__main__":
    main()
