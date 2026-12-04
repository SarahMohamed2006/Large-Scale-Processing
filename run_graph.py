
import argparse
import random

from engine.engine import Engine
from algorithms.graph.graph_generator import generate_random_graph
from problems.graph_problem import BFSProblem, DegreeCentralityProblem, PageRankProblem


def same_result(algo, a, b):
    if algo == "pagerank":
        return max(abs(a[k] - b[k]) for k in a) < 1e-9 and set(a) == set(b)
    return a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="all", choices=["bfs", "pagerank", "degree", "all"])
    ap.add_argument("--nodes", type=int, default=20_000)
    ap.add_argument("--edges", type=int, default=100_000)
    ap.add_argument("--directed", action="store_true", help="directed graph (PageRank is always run on the graph as given)")
    ap.add_argument("--sources", type=int, default=100, help="BFS source nodes")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=0, help="sources per chunk (BFS) / nodes per chunk (others); 0 = auto")
    ap.add_argument("--scheduling", default="dynamic", choices=["static", "dynamic", "balanced"])
    ap.add_argument("--modes", default="sequential,multicore,dask")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-iter", type=int, default=100)
    a = ap.parse_args()

    graph = generate_random_graph(a.nodes, a.edges, directed=a.directed, seed=a.seed)
    n_edges = sum(len(v) for v in graph.values()) // (1 if a.directed else 2)
    print(f"nodes={a.nodes:,}  edges={n_edges:,}  density={n_edges / max(1, a.nodes * (a.nodes - 1) / (1 if a.directed else 2)):.2e}"
          f"  workers={a.workers}  scheduling={a.scheduling}")
    sources = random.Random(a.seed).sample(range(a.nodes), min(a.sources, a.nodes))

    todo = ["bfs", "pagerank", "degree"] if a.algo == "all" else [a.algo]
    eng = Engine()
    for algo in todo:
        prob = {"bfs": lambda: BFSProblem(graph, sources),
                "pagerank": lambda: PageRankProblem(graph),
                "degree": lambda: DegreeCentralityProblem(graph)}[algo]()
        chunk = a.chunk or (max(1, len(sources) // (a.workers * 4)) if algo == "bfs"
                            else max(1, a.nodes // (a.workers * 4)))
        print(f"\n== {algo}  (chunk={chunk:,})")
        print(f"{'mode':<11}{'setup(s)':>9}{'run(s)':>9}{'total(s)':>9}{'iters':>7}{'speedup':>9}{'comm(s)':>9}{'same as seq':>13}")
        ref = None
        for mode in a.modes.split(","):
            r = eng.run(prob, mode, a.workers, chunk, a.scheduling, max_iter=a.max_iter)
            if ref is None:
                ref = r
            ok = same_result(algo, r.result, ref.result) and r.iterations == ref.iterations
            print(f"{mode:<11}{r.setup_time:>9.2f}{r.run_time:>9.3f}{r.total_time:>9.2f}{r.iterations:>7}"
                  f"{ref.run_time / r.run_time:>8.2f}x{r.comm_overhead_est:>9.3f}{str(ok):>13}")


if __name__ == "__main__":
    main()
