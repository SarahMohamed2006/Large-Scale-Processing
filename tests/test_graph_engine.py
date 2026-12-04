"""Spec section 8 - graph checks on the engine (all 3 modes).
Run from the project root:   python -m tests.test_graph_engine
"""
import random

import networkx as nx

from engine.engine import Engine
from algorithms.graph.bfs import bfs
from algorithms.graph.degree_centrality import degree_centrality
from algorithms.graph.pagerank import pagerank
from algorithms.graph.graph_generator import generate_random_graph
from problems.graph_problem import BFSProblem, DegreeCentralityProblem, PageRankProblem


def check(name, ok):
    print("PASS" if ok else "FAIL", name)
    assert ok, name


def max_diff(a, b):
    return max(abs(a[k] - b[k]) for k in a) if a else 0.0


if __name__ == "__main__":
    eng = Engine()
    und = generate_random_graph(2000, 5000, directed=False, seed=2)   # has isolated nodes
    dire = generate_random_graph(2000, 6000, directed=True, seed=1)   # has dangling nodes
    sources = random.Random(0).sample(range(2000), 30)
    check("directed test graph really has dangling nodes", any(len(v) == 0 for v in dire.values()))

    # ---------------- BFS: identical in all modes, == team's bfs, == NetworkX ----------------
    ref_bfs = {s: bfs(und, s) for s in sources}
    bp = BFSProblem(und, sources)
    seq = eng.run(bp, "sequential", chunk_size=7)
    check("bfs sequential == team's bfs", seq.result == ref_bfs)
    G = nx.Graph({u: vs for u, vs in und.items()})
    G.add_nodes_from(und)
    ok = all(ref_bfs[s] == [nx.single_source_shortest_path_length(G, s).get(v, -1) for v in range(2000)]
             for s in sources[:5])
    check("bfs == NetworkX distances", ok)
    for mode in ("multicore", "dask"):
        for sched in ("static", "dynamic", "balanced"):
            r = eng.run(bp, mode, 3, 7, sched)
            check(f"bfs {mode} {sched}: identical distances", r.result == ref_bfs)

    # ---------------- Degree centrality ----------------
    ref_deg = degree_centrality(und)
    dp = DegreeCentralityProblem(und)
    ds = eng.run(dp, "sequential", chunk_size=333)
    check("degree sequential == team's degree_centrality (exact)", ds.result == ref_deg)
    nxd = nx.degree_centrality(G)
    check("degree == NetworkX", max_diff(ds.result, nxd) < 1e-12)
    for mode in ("multicore", "dask"):
        for sched in ("static", "dynamic", "balanced"):
            r = eng.run(dp, mode, 3, 333, sched)
            check(f"degree {mode} {sched}: identical", r.result == ref_deg)

    # ---------------- PageRank ----------------
    pp = PageRankProblem(dire, tol=1e-10)
    ps = eng.run(pp, "sequential", chunk_size=300, max_iter=1000)
    team = pagerank(dire, tolerance=1e-10, max_iterations=1000) if "tolerance" in pagerank.__code__.co_varnames \
        else pagerank(dire)
    check("pagerank sums to 1", abs(sum(ps.result.values()) - 1.0) < 1e-9)
    check("pagerank == team's pagerank (< 1e-6)", max_diff(ps.result, team) < 1e-6)
    nxp = nx.pagerank(nx.DiGraph(dire), alpha=0.85, tol=1e-10, max_iter=1000)
    check("pagerank == NetworkX pagerank (< 1e-6)", max_diff(ps.result, nxp) < 1e-6)
    for mode in ("multicore", "dask"):
        for sched in ("static", "dynamic", "balanced"):
            r = eng.run(pp, mode, 3, 300, sched, max_iter=1000)
            check(f"pagerank {mode} {sched}: same ranks (< 1e-12) & iterations",
                  max_diff(r.result, ps.result) < 1e-12 and r.iterations == ps.iterations)

    # ---------------- edge cases: chunks, workers, tiny graphs ----------------
    for cs in (1, 777, 2000, 50_000):
        r = eng.run(pp, "multicore", 3, cs, max_iter=1000)
        check(f"pagerank chunk={cs} (uneven / 1 node / bigger than graph)",
              max_diff(r.result, ps.result) < 1e-12)
    check("pagerank multicore 1 worker", max_diff(eng.run(pp, "multicore", 1, 300, max_iter=1000).result, ps.result) < 1e-12)
    check("pagerank multicore 40 workers > chunks", max_diff(eng.run(pp, "multicore", 40, 1000, max_iter=1000).result, ps.result) < 1e-12)
    check("pagerank dask 1 worker", max_diff(eng.run(pp, "dask", 1, 300, max_iter=1000).result, ps.result) < 1e-12)
    check("degree 40 workers > chunks", eng.run(dp, "multicore", 40, 1000).result == ref_deg)
    for g, name in (({0: []}, "single node"), ({0: [1], 1: [0]}, "2 nodes")):
        t_pr = PageRankProblem(g)
        base = eng.run(t_pr, "sequential", chunk_size=1).result
        check(f"{name}: pagerank multicore == sequential", max_diff(eng.run(t_pr, "multicore", 2, 1).result, base) < 1e-12)
        check(f"{name}: pagerank dask == sequential", max_diff(eng.run(t_pr, "dask", 2, 1).result, base) < 1e-12)
        check(f"{name}: degree == team's", eng.run(DegreeCentralityProblem(g), "multicore", 2, 1).result == degree_centrality(g))
    check("empty graph: pagerank == {}", eng.run(PageRankProblem({}), "sequential", chunk_size=1).result == {})

    # ---------------- fault tolerance (spec 6.4): kill a worker, result must stay correct ----------------
    big = generate_random_graph(20_000, 100_000, directed=False, seed=5)
    big_src = random.Random(1).sample(range(20_000), 150)
    bigp = BFSProblem(big, big_src)
    ref_big = eng.run(bigp, "sequential", chunk_size=5)
    for mode in ("dask", "multicore"):
        r = eng.run(bigp, mode, 3, 5, "dynamic", inject_fault_at=0.4)
        check(f"bfs {mode} fault: worker_failed reported", "worker_failed" in [e["type"] for e in r.events])
        check(f"bfs {mode} fault: distances still identical", r.result == ref_big.result)
    print("ALL GRAPH ENGINE TESTS PASSED")
