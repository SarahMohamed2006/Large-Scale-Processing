"""Runs a whole experiment in a SEPARATE PROCESS so the GUI never freezes.

    GUI process                                   experiment process (this file)
    -----------                                   ------------------------------
    Controller --- cmd_q ("stop" / "kill") --->   listener thread
    Controller <--- evt_q (dict messages) -----   Experiment.run()  ->  Engine (3 modes)

Messages sent on evt_q (always a dict with a "kind"):
    status     {text}                         what is happening before a run starts (data generation...)
    log        {message, level}               line for the event log
    plan       {total_runs, algorithms, specs}
    run_start  {index, total, rep, reps, algo, mode, workers, chunk, scheduling, n_chunks, ...}
    engine     {ev}                           raw engine event: progress | sample | worker_failed | recovered
    run_done   {record}                       one finished configuration (averaged over the repetitions)
    done / stopped / error
"""
import os
import queue
import random
import statistics
import threading
import time
import traceback

import numpy as np

from gui import plan as P

MAX_TIMELINE_TASKS = 4000      # tasks kept per run for the worker-timeline chart (the CSV never has them)


# ======================================================================================
# data / problem construction
# ======================================================================================
def load_edge_list(path, directed=False):
    """Text/CSV edge list ('u v' per line, '#' comments, optional header) -> adjacency dict 0..n-1."""
    import re
    edges, ids = [], set()
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line[0] in "#%":
                continue
            parts = re.split(r"[,\s;]+", line)
            if len(parts) < 2:
                continue
            try:
                u, v = int(parts[0]), int(parts[1])
            except ValueError:
                continue                        # header line
            edges.append((u, v))
            ids.update((u, v))
    if not edges:
        raise ValueError("The graph file contains no edges (expected one 'u v' pair per line).")
    index = {old: new for new, old in enumerate(sorted(ids))}
    adj = [set() for _ in index]
    for u, v in edges:
        if u == v:
            continue
        a, b = index[u], index[v]
        adj[a].add(b)
        if not directed:
            adj[b].add(a)
    return {i: sorted(s) for i, s in enumerate(adj)}


def n_edges_of(graph, directed):
    m = sum(len(v) for v in graph.values())
    return m if directed else m // 2


def signature(algo, result):
    """Compact, comparable form of a result (the full result is never sent to the GUI)."""
    if algo == "kmeans":
        return {"c": np.asarray(result["centroids"], dtype=float), "sse": float(result["sse"])}
    if algo == "bfs":
        return np.array([result[s] for s in sorted(result)], dtype=np.int32)
    return np.fromiter((result[k] for k in sorted(result)), dtype=float, count=len(result))


def same_result(algo, a, b, iters_a, iters_b):
    """Spec section 8: identical centers + iterations / identical distances / PageRank within 1e-9."""
    try:
        if algo == "kmeans":
            return (iters_a == iters_b and a["c"].shape == b["c"].shape
                    and bool(np.allclose(a["c"], b["c"], atol=1e-9, rtol=0))
                    and abs(a["sse"] - b["sse"]) <= 1e-9 * max(1.0, abs(b["sse"])))
        if algo == "bfs":
            return a.shape == b.shape and bool(np.array_equal(a, b))
        if algo == "degree":
            return a.shape == b.shape and bool(np.allclose(a, b, atol=1e-12, rtol=0))
        return a.shape == b.shape and iters_a == iters_b and float(np.max(np.abs(a - b))) < 1e-9
    except Exception:
        return False


# ======================================================================================
class Experiment:
    def __init__(self, cfg, evt_q, cmd_q):
        self.cfg, self.q, self.cmd_q = cfg, evt_q, cmd_q
        self.stop_flag, self.done = threading.Event(), threading.Event()
        self.engine = None
        self.runner_active = False          # True while the monitoring fault runner is running
        self.ref = {}                       # (algo, size, K) -> (signature, iterations) of the sequential run
        self.records = []

    # ---------------- messaging ----------------
    def send(self, kind, **kw):
        try:
            self.q.put({"kind": kind, **kw})
        except Exception:
            pass

    def log(self, message, level="info"):
        self.send("log", message=message, level=level)

    def _on_engine_event(self, ev):
        if ev.get("type") == "sample" and "cpu" not in ev:      # the monitoring runner calls it cpu_percent
            ev = {**ev, "cpu": ev.get("cpu_percent", 0.0)}
        self.send("engine", ev=ev)

    # ---------------- commands from the GUI ----------------
    def _listen(self):
        while not self.done.is_set():
            try:
                cmd = self.cmd_q.get(timeout=0.5)
            except queue.Empty:
                continue
            except (EOFError, OSError):
                return
            if cmd == "stop":
                self.stop_flag.set()
                threading.Thread(target=self._push_stop, daemon=True).start()
            elif cmd == "kill":
                eng = self.engine
                ok = False
                try:
                    ok = bool(eng and eng.kill_worker())
                except Exception:
                    pass
                if self.runner_active:
                    self.log("Manual kill is not available in the monitoring fault runner - use the timed kill "
                             "('Kill after') or untick that option.", "warn")
                else:
                    self.log("Worker process killed by the user." if ok else
                             "No worker could be killed (sequential mode, or no run is active right now).", "warn")

    def _push_stop(self):
        """Engine.stop() only works once a run exists, so repeat it until the experiment has ended."""
        t0 = time.time()
        while not self.done.is_set() and time.time() - t0 < 120:
            eng = self.engine
            if eng:
                eng.stop()
            time.sleep(0.2)

    # ---------------- problem construction ----------------
    def build_data(self, n_points=None):
        """-> dict: n_items, n_nodes, n_sources, data / graph, label. n_points overrides the K-Means size."""
        cfg = self.cfg
        if cfg["problem"] == "K-Means":
            from datasets.kmeans_data import generate_dataset, load_dataset
            if cfg.get("file"):
                self.send("status", text="Loading dataset file...")
                data = load_dataset(cfg["file"])
            else:
                n = n_points or cfg["n_points"]
                self.send("status", text=f"Generating {n:,} points...")
                data = generate_dataset(n, cfg["dims"], cfg["k"], cfg["seed"])
            src = os.path.basename(cfg["file"]) if cfg.get("file") else "synthetic"
            return dict(data=data, n_items=len(data), n_nodes=0, n_sources=0, n_edges=0,
                        label=f"{len(data):,} pts, {data.shape[1]}D", src=src)

        from algorithms.graph.graph_generator import generate_random_graph
        directed = cfg.get("directed", False)
        if cfg.get("file"):
            self.send("status", text="Loading graph file...")
            graph = load_edge_list(cfg["file"], directed)
        else:
            self.send("status", text=f"Generating graph ({cfg['n_nodes']:,} nodes, {cfg['n_edges']:,} edges)...")
            graph = generate_random_graph(cfg["n_nodes"], cfg["n_edges"], directed=directed, seed=cfg["seed"])
        n = len(graph)
        sources = random.Random(cfg["seed"]).sample(range(n), min(cfg["n_sources"], n))
        return dict(graph=graph, sources=sources, n_items=n, n_nodes=n, n_sources=len(sources),
                    n_edges=n_edges_of(graph, directed),
                    label=f"{n:,} nodes, {n_edges_of(graph, directed):,} edges" + (", directed" if directed else ""))

    def build_problem(self, algo, d, k=None):
        cfg = self.cfg
        if algo == "kmeans":
            from problems.kmeans_problem import KMeansProblem
            k = k or cfg["k"]
            return KMeansProblem(d["data"], k, seed=cfg["seed"]), f"{d['label']}, K={k} ({d['src']})"
        from problems.graph_problem import BFSProblem, DegreeCentralityProblem, PageRankProblem
        self.send("status", text=f"Preparing {P.ALGO_NAMES[algo]}...")
        if algo == "bfs":
            return BFSProblem(d["graph"], d["sources"]), f"{d['label']}, {d['n_sources']} sources"
        if algo == "pagerank":
            return PageRankProblem(d["graph"], damping=cfg["damping"]), f"{d['label']}, damping {cfg['damping']}"
        return DegreeCentralityProblem(d["graph"]), d["label"]

    def run_monitoring_fault(self, problem, spec, eff, inject):
        """Distributed run with the fault-tolerance runner of the monitoring package: it confirms which
        chunks were rescheduled and emits task_rescheduled / recovered events."""
        from engine.engine_common import _stable_worker_labels
        from monitoring.fault_recovery import run_recovering_dask
        sched = "static_balanced" if spec["scheduling"] == "balanced" else spec["scheduling"]
        self.runner_active = True
        try:
            res, _ = run_recovering_dask(problem, workers=spec["workers"], chunk_size=eff, scheduling=sched,
                                         inject_fault_at=inject, on_event=self._on_engine_event,
                                         max_iterations=self.cfg.get("max_iter", 100))
        finally:
            self.runner_active = False
        try:
            res.tasks = _stable_worker_labels(res.tasks)
        except Exception:
            pass
        if not res.compute_time:
            res.compute_time = sum(t[3] - t[2] for t in res.tasks)
        return res

    # ---------------- the experiment ----------------
    def run(self):
        threading.Thread(target=self._listen, daemon=True).start()
        try:
            self._run()
        except Exception as e:
            self.send("error", message=f"{type(e).__name__}: {e}", trace=traceback.format_exc())
        finally:
            self.done.set()

    def _run(self):
        from engine.engine import Engine
        cfg = self.cfg
        algos = P.algorithms_for(cfg)
        specs = P.build_specs(cfg)
        reps = cfg["repetitions"]
        total = P.count_runs(cfg)
        self.send("plan", total_runs=total, algorithms=algos, specs=specs)
        self.log(f"Plan: {total} runs ({len(specs)} configuration(s) x {reps} repetition(s) per dataset / algorithm).")
        index = 0
        for n_override in P.data_variants(cfg):
            if self.stop_flag.is_set():
                break
            d = self.build_data(n_override)
            for algo in algos:
                for k in (P.k_values(cfg) if algo == "kmeans" else [None]):
                    if self.stop_flag.is_set():
                        break
                    if algo == "kmeans" and (k or cfg["k"]) > d["n_items"]:
                        self.log(f"Skipping K={k}: more clusters than points ({d['n_items']:,}).", "warn")
                        index += len(specs) * reps
                        continue
                    problem, dataset_label = self.build_problem(algo, d, k)
                    refkey = (algo, d["n_items"], k)
                    for spec in specs:
                        if self.stop_flag.is_set():
                            break
                        index = self._run_spec(Engine, index, total, algo, problem, dataset_label, refkey, spec, d)

        self.send("stopped" if self.stop_flag.is_set() else "done", n_records=len(self.records))

    def _run_spec(self, Engine, index, total, algo, problem, dataset_label, refkey, spec, d):
        cfg, reps = self.cfg, self.cfg["repetitions"]
        nominal = P.nominal_chunk(cfg, spec["chunk"], d["n_items"])
        eff = P.effective_chunk(algo, nominal, d["n_nodes"], d["n_sources"])
        n_chunks = len(problem.split(eff))
        inject = None
        if cfg.get("inject_fault") and spec["mode"] != "sequential":
            inject = float(cfg.get("fault_at", 1.0))
        use_runner = (inject is not None and spec["mode"] == "dask" and spec["workers"] >= 2
                      and cfg.get("fault_runner") == "monitoring")
        if inject is not None and spec["mode"] == "dask" and spec["workers"] < 2 and cfg.get("fault_runner") == "monitoring":
            self.log("The monitoring fault runner needs >= 2 workers; using the engine's fault injection instead.", "warn")
        runs, ok, sse = [], None, None
        for rep in range(reps):
            if self.stop_flag.is_set():
                break
            index += 1
            exp_iters = self.ref.get(refkey, (None, None))[1]
            self.send("run_start", index=index, total=total, rep=rep + 1, reps=reps,
                      algo=P.ALGO_NAMES[algo], mode=spec["mode"], workers=spec["workers"],
                      chunk=nominal, scheduling=spec["scheduling"], n_chunks=n_chunks,
                      expected_iters=1 if algo not in P.ITERATIVE else exp_iters,
                      max_iter=cfg.get("max_iter", 100), fault=inject is not None)
            try:
                res = None
                if use_runner:
                    self.engine = None
                    try:
                        res = self.run_monitoring_fault(problem, spec, eff, inject)
                    except RuntimeError as e:
                        if "maximum iterations" not in str(e):
                            raise
                        # the runner insists on convergence; the engine keeps the result of a non-converged run
                        self.log("The monitoring fault runner needs the problem to converge within 'Max iterations' "
                                 "(it did not) - repeating this run with the engine's own fault injection. "
                                 "Raise 'Max iterations' to use the monitoring runner.", "warn")
                        use_runner = False
                if res is None:
                    self.engine = Engine(on_event=self._on_engine_event)
                    res = self.engine.run(problem, spec["mode"], spec["workers"], eff, spec["scheduling"],
                                          cfg.get("max_iter", 100), inject_fault_at=inject)
            except Exception as e:
                self.log(f"Run failed ({spec['mode']}, {spec['workers']} workers, chunk {nominal:,}): "
                         f"{type(e).__name__}: {e}", "error")
                if "maximum iterations" in str(e):
                    self.log("The monitoring fault runner needs the problem to CONVERGE within 'Max iterations'. Raise "
                             "'Max iterations', use data that converges quickly (e.g. 1,000,000 points, 2 dimensions, "
                             "K=5), or untick 'use the monitoring fault runner' (the engine's injection keeps the "
                             "result even without convergence).", "warn")
                if "not injected" in str(e):
                    self.log("The run was too short for the worker to be killed while it was busy. For the "
                             "fault-tolerance demo use a longer workload (e.g. 300,000+ points with 3 dimensions) "
                             "or a smaller 'Kill after' value.", "warn")
                break
            finally:
                self.engine = None
            if res.stopped:
                break
            if inject is not None and not any(e["type"] == "worker_failed" for e in res.events):
                self.log("The run finished before the fault time - no worker was killed. "
                         "Use a smaller 'kill after' value or a larger dataset.", "warn")
            if rep == 0:
                if algo == "kmeans":
                    sse = float(res.result["sse"])
                sig = signature(algo, res.result)
                if spec["mode"] == "sequential" and refkey not in self.ref:
                    self.ref[refkey] = (sig, res.iterations)
                    ok = True
                elif refkey in self.ref:
                    ok = same_result(algo, sig, self.ref[refkey][0], res.iterations, self.ref[refkey][1])
                    if not ok:
                        self.log(f"WARNING: {spec['mode']} result differs from the sequential result!", "error")
                else:
                    ok = None
                del sig
            res.result = None
            runs.append(res)
        if len(runs) == reps:                      # only complete configurations are kept
            rec = self.make_record(algo, dataset_label, spec, nominal, eff, n_chunks, runs, ok, sse)
            rec["fault_runner"] = "monitoring" if use_runner else ("engine" if inject is not None else None)
            self.records.append(rec)
            self.send("run_done", record=rec)
        return index

    # ---------------- result record ----------------
    def make_record(self, algo, dataset, spec, nominal, eff, n_chunks, runs, ok, sse):
        cfg = self.cfg
        mean = lambda f: statistics.fmean(getattr(r, f) for r in runs)
        last = runs[-1]
        workers = 1 if spec["mode"] == "sequential" else spec["workers"]
        tasks = sorted(last.tasks, key=lambda t: t[2])
        durations = [t[3] - t[2] for t in tasks]
        t0 = tasks[0][2] if tasks else 0.0
        timeline = [(t[0], t[1], round(t[2] - t0, 4), round(t[3] - t0, 4)) for t in tasks[:MAX_TIMELINE_TASKS]]
        run_time, compute = mean("run_time"), mean("compute_time")
        failures = sum(1 for r in runs for e in r.events if e["type"] == "worker_failed")
        totals = [r.total_time for r in runs]
        return {
            "run_id": 0,                                   # set by the GUI
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "problem": cfg["problem"], "algorithm": P.ALGO_NAMES[algo], "dataset": dataset,
            "group": f"{P.ALGO_NAMES[algo]} | {dataset}",
            "mode": P.MODE_NAMES[spec["mode"]], "workers": workers, "chunk_size": nominal, "effective_chunk": eff,
            "scheduling": spec["scheduling"] if spec["mode"] != "sequential" else "-",
            "reps": len(runs), "seed": cfg["seed"],
            "total_time": statistics.fmean(totals),
            "total_time_std": statistics.pstdev(totals) if len(totals) > 1 else 0.0,
            "setup_time": mean("setup_time"), "run_time": run_time,
            "iterations": last.iterations, "n_chunks": n_chunks, "sse": sse,
            "n_tasks": len(tasks), "compute_time": compute,
            "mean_task_ms": 1000 * statistics.fmean(durations) if durations else 0.0,
            "max_task_ms": 1000 * max(durations) if durations else 0.0,
            "comm_overhead": mean("comm_overhead_est"),
            "comm_pct": 100 * mean("comm_overhead_est") / run_time if run_time > 0 else 0.0,
            "imbalance": mean("imbalance_est"),
            "utilization": compute / (run_time * workers) if run_time > 0 else 0.0,
            "peak_ram_mb": max(r.peak_ram_mb for r in runs),
            "failed_tasks": sum(r.failed_tasks for r in runs),
            "recovered_tasks": sum(r.recovered_tasks for r in runs),
            "worker_failures": failures,
            "fault_injected": failures > 0,
            "matches_sequential": ok,
            "tasks": timeline, "tasks_truncated": len(tasks) > MAX_TIMELINE_TASKS,
            "events": [e for e in last.events if e["type"] in ("worker_failed", "recovered")],
        }


def run_experiment(cfg, evt_q, cmd_q):
    """Entry point of the experiment process (multiprocessing target)."""
    Experiment(cfg, evt_q, cmd_q).run()
