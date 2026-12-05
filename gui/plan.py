"""Turns the options of the Configure screen into a list of runs (the "experiment plan").

Pure Python, no heavy imports: it is used by the Configure screen (to preview how many runs
and tasks will be created) and by the experiment process (to actually run them).

Sweeps are one-factor-at-a-time around the base configuration, so the plan stays small:
    base            mode / workers / chunk / scheduling exactly as typed on screen 1
    sweep workers   same base, only the number of workers changes   -> speedup & efficiency chart
    sweep chunks    same base, only the chunk size changes          -> chunk-size chart
    sweep sched.    same base, static / dynamic / balanced          -> scheduling + load balancing
"""
import math

MODE_KEYS = {"Sequential": "sequential", "Multi-core": "multicore", "Distributed": "dask"}
MODE_NAMES = {"sequential": "Sequential", "multicore": "Multi-core", "dask": "Distributed"}
MODE_ORDER = ["sequential", "multicore", "dask"]
SCHEDULINGS = ["dynamic", "static", "balanced"]
ALGO_NAMES = {"kmeans": "K-Means", "bfs": "BFS", "pagerank": "PageRank", "degree": "Degree centrality"}
GRAPH_ALGOS = {"All": ["bfs", "pagerank", "degree"], "BFS": ["bfs"], "PageRank": ["pagerank"],
               "Degree centrality": ["degree"]}
ITERATIVE = {"kmeans", "pagerank"}          # one-shot: bfs, degree


def parse_int_list(text):
    """'1, 2, 4,8' -> [1, 2, 4, 8]  (ValueError if empty / not positive integers)."""
    vals = [int(x) for x in text.replace(";", ",").split(",") if x.strip()]
    if not vals or any(v < 1 for v in vals):
        raise ValueError("expected positive integers separated by commas")
    return sorted(set(vals))


def algorithms_for(cfg):
    if cfg["problem"] == "K-Means":
        return ["kmeans"]
    return list(GRAPH_ALGOS[cfg["algorithm"]])


def build_specs(cfg):
    """-> list of dicts {mode, workers, chunk (0 = auto), scheduling}; the sequential reference first."""
    modes = MODE_ORDER if cfg["mode"] == "Compare all three" else [MODE_KEYS[cfg["mode"]]]
    w, c, s = cfg["n_workers"], cfg["chunk_size"], cfg["scheduling"]
    sw, sc, ss = cfg.get("sweep_workers"), cfg.get("sweep_chunks"), cfg.get("sweep_sched")
    specs, seen = [], set()

    def add(mode, workers, chunk, sched):
        if mode == "sequential":
            workers, sched = 1, "dynamic"
        key = (mode, workers, chunk, sched)
        if key not in seen:
            seen.add(key)
            specs.append(dict(mode=mode, workers=workers, chunk=chunk, scheduling=sched))

    if "sequential" in modes or cfg.get("verify", True) or sw:
        add("sequential", 1, c, "dynamic")                    # reference result + T(1) for speedup
    for m in modes:
        if m == "sequential":
            continue
        add(m, w, c, s)
        for x in sw or []:
            add(m, x, c, s)
        for x in sc or []:
            add(m, w, x, s)
        if ss:
            for x in SCHEDULINGS:
                add(m, w, c, x)
    return specs


def data_variants(cfg):
    """K-Means: the dataset sizes to run (None = the size typed on screen / the loaded file)."""
    if cfg["problem"] == "K-Means" and not cfg.get("file") and cfg.get("sweep_points"):
        return list(cfg["sweep_points"])
    return [None]


def k_values(cfg):
    if cfg["problem"] != "K-Means":
        return [None]
    return list(cfg.get("sweep_k") or [cfg["k"]])


def count_runs(cfg):
    algos = algorithms_for(cfg)
    per_variant = sum(len(k_values(cfg)) if a == "kmeans" else 1 for a in algos)
    return len(data_variants(cfg)) * per_variant * len(build_specs(cfg)) * cfg["repetitions"]


def max_workers(cfg):
    return max([s["workers"] for s in build_specs(cfg)] + [1])


def n_items(cfg):
    """Number of data points / nodes that get split into chunks (None if loaded from a file)."""
    if cfg.get("file"):
        return None
    if cfg["problem"] == "K-Means":
        sizes = [v for v in data_variants(cfg) if v]
        return max(sizes) if sizes else cfg["n_points"]
    return cfg["n_nodes"]


def nominal_chunk(cfg, chunk, n):
    """Chunk size shown to the user. 0 = auto: about 4 chunks per worker (for the largest worker count)."""
    return chunk if chunk > 0 else max(1, n // (max_workers(cfg) * 4))


def effective_chunk(algo, chunk, n_nodes, n_sources):
    """BFS chunks count SOURCE nodes, the others count nodes/points. To keep the same number of
    tasks for the same 'chunk size' on the screen, the BFS chunk is scaled by sources/nodes."""
    if algo == "bfs":
        return max(1, round(chunk * n_sources / max(1, n_nodes)))
    return chunk


def max_tasks_per_round(cfg):
    """Largest number of tasks of one round / iteration (for the 'too many tasks' warning)."""
    n = n_items(cfg)
    if n is None:
        return None
    chunks = [s["chunk"] for s in build_specs(cfg) if s["chunk"] > 0]
    if not chunks:
        return None
    return math.ceil(n / min(chunks))
