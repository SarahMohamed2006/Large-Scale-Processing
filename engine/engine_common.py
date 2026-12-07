"""Shared pieces for the 3 execution modes: Problem interface, RunResult, BaseRunner."""
import os
import sys
import threading
import time
from dataclasses import dataclass, field

import psutil

STATIC_LIKE = ("static", "balanced")  # schedulings where chunks are assigned to workers up front


# ---------------- Problem interface (teammates subclass this) ----------------
class Problem:
    name = "problem"

    def shared(self):
        """Big read-only data (dataset / graph). Sent ONCE to each worker."""
        return None

    def split(self, chunk_size):
        """Return a list of picklable chunk payloads (e.g. (lo, hi) ranges)."""
        raise NotImplementedError

    def init_state(self):
        """State sent to workers every round (K-Means centers, PageRank ranks).
        Must also RESET any counters the problem keeps between rounds."""
        return None

    def process(self, chunk, shared, state):
        """Work on ONE chunk, return a partial result. Must be a pure function."""
        raise NotImplementedError

    def update(self, state, partials):
        """Combine partials (ordered by chunk id) -> (new_state, done).
        One-shot problems (BFS, Monte Carlo) return (result, True)."""
        raise NotImplementedError

    def finalize(self, state):
        return state


class Stopped(Exception):
    pass


@dataclass
class RunResult:
    result: object = None
    mode: str = ""
    n_workers: int = 1
    chunk_size: int = 0
    scheduling: str = "dynamic"
    total_time: float = 0.0       # end-to-end: setup + run (fair vs. sequential)
    setup_time: float = 0.0       # starting the Pool / Dask cluster + sending the data
    run_time: float = 0.0         # computation only (total_time - setup_time)
    iterations: int = 0
    tasks: list = field(default_factory=list)   # (task_id, worker_label, start, end)
    compute_time: float = 0.0                   # sum of task durations
    comm_overhead_est: float = 0.0              # sum over rounds of (round wall time - busiest worker)
    imbalance_est: float = 0.0                  # sum over rounds of (busiest worker - average worker)
    peak_ram_mb: float = 0.0
    failed_tasks: int = 0                       # task attempts that failed / were lost with a worker
    recovered_tasks: int = 0                    # tasks that had to be rescheduled after a worker died
    stopped: bool = False
    events: list = field(default_factory=list)


# ---------------- worker-side task (same code in every mode) ----------------
def wid():
    """Worker id. Never IMPORTS dask here (the import costs ~0.4 s and would land inside the
    timed task); inside a Dask worker the module is already loaded, elsewhere we use the pid."""
    d = sys.modules.get("distributed")
    if d is not None:
        try:
            return str(d.get_worker().name)
        except Exception:
            pass
    return str(os.getpid())


def exec_batch(batch, state, ctx):
    """Run [(task_id, chunk)] -> [((tid, worker, t0, t1), partial)]."""
    problem, shared = ctx
    out = []
    for tid, chunk in batch:
        t0 = time.time()
        partial = problem.process(chunk, shared, state)
        out.append(((tid, wid(), t0, time.time()), partial))
    return out


def _stable_worker_labels(tasks):
    """pid / dask names -> worker-1, worker-2 ... (by first use) so the timeline is comparable."""
    names = {}
    for t in sorted(tasks, key=lambda t: t[2]):
        names.setdefault(t[1], f"worker-{len(names) + 1}")
    return [(t[0], names[t[1]], t[2], t[3]) for t in tasks]


# ---------------- base runner: loop, stop, monitoring ----------------
class BaseRunner:
    mode = ""

    def __init__(self, on_event=None, max_retries=2, stall_timeout=300.0):
        """on_event(dict): progress | sample (CPU/RAM/workers) | worker_failed | recovered.
        stall_timeout: seconds without ANY task finishing before the run is aborted (None = off)."""
        self.on_event = on_event or (lambda e: None)
        self.max_retries = max_retries
        self.stall_timeout = stall_timeout
        self._stop = threading.Event()   # a runner is used for ONE run, so a Stop pressed early is kept
        self._lock = threading.Lock()
        self._events, self._peak_ram = [], 0.0
        self._completed = self._failed = self._rescheduled = 0
        self._failure_open = self._drop_seen = False
        self._costs = {}                 # chunk id -> last measured duration (for "balanced")
        self.scheduling = "dynamic"

    # controls
    def stop(self):
        self._stop.set()

    def kill_worker(self):
        return False  # implemented by multicore / distributed

    # helpers
    def _emit(self, ev):
        with self._lock:
            self._events.append(ev)
        try:
            self.on_event(ev)
        except Exception:
            pass

    def _count(self, failed=0, rescheduled=0):
        with self._lock:
            self._failed += failed
            self._rescheduled += rescheduled

    def _report_failure(self, worker=None):
        """Emit ONE worker_failed event per failure episode (until the recovery is seen)."""
        with self._lock:
            if self._failure_open:
                return
            self._failure_open = True
            self._drop_seen = False
        self._emit({"type": "worker_failed", "worker": worker, "t": time.time()})

    def _check_stop(self):
        if self._stop.is_set():
            raise Stopped()

    def _check_stall(self, last_progress):
        if self.stall_timeout and time.time() - last_progress > self.stall_timeout:
            raise TimeoutError(f"no task finished for {self.stall_timeout}s - run aborted")

    def _batches(self, tagged, scheduling, n):
        """-> [(slot, [(tid, chunk), ...])]. slot = worker index for static/balanced."""
        if scheduling == "static":      # round-robin, fixed BEFORE execution
            groups = [tagged[i::n] for i in range(n)]
        elif scheduling == "balanced":  # static, but longest-task-first using measured chunk times
            loads, groups = [0.0] * n, [[] for _ in range(n)]
            for t in sorted(tagged, key=lambda t: (-self._costs.get(t[0], 1.0), t[0])):
                i = min(range(n), key=lambda j: loads[j])
                groups[i].append(t)
                loads[i] += self._costs.get(t[0], 1.0)
            for g in groups:
                g.sort(key=lambda t: t[0])
        else:                           # dynamic: a free worker takes the next chunk
            return [(i, [t]) for i, t in enumerate(tagged)]
        return [(i, g) for i, g in enumerate(groups) if g]

    def _monitor(self, n, flag):
        me = psutil.Process()
        psutil.cpu_percent()
        last = n
        while not flag.is_set():
            try:
                ram = sum(p.memory_info().rss for p in [me] + me.children(recursive=True)
                          if p.is_running()) / 1e6
            except Exception:
                ram = 0.0
            self._peak_ram = max(self._peak_ram, ram)
            w = self._active_workers(n)
            if flag.is_set():                   
                break
            if w < n:
                self._drop_seen = True
            if w < last:
                self._report_failure()
            if self._failure_open and self._drop_seen and w >= n:
                self._failure_open = False
                self._emit({"type": "recovered", "workers": w, "rescheduled": self._rescheduled,
                            "t": time.time()})
            last = w
            self._emit({"type": "sample", "t": time.time(), "cpu": psutil.cpu_percent(),
                        "ram_mb": ram, "active_workers": w,
                        "completed": self._completed, "failed": self._failed,
                        "rescheduled": self._rescheduled})
            flag.wait(0.5)

    # hooks for subclasses
    def _setup(self, problem, shared, n):
        pass

    def _round(self, tagged, state, scheduling, n):
        raise NotImplementedError

    def _teardown(self):
        pass

    def _active_workers(self, n):
        return n

    def _start_extras(self, inject_fault_at):
        """Fault injection timer (spec 6.4), counted from the end of setup."""
        if inject_fault_at is None:
            return None
        t = threading.Timer(inject_fault_at, self.kill_worker)
        t.daemon = True
        t.start()
        return t

    # template
    def run(self, problem, n_workers=1, chunk_size=1000, scheduling="dynamic",
            max_iter=100, inject_fault_at=None):
        self._events, self._peak_ram = [], 0.0
        self._completed = self._failed = self._rescheduled = 0
        self._failure_open = self._drop_seen = False
        self._costs = {}
        self.scheduling = scheduling
        res = RunResult(mode=self.mode, n_workers=n_workers, chunk_size=chunk_size,
                        scheduling=scheduling)
        eff_workers = 1 if self.mode == "sequential" else n_workers
        shared = problem.shared()
        tagged = list(enumerate(problem.split(chunk_size)))
        state = problem.init_state()
        flag, extra = threading.Event(), None
        t0 = t_run = time.time()
        try:
            self._setup(problem, shared, n_workers)
            t_run = time.time()
            res.setup_time = t_run - t0
            threading.Thread(target=self._monitor, args=(n_workers, flag), daemon=True).start()
            extra = self._start_extras(inject_fault_at)
            done, it = False, 0
            while not done and it < max_iter:
                self._check_stop()
                it += 1
                t_round = time.time()
                out = self._round(tagged, state, scheduling, n_workers)
                wall = time.time() - t_round
                out.sort(key=lambda r: r[0][0])  # chunk order -> identical results in all modes
                res.tasks += [r[0] for r in out]
                # overhead vs. imbalance of this round
                busy = {}
                for (tid, w, a, b), _ in out:
                    busy[w] = busy.get(w, 0.0) + (b - a)
                    self._costs[tid] = b - a
                if busy:
                    mx = max(busy.values())
                    res.comm_overhead_est += max(0.0, wall - mx)
                    res.imbalance_est += max(0.0, mx - sum(busy.values()) / eff_workers)
                state, done = problem.update(state, [r[1] for r in out])
                self._emit({"type": "progress", "mode": self.mode, "iteration": it,
                            "completed": self._completed, "failed": self._failed,
                            "elapsed": time.time() - t_run})
            t_end = time.time()
            res.iterations = it
            res.result = problem.finalize(state)
        except Stopped:
            t_end = time.time()
            res.stopped = True
        finally:
            flag.set()
            if extra:
                extra.cancel()
            self._teardown()
        res.total_time = t_end - t0
        res.run_time = t_end - t_run
        res.tasks = _stable_worker_labels(res.tasks)
        res.compute_time = sum(t[3] - t[2] for t in res.tasks)
        res.peak_ram_mb = self._peak_ram
        res.failed_tasks = self._failed
        res.recovered_tasks = self._rescheduled
        res.events = list(self._events)
        return res
