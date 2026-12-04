"""Dispatcher: picks the runner for the chosen mode. Each mode lives in its own file:
    sequential_engine.py | multicore_engine.py | distributed_engine.py
"""
from .engine_common import Problem, RunResult, Stopped  # noqa: F401 (re-exported)
from .sequential_engine import SequentialRunner
from .multicore_engine import MulticoreRunner
from .distributed_engine import DistributedRunner

RUNNERS = {"sequential": SequentialRunner, "multicore": MulticoreRunner, "dask": DistributedRunner}


class Engine:
    def __init__(self, on_event=None, max_retries=2, stall_timeout=300.0):
        self.on_event, self.max_retries, self.stall_timeout = on_event, max_retries, stall_timeout
        self._runner = None

    def run(self, problem, mode="sequential", n_workers=1, chunk_size=1000,
            scheduling="dynamic", max_iter=100, inject_fault_at=None):
        """scheduling: "static" | "dynamic" | "balanced" (static + longest-task-first from measured times)."""
        self._runner = RUNNERS[mode](self.on_event, self.max_retries, self.stall_timeout)
        return self._runner.run(problem, n_workers, chunk_size, scheduling, max_iter,
                                inject_fault_at)

    def stop(self):
        self._runner and self._runner.stop()

    def kill_worker(self):
        return bool(self._runner and self._runner.kill_worker())


def run_repeated(engine, problem, repeats=3, **cfg):
    """Spec section 7: repeat each run >= 3 times and average."""
    runs = [engine.run(problem, **cfg) for _ in range(repeats)]
    return sum(r.total_time for r in runs) / repeats, runs
