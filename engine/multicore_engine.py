"""Mode 2 - Multi-core: Python multiprocessing, chunks run on several CPU processes.

dynamic            : ONE Pool(n) - a free process takes the next chunk.
static / balanced  : n Pools of 1 process each - batch i always runs on process i
                     (a plain Pool would hand batches to whichever process is free,
                     which is not static scheduling).
Fault tolerance    : a dead worker process is detected, the unfinished tasks are
                     resubmitted, duplicate results are ignored (first result wins).
"""
import time
from multiprocessing import Pool

import psutil

from .engine_common import BaseRunner, exec_batch, STATIC_LIKE

_CTX = None  # (problem, shared) living inside each worker process


def _init_worker(problem, shared):
    global _CTX
    _CTX = (problem, shared)


def _task(batch, state):
    return exec_batch(batch, state, _CTX)


class MulticoreRunner(BaseRunner):
    mode = "multicore"
    _pools = ()

    def _setup(self, problem, shared, n):
        static = self.scheduling in STATIC_LIKE
        sizes = [1] * n if static else [n]
        self._pools = [Pool(s, initializer=_init_worker, initargs=(problem, shared)) for s in sizes]
        self._watch = {}        # pid -> (process, pool index)
        self._handled = set()   # pids whose death was already handled

    def _teardown(self):
        for p in self._pools:
            p.terminate()
        for p in self._pools:
            p.join()
        self._pools = ()

    def _procs(self):
        out = []
        for i, pool in enumerate(self._pools):
            try:
                out += [(p, i) for p in list(pool._pool)]
            except Exception:
                pass
        return out

    def _active_workers(self, n):
        try:
            return sum(1 for p, _ in self._procs() if p.is_alive())
        except Exception:
            return 0

    def kill_worker(self):
        """Crash one worker process (fault-tolerance demo)."""
        for p, _ in self._procs():
            if p.is_alive():
                try:
                    psutil.Process(p.pid).kill()
                    return True
                except Exception:
                    return False
        return False

    def _check_dead(self, pending, submit, static):
        for p, pi in self._procs():
            self._watch.setdefault(p.pid, (p, pi))
        for pid, (p, pi) in list(self._watch.items()):
            if pid in self._handled or p.is_alive():
                continue
            self._handled.add(pid)
            lost = [i for i, j in pending.items() if not static or j["slot"] % len(self._pools) == pi]
            for i in lost:                       # unknown which one was running -> redo all unfinished
                submit(i)
            self._count(failed=1, rescheduled=len(lost))
            self._report_failure(str(pid))
            self._drop_seen = True

    def _round(self, tagged, state, scheduling, n):
        static = scheduling in STATIC_LIKE
        pending = {}  # job id -> {"batch", "slot", "tries", "ars"}

        def submit(i):
            job = pending[i]
            pool = self._pools[job["slot"] % len(self._pools)] if static else self._pools[0]
            job["ars"].append(pool.apply_async(_task, (job["batch"], state)))

        for i, (slot, b) in enumerate(self._batches(tagged, scheduling, n)):
            pending[i] = {"batch": b, "slot": slot, "tries": 0, "ars": []}
            submit(i)

        out, last_progress = [], time.time()
        while pending:
            self._check_stop()
            self._check_dead(pending, submit, static)
            for i in list(pending):
                job = pending[i]
                ar = next((a for a in job["ars"] if a.ready()), None)
                if ar is None:
                    continue
                try:
                    res = ar.get()
                except Exception:
                    job["ars"].remove(ar)
                    self._count(failed=len(job["batch"]))
                    if job["ars"]:
                        continue
                    if job["tries"] >= self.max_retries:
                        raise
                    job["tries"] += 1
                    self._count(rescheduled=len(job["batch"]))
                    submit(i)
                    continue
                out += res                       # first finished copy wins, the others are ignored
                self._completed += len(res)
                del pending[i]
                last_progress = time.time()
            self._check_stall(last_progress)
            time.sleep(0.003)
        return out
