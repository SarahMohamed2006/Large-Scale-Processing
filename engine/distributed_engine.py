"""Mode 3 - Distributed: Dask Distributed (LocalCluster accepted). Includes fault tolerance."""
import time

import psutil

from .engine_common import BaseRunner, exec_batch, STATIC_LIKE


class DistributedRunner(BaseRunner):
    mode = "dask"
    _client = _cluster = _ctx_f = None

    def _setup(self, problem, shared, n):
        from dask.distributed import Client, LocalCluster
        self._cluster = LocalCluster(n_workers=n, threads_per_worker=1, processes=True,
                                     dashboard_address=None)
        self._client = Client(self._cluster)
        self._ctx_f = self._client.scatter((problem, shared), broadcast=True)  # data sent once

    def _teardown(self):
        if self._client:
            self._client.close()
            self._cluster.close()
            self._client = self._cluster = None

    def _active_workers(self, n):
        try:
            return len(self._client.scheduler_info()["workers"])
        except Exception:
            return 0

    # ---- fault tolerance demo (spec 6.4) ----
    def kill_worker(self):
        """Crash one worker process while tasks are running. Dask reschedules its tasks."""
        if self._client is None:
            return False
        try:
            addr = sorted(self._client.scheduler_info()["workers"])[0]
            lost = len(self._client.processing().get(addr, ()))   # tasks running on it right now
            import os
            pid = list(self._client.run(os.getpid, workers=[addr]).values())[0]
            psutil.Process(pid).kill()
        except Exception:
            return False
        self._count(failed=lost, rescheduled=lost)
        self._report_failure(addr)
        return True

    # exceptions that mean "the worker was lost", not "the user's code failed"
    _WORKER_LOSS = ("KilledWorker", "CancelledError", "CommClosedError")

    def _round(self, tagged, state, scheduling, n):
        c = self._client
        state_f = c.scatter(state, broadcast=True)  # updated state -> every worker
        jobs = self._batches(tagged, scheduling, n)
        static = scheduling in STATIC_LIKE
        addrs = sorted(c.scheduler_info()["workers"]) if static else None

        def submit(slot, batch):
            kw = dict(pure=False, retries=self.max_retries)
            if static:
                # allow_other_workers=True: the batch is PLANNED for one worker, but if that worker
                # dies Dask may move it to a survivor (False would make it wait forever).
                kw.update(workers=[addrs[slot % len(addrs)]], allow_other_workers=True)
            return c.submit(exec_batch, batch, state_f, self._ctx_f, **kw)

        futs = [submit(slot, b) for slot, b in jobs]
        tries = [0] * len(jobs)
        out, left, last_progress = [], set(range(len(jobs))), time.time()
        while left:
            self._check_stop()
            for i in list(left):
                f = futs[i]
                if f.status == "finished":
                    res = f.result()
                    out += res
                    self._completed += len(res)
                    last_progress = time.time()
                    left.discard(i)
                elif f.status in ("error", "cancelled"):
                    try:
                        exc = f.exception()
                    except Exception as e:      # a cancelled future raises when asked
                        exc = e
                    if type(exc).__name__ in self._WORKER_LOSS and tries[i] < self.max_retries + 1:
                        tries[i] += 1           # worker lost -> submit this batch again
                        self._count(failed=1, rescheduled=1)
                        futs[i] = submit(*jobs[i])
                    else:
                        self._count(failed=1)
                        raise exc
            self._check_stall(last_progress)
            time.sleep(0.01)
        return out
