"""Mode 1 - Sequential: one process, no parallel execution. The reference result."""
from .engine_common import BaseRunner, exec_batch


class SequentialRunner(BaseRunner):
    mode = "sequential"

    def _setup(self, problem, shared, n):
        self._ctx = (problem, shared)

    def _active_workers(self, n):
        return 1

    def _round(self, tagged, state, scheduling, n):
        out = []
        for t in tagged:
            self._check_stop()
            out += exec_batch([t], state, self._ctx)
            self._completed += 1
        return out
