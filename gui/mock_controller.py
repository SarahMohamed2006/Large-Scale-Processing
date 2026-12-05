"""Fake controller with the same interface as controller.Controller - for working on the GUI without
running the engine:   python main.py --mock"""
import random
import time

from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from gui import plan as P


class MockController(QObject):
    run_completed = pyqtSignal(dict)
    finished = pyqtSignal(list)
    stopped = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.running = False
        self._reset()

    def _reset(self):
        self.snapshot = dict(progress=0.0, mode="-", run_label="-", iteration=0, active_workers=0, completed=0,
                             failed=0, rescheduled=0, cpu=0.0, ram_mb=0.0, peak_ram=0.0, elapsed=0.0,
                             run_elapsed=0.0, status="Idle", fault_state="ok", events=[], samples=[], running=False)

    def start(self, config):
        self._reset()
        self.config, self.t0, self.running = config, time.time(), True
        self.specs = P.build_specs(config)
        self.algos = P.algorithms_for(config)
        self.jobs = [(a, s) for a in self.algos for s in self.specs]
        self.i, self.records = 0, []
        self.snapshot.update(status="Running (MOCK data)", running=True)
        self.timer.start(200)

    def stop(self):
        self.timer.stop()
        self.running = False
        self.stopped.emit()

    def kill_worker(self):
        s = self.snapshot
        if s["active_workers"] > 1:
            s["active_workers"] -= 1
            s["fault_state"] = "failed"
            s["failed"] += 1
            s["events"].append(("error", "WORKER FAILURE detected (mock)."))
            s["events"].append(("warn", "1 unfinished task rescheduled on the remaining workers."))
            s["rescheduled"] += 1
            QTimer.singleShot(1500, lambda: s.update(fault_state="recovered"))

    def get_snapshot(self):
        events, self.snapshot["events"] = self.snapshot["events"], []
        samples, self.snapshot["samples"] = self.snapshot["samples"], []
        self.snapshot["elapsed"] = time.time() - self.t0
        return {**self.snapshot, "events": events, "samples": samples}

    def _tick(self):
        s = self.snapshot
        algo, spec = self.jobs[self.i]
        w = spec["workers"]
        s.update(mode=P.MODE_NAMES[spec["mode"]], active_workers=w if s["fault_state"] == "ok" else s["active_workers"],
                 run_label=f"mock run {self.i + 1}/{len(self.jobs)}", cpu=random.uniform(40, 95),
                 ram_mb=random.uniform(300, 900), iteration=s["iteration"] + 1, completed=s["completed"] + random.randint(1, 4))
        s["peak_ram"] = max(s["peak_ram"], s["ram_mb"])
        s["samples"].append((time.time() - self.t0, s["cpu"], s["ram_mb"], s["active_workers"]))
        s["progress"] = min(1.0, s["progress"] + 1.0 / (len(self.jobs) * 5))
        if s["iteration"] % 5 == 0:
            self._finish_job(algo, spec)
            self.i += 1
            s.update(iteration=0, completed=0, fault_state="ok")
            if self.i >= len(self.jobs):
                self.timer.stop()
                self.running = False
                s.update(progress=1.0, status="Finished", running=False)
                self.finished.emit(self.records)

    def _finish_job(self, algo, spec):
        cfg, w = self.config, spec["workers"]
        n = cfg.get("n_points") or cfg.get("n_nodes") or 10000
        t_seq = n / 40000.0
        base = {"sequential": t_seq, "multicore": t_seq / max(1, w) * 1.3 + 0.2, "dask": t_seq / max(1, w) * 1.5 + 1.2}
        chunk = spec["chunk"] or 1000
        t = base[spec["mode"]] * (1 + 40 / chunk) * random.uniform(0.95, 1.05)
        tasks = []
        for k in range(24):
            wk = k % w
            tasks.append((k, f"worker-{wk + 1}", (k // w) * t / 6 + random.random() * 0.02, (k // w) * t / 6 + t / 7))
        label = P.ALGO_NAMES[algo]
        dataset = f"{n:,} items (mock)"
        rec = dict(run_id=len(self.records) + 1, timestamp=time.strftime("%Y-%m-%d %H:%M:%S"), problem=cfg["problem"],
                   algorithm=label, dataset=dataset, group=f"{label} | {dataset}", mode=P.MODE_NAMES[spec["mode"]],
                   workers=w, chunk_size=chunk, effective_chunk=chunk, scheduling="-" if spec["mode"] == "sequential" else spec["scheduling"],
                   reps=cfg["repetitions"], seed=cfg["seed"], total_time=t, total_time_std=0.01 * t,
                   setup_time=0.0 if spec["mode"] == "sequential" else 1.0, run_time=t, iterations=12, n_chunks=24, sse=1e6,
                   n_tasks=24, compute_time=t * w * 0.8, mean_task_ms=t / 7 * 1000, max_task_ms=t / 5 * 1000,
                   comm_overhead=0.05 * t, comm_pct=5.0, imbalance=0.1 * t, utilization=0.8,
                   peak_ram_mb=random.uniform(300, 900), failed_tasks=0, recovered_tasks=0, worker_failures=0,
                   fault_injected=False, matches_sequential=True, tasks=tasks, tasks_truncated=False, events=[])
        self.records.append(rec)
        self.run_completed.emit(rec)
