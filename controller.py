"""Controller: the bridge between the GUI and the computational / monitoring engines.

The experiment runs in its own process (gui/experiment_worker.py). This object
  * starts it, stops it (politely, then by force) and forwards "kill a worker" to it,
  * collects the engine's monitoring events (progress, CPU / RAM samples, worker failures ...),
  * keeps a "snapshot" that the Live Monitor reads, and emits Qt signals for finished runs.

Same interface as gui/mock_controller.py, so the screens do not care which one they talk to.
"""
import multiprocessing as mp
import queue
import time

import psutil
from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from gui.experiment_worker import run_experiment
from gui.plan import MODE_NAMES


class Controller(QObject):
    run_completed = pyqtSignal(dict)     # one finished configuration (record, see experiment_worker.make_record)
    finished = pyqtSignal(list)          # experiment ended normally: list of records
    stopped = pyqtSignal()               # experiment was stopped by the user
    failed = pyqtSignal(str)             # fatal error (message)

    STOP_GRACE = 20.0                    # seconds before a Stop becomes a hard kill

    def __init__(self):
        super().__init__()
        self._proc = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._pump)
        self._reset()

    # ------------------------------------------------------------------ public API
    @property
    def running(self):
        return self._proc is not None

    def start(self, config):
        if self.running:
            return
        self._reset()
        self.config = config
        ctx = mp.get_context("spawn")                  # same behaviour on Windows / Linux / macOS
        self._evt_q, self._cmd_q = ctx.Queue(), ctx.Queue()
        self._proc = ctx.Process(target=run_experiment, args=(config, self._evt_q, self._cmd_q), daemon=False)
        self._t0 = time.time()
        self._snap.update(status="Starting experiment process...", mode="-", running=True)
        self._proc.start()
        self._timer.start(100)

    def stop(self):
        if not self.running or self._stopping:
            return
        self._stopping = True
        self._snap["status"] = "Stopping..."
        self._log("Stop requested - waiting for the running task to finish...", "warn")
        try:
            self._cmd_q.put("stop")
        except Exception:
            pass
        QTimer.singleShot(int(self.STOP_GRACE * 1000), self._force_stop)

    def kill_worker(self):
        """Fault-tolerance demo (spec 6.4): crash one worker process while the computation runs."""
        if self.running:
            try:
                self._cmd_q.put("kill")
            except Exception:
                pass

    def get_snapshot(self):
        """State for the Live Monitor. 'events' and 'samples' are handed over ONCE."""
        s = dict(self._snap)
        s["elapsed"] = (time.time() - self._t0) if self.running else self._snap.get("elapsed", 0.0)
        s["run_elapsed"] = (time.time() - self._run_t0) if (self.running and self._run_t0) else 0.0
        s["events"], self._snap["events"] = self._snap["events"], []
        s["samples"], self._snap["samples"] = self._snap["samples"], []
        return s

    def shutdown(self):
        """Called when the window closes: never leave worker processes behind."""
        if self.running:
            self._kill_tree()
            self._cleanup()

    # ------------------------------------------------------------------ internals
    def _reset(self):
        self._stopping = False
        self._t0, self._run_t0 = 0.0, 0.0
        self._records = []
        self._total_runs, self._runs_done = 1, 0
        self._run = {}                                # info of the current run (from "run_start")
        self._last_resc = 0
        self._seen_task_events = False
        self._snap = dict(progress=0.0, mode="-", run_label="-", iteration=0, active_workers=0,
                          completed=0, failed=0, rescheduled=0, cpu=0.0, ram_mb=0.0, peak_ram=0.0,
                          elapsed=0.0, run_elapsed=0.0, status="Idle", fault_state="ok",
                          events=[], samples=[], running=False)

    def _log(self, msg, level="info"):
        stamp = time.time() - self._t0 if self._t0 else 0.0
        self._snap["events"].append((level, f"[{stamp:7.1f}s] {msg}"))

    def _pump(self):
        """Runs every 100 ms in the GUI thread: drains the queue of events from the experiment process."""
        if not self.running:
            return
        for _ in range(1000):
            try:
                msg = self._evt_q.get_nowait()
            except queue.Empty:
                break
            except (EOFError, OSError):
                break
            if self._handle(msg):
                return
        if self._proc is not None and not self._proc.is_alive():
            # the process ended: read what is still in the pipe before judging
            for _ in range(2000):
                try:
                    if self._handle(self._evt_q.get(timeout=0.2)):
                        return
                except (queue.Empty, EOFError, OSError):
                    break
            code = self._proc.exitcode
            self._cleanup()
            if self._stopping:
                self.stopped.emit()
            else:
                self.failed.emit(f"The experiment process ended unexpectedly (exit code {code}).")

    def _handle(self, m):
        """Returns True when the experiment is over."""
        k, s = m["kind"], self._snap
        if k == "status":
            s["status"] = m["text"]
            self._log(m["text"])
        elif k == "log":
            self._log(m["message"], m.get("level", "info"))
        elif k == "plan":
            self._total_runs = max(1, m["total_runs"])
        elif k == "run_start":
            self._run = m
            self._run_t0 = time.time()
            self._last_resc = 0
            self._seen_task_events = False
            s.update(mode=MODE_NAMES.get(m["mode"], m["mode"]), completed=0, failed=0, rescheduled=0,
                     iteration=0, fault_state="ok", peak_ram=0.0,
                     active_workers=1 if m["mode"] == "sequential" else m["workers"],
                     status="Running",
                     run_label=(f"run {m['index']}/{m['total']} - {m['algo']} - {MODE_NAMES.get(m['mode'], m['mode'])}"
                                f" - {m['workers']} worker(s), chunk {m['chunk']:,}, {m['scheduling']}"
                                f" - repetition {m['rep']}/{m['reps']}"))
            self._runs_done = m["index"] - 1
            self._update_progress()
            self._log(f"Started {s['run_label']}")
        elif k == "engine":
            self._engine_event(m["ev"])
        elif k == "run_done":
            rec = m["record"]
            rec["run_id"] = len(self._records) + 1
            self._records.append(rec)
            self.run_completed.emit(rec)
            self._log(f"Finished: {rec['algorithm']} / {rec['mode']} / {rec['workers']}w / chunk {rec['chunk_size']:,}"
                      f" -> {rec['total_time']:.3f}s"
                      + ("  (matches sequential)" if rec["matches_sequential"] else
                         "  (DIFFERS from sequential!)" if rec["matches_sequential"] is False else ""))
        elif k in ("done", "stopped"):
            s["progress"], s["status"] = (1.0, "Finished") if k == "done" else (s["progress"], "Stopped")
            s["elapsed"] = time.time() - self._t0
            s["running"] = False
            self._cleanup()
            (self.finished.emit(self._records) if k == "done" else self.stopped.emit())
            return True
        elif k == "error":
            self._log(m["message"], "error")
            print(m.get("trace", ""))
            self._cleanup()
            self.failed.emit(m["message"])
            return True
        return False

    def _engine_event(self, ev):
        s, t = self._snap, ev.get("type")
        if t == "sample":
            s.update(cpu=ev["cpu"], ram_mb=ev["ram_mb"], active_workers=ev["active_workers"],
                     completed=ev["completed"], failed=ev["failed"], rescheduled=ev["rescheduled"])
            s["peak_ram"] = max(s["peak_ram"], ev["ram_mb"])
            s["samples"].append((ev["t"] - self._t0, ev["cpu"], ev["ram_mb"], ev["active_workers"]))
            if ev["rescheduled"] > self._last_resc and not self._seen_task_events:
                self._log(f"{ev['rescheduled'] - self._last_resc} unfinished task(s) rescheduled on the remaining "
                          f"workers (total {ev['rescheduled']}).", "warn")
                self._last_resc = ev["rescheduled"]
            self._update_progress()
        elif t == "progress":
            s["iteration"] = ev["iteration"]
            s["completed"], s["failed"] = ev["completed"], ev["failed"]
            self._update_progress()
        elif t == "worker_failed":
            s["fault_state"] = "failed"
            lost = len(ev.get("lost_task_keys") or [])
            self._log(f"WORKER FAILURE detected (worker {ev.get('worker') or '?'})"
                      + (f" - {lost} task(s) were running on it" if lost else "")
                      + " - unfinished tasks will be rescheduled on the remaining workers.", "error")
        elif t == "task_rescheduled":
            self._seen_task_events = True
            self._log(f"Chunk {ev.get('task_id')} (iteration {ev.get('iteration')}) was rescheduled and completed "
                      f"on another worker.", "warn")
        elif t == "recovered":
            s["fault_state"] = "recovered"
            w = ev.get("workers")
            self._log("RECOVERED - " + (f"{w} workers active again, " if w else "") +
                      f"{ev.get('rescheduled', 0)} chunk(s) rescheduled, the computation continues.", "ok")

    def _update_progress(self):
        r, s = self._run, self._snap
        if not r:
            return
        per_round = max(1, r.get("n_chunks", 1))
        iters = r.get("expected_iters")
        if iters:                                   # known: one-shot problem, or an earlier run converged
            inside = s["completed"] / (per_round * iters)
        else:                                       # first run of an iterative problem: estimate
            guess = min(r.get("max_iter", 100), 15)
            inside = s["completed"] / (per_round * guess)
        s["progress"] = min(1.0, (self._runs_done + min(0.97, inside)) / self._total_runs)

    def _force_stop(self):
        if self.running and self._stopping:
            self._log("The experiment did not stop in time - terminating its processes.", "error")
            self._kill_tree()

    def _kill_tree(self):
        """Hard kill: the experiment process and every worker / Dask process below it."""
        p = self._proc
        if p is None:
            return
        try:
            parent = psutil.Process(p.pid)
            for c in parent.children(recursive=True):
                try:
                    c.kill()
                except Exception:
                    pass
            parent.kill()
        except Exception:
            pass

    def _cleanup(self):
        self._timer.stop()
        p, self._proc = self._proc, None
        self._snap["running"] = False
        if p is not None:
            try:
                p.join(timeout=3)
                if p.is_alive():
                    p.kill()
            except Exception:
                pass
        for q in (getattr(self, "_evt_q", None), getattr(self, "_cmd_q", None)):
            try:
                q.close()
                q.cancel_join_thread()
            except Exception:
                pass
