"""Screen 2 - Live Monitor (spec section 2-D): progress bar, current mode, active workers, completed and
failed tasks, CPU and RAM usage, elapsed time - and the failure / recovery of the fault-tolerance demo."""
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as Canvas
from matplotlib.figure import Figure
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (QGridLayout, QHBoxLayout, QLabel, QProgressBar, QPushButton, QTextEdit,
                             QVBoxLayout, QWidget)

BANNERS = {
    "ok": ("All workers healthy", "background:#e8f5ee; color:#166534; border:1px solid #86c9a0;"),
    "failed": ("WORKER FAILURE detected - the unfinished tasks are being rescheduled on the remaining workers...",
               "background:#fde8e8; color:#991b1b; border:1px solid #f1a5a5;"),
    "recovered": ("Recovered - the lost tasks were rescheduled and the computation continues",
                  "background:#e8f0fe; color:#1e40af; border:1px solid #9db8f2;"),
}
LOG_COLORS = {"error": "#b91c1c", "warn": "#b45309", "ok": "#166534", "info": "#1f2937"}
MAX_POINTS = 600


class MonitorScreen(QWidget):
    def __init__(self, controller):
        super().__init__()
        self.ctrl = controller
        root = QVBoxLayout(self)

        self.header = QLabel("Idle - start an experiment on the first tab.")
        self.header.setStyleSheet("font-weight: bold;")
        self.status = QLabel("")
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        root.addWidget(self.header)
        root.addWidget(self.progress)
        root.addWidget(self.status)

        self.banner = QLabel()
        self.banner.setWordWrap(True)
        root.addWidget(self.banner)
        self._set_banner("ok")

        grid = QGridLayout()
        self.labels = {}
        names = ["Current mode", "Iteration", "Active workers", "Completed tasks", "Failed tasks",
                 "Rescheduled tasks", "CPU %", "RAM (MB)", "Peak RAM (MB)", "Elapsed - this run (s)",
                 "Elapsed - experiment (s)"]
        for i, name in enumerate(names):
            grid.addWidget(QLabel(name + ":"), i // 3, (i % 3) * 2)
            val = QLabel("-")
            val.setStyleSheet("font-weight: bold")
            grid.addWidget(val, i // 3, (i % 3) * 2 + 1)
            self.labels[name] = val
        root.addLayout(grid)

        # live CPU / RAM / workers plot
        self.fig = Figure(figsize=(6, 2.6), dpi=100)
        self.canvas = Canvas(self.fig)
        self.canvas.setMinimumHeight(170)
        root.addWidget(self.canvas, 2)
        self._init_plot()

        row = QHBoxLayout()
        self.kill_btn = QPushButton("Kill a worker (fault-tolerance demo)")
        self.kill_btn.setEnabled(False)
        self.kill_btn.clicked.connect(self.ctrl.kill_worker)
        row.addWidget(self.kill_btn)
        row.addStretch()
        root.addLayout(row)

        root.addWidget(QLabel("Event log:"))
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        root.addWidget(self.log, 2)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)

    # ------------------------------------------------------------------ plot
    def _init_plot(self):
        self.fig.clear()
        self.fig.set_layout_engine("constrained")
        self.ax_cpu, self.ax_w = self.fig.subplots(2, 1, sharex=True)
        self.ax_ram = self.ax_cpu.twinx()
        (self.l_cpu,) = self.ax_cpu.plot([], [], color="#3b6fe0", label="CPU %")
        (self.l_ram,) = self.ax_ram.plot([], [], color="#e0773b", label="RAM (MB)")
        (self.l_w,) = self.ax_w.step([], [], where="post", color="#166534")
        self.ax_cpu.set_ylabel("CPU %", color="#3b6fe0", fontsize=7)
        self.ax_ram.set_ylabel("RAM (MB)", color="#e0773b", fontsize=7)
        self.ax_w.set_ylabel("workers", fontsize=7)
        self.ax_w.set_xlabel("seconds since the start", fontsize=7)
        for ax in (self.ax_cpu, self.ax_ram, self.ax_w):
            ax.tick_params(labelsize=7)
        self.ax_cpu.set_ylim(0, 100)
        self.ax_w.grid(True, alpha=0.3)
        self.ax_cpu.grid(True, alpha=0.3)
        self.t, self.cpu, self.ram, self.wk = [], [], [], []
        self.canvas.draw_idle()

    def _update_plot(self, samples):
        for t, cpu, ram, w in samples:
            self.t.append(t); self.cpu.append(cpu); self.ram.append(ram); self.wk.append(w)
        if len(self.t) > MAX_POINTS:
            for a in (self.t, self.cpu, self.ram, self.wk):
                del a[:len(a) - MAX_POINTS]
        if not self.t:
            return
        self.l_cpu.set_data(self.t, self.cpu)
        self.l_ram.set_data(self.t, self.ram)
        self.l_w.set_data(self.t, self.wk)
        self.ax_cpu.set_xlim(self.t[0], max(self.t[-1], self.t[0] + 5))
        self.ax_ram.set_ylim(0, max(self.ram) * 1.2 + 1)
        self.ax_w.set_ylim(0, max(self.wk) + 1)
        self.canvas.draw_idle()

    # ------------------------------------------------------------------ banner / log
    def _set_banner(self, state):
        text, css = BANNERS[state]
        self.banner.setText(text)
        self.banner.setStyleSheet(css + " border-radius:6px; padding:6px; font-weight:bold;")

    def _append(self, level, text):
        self.log.append(f'<span style="color:{LOG_COLORS.get(level, "#1f2937")}">{text}</span>')

    # ------------------------------------------------------------------ lifecycle
    def begin(self, config):
        self.header.setText(f"{config['problem']} | {config['mode']}")
        self.log.clear()
        self.progress.setValue(0)
        self._init_plot()
        self._set_banner("ok")
        self.kill_btn.setEnabled(False)
        self.timer.start(250)

    def end(self):
        self.refresh()
        self.timer.stop()
        self.kill_btn.setEnabled(False)

    def refresh(self):
        s = self.ctrl.get_snapshot()
        if not s:
            return
        self.progress.setValue(int(s["progress"] * 100))
        self.status.setText(f"{s['status']}   -   {s['run_label']}")
        L = self.labels
        L["Current mode"].setText(str(s["mode"]))
        L["Iteration"].setText(str(s["iteration"]))
        L["Active workers"].setText(str(s["active_workers"]))
        L["Completed tasks"].setText(f"{s['completed']:,}")
        L["Failed tasks"].setText(f"{s['failed']:,}")
        L["Rescheduled tasks"].setText(f"{s['rescheduled']:,}")
        L["CPU %"].setText(f"{s['cpu']:.1f}")
        L["RAM (MB)"].setText(f"{s['ram_mb']:.0f}")
        L["Peak RAM (MB)"].setText(f"{s['peak_ram']:.0f}")
        L["Elapsed - this run (s)"].setText(f"{s['run_elapsed']:.1f}")
        L["Elapsed - experiment (s)"].setText(f"{s['elapsed']:.1f}")
        self._set_banner(s["fault_state"])
        # Killing a worker before the first task has finished can leave Dask waiting for data that
        # lived on the dead worker, so the button only works while tasks are being completed.
        parallel = s["mode"] not in ("-", "Sequential")
        self.kill_btn.setEnabled(bool(s.get("running", True) and parallel and s["completed"] > 0
                                      and s["fault_state"] != "failed"))
        for level, text in s["events"]:
            self._append(level, text)
        self._update_plot(s["samples"])
