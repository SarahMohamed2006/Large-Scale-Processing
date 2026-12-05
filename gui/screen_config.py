"""Screen 1 - Configure & Run (spec section 2-D).

Collects every setting of an experiment into one dict ("cfg") and emits it with start_requested.
The keys of the dict are documented in gui/plan.py and gui/experiment_worker.py.
"""
import os

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QIntValidator
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout,
                             QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
                             QRadioButton, QScrollArea, QSpinBox, QStackedWidget, QVBoxLayout, QWidget)

from gui import plan as P

MAX_WORKERS = max(os.cpu_count() or 4, 2)
TASK_WARNING = 20_000          # ask for confirmation above this many tasks per iteration


def _default_worker_sweep():
    vals, w = [], 1
    while w < MAX_WORKERS:
        vals.append(w)
        w *= 2
    vals.append(MAX_WORKERS)
    return ",".join(str(v) for v in sorted(set(vals)))


class ConfigScreen(QWidget):
    start_requested = pyqtSignal(dict)   # sends the config out
    stop_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        outer = QVBoxLayout(self)

        # everything except the Start / Stop buttons lives in a scroll area and is disabled while running
        self.form = QWidget()
        grid = QGridLayout(self.form)
        left, right = QVBoxLayout(), QVBoxLayout()
        grid.addLayout(left, 0, 0)
        grid.addLayout(right, 0, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        # ---------------- left column: problem + dataset ----------------
        pbox = QGroupBox("Problem")
        pf = QFormLayout(pbox)
        self.problem = QComboBox()
        self.problem.addItems(["K-Means", "Graph"])
        pf.addRow("Problem:", self.problem)
        left.addWidget(pbox)

        self.params = QStackedWidget()
        self.params.addWidget(self._kmeans_panel())     # index 0
        self.params.addWidget(self._graph_panel())      # index 1
        self.problem.currentIndexChanged.connect(self.params.setCurrentIndex)
        left.addWidget(self.params)
        left.addStretch()

        # ---------------- right column: execution, experiment options, fault tolerance ----------------
        right.addWidget(self._execution_box())
        right.addWidget(self._experiment_box())
        right.addWidget(self._fault_box())
        right.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(self.form)
        outer.addWidget(scroll, 1)

        # ---------------- summary + buttons ----------------
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        outer.addWidget(self.summary)
        row = QHBoxLayout()
        self.start_btn = QPushButton("Start")
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.start_btn.clicked.connect(self._on_start)
        self.stop_btn.clicked.connect(self.stop_requested.emit)
        row.addWidget(self.start_btn)
        row.addWidget(self.stop_btn)
        outer.addLayout(row)

        # keep the summary and the enabled/disabled widgets in sync
        self.mode.currentTextChanged.connect(self._on_mode_changed)
        for w in (self.problem, self.chunk, self.sched, self.algo_g):
            w.currentIndexChanged.connect(self._update_summary)
        for w in (self.km_points, self.g_nodes, self.chunk):
            w.editTextChanged.connect(self._update_summary)
        for w in (self.workers, self.reps, self.g_edges, self.km_k):
            w.valueChanged.connect(self._update_summary)
        for w in (self.verify, self.sw_workers_cb, self.sw_chunks_cb, self.sw_sched_cb,
                  self.fault_cb, self.km_load, self.g_load):
            w.toggled.connect(self._update_summary)
        for w in (self.sw_workers_txt, self.sw_chunks_txt, self.sw_points_txt, self.sw_k_txt):
            w.textChanged.connect(self._update_summary)
        for w in (self.sw_points_cb, self.sw_k_cb):
            w.toggled.connect(self._update_summary)
        self._on_mode_changed(self.mode.currentText())
        self._update_summary()

    # ================================================================== building blocks
    @staticmethod
    def _int_combo(items, default):
        c = QComboBox()
        c.setEditable(True)
        c.addItems(items)
        c.setCurrentText(default)
        c.setValidator(QIntValidator(1, 2_000_000_000))
        return c

    def _source_row(self, form, generated_text, placeholder):
        """Radio buttons 'generate / load file' + file chooser; returns (load_radio, line_edit)."""
        gen, load = QRadioButton(generated_text), QRadioButton("Load from file")
        gen.setChecked(True)
        edit = QLineEdit()
        edit.setPlaceholderText(placeholder)
        browse = QPushButton("Browse...")
        browse.clicked.connect(lambda: self._browse(edit, load))
        fr = QHBoxLayout()
        fr.addWidget(edit)
        fr.addWidget(browse)
        for w in (edit, browse):
            w.setEnabled(False)
        load.toggled.connect(lambda on: (edit.setEnabled(on), browse.setEnabled(on)))
        form.addRow("Dataset:", gen)
        form.addRow("", load)
        form.addRow("File:", fr)
        return load, edit

    def _kmeans_panel(self):
        w = QGroupBox("K-Means - dataset and parameters")
        f = QFormLayout(w)
        self.km_load, self.km_file = self._source_row(f, "Generate synthetic points",
                                                      "CSV with a header row, numeric columns")
        self.km_points = self._int_combo(["10000", "100000", "1000000"], "100000")
        self.km_k = QSpinBox(); self.km_k.setRange(2, 1000); self.km_k.setValue(5)
        self.km_dims = QSpinBox(); self.km_dims.setRange(2, 50); self.km_dims.setValue(2)
        self.km_iter = QSpinBox(); self.km_iter.setRange(1, 10000); self.km_iter.setValue(100)
        f.addRow("Number of points:", self.km_points)
        f.addRow("K (clusters):", self.km_k)
        f.addRow("Dimensions:", self.km_dims)
        f.addRow("Max iterations:", self.km_iter)
        self.sw_points_cb, self.sw_points_txt = self._sweep_form_row(f, "Sweep dataset size", "10000,100000,1000000")
        self.sw_k_cb, self.sw_k_txt = self._sweep_form_row(f, "Sweep K", "3,5,10")
        self.km_load.toggled.connect(lambda on: (self.km_points.setEnabled(not on), self.km_dims.setEnabled(not on),
                                                 self.sw_points_cb.setEnabled(not on),
                                                 self.sw_points_txt.setEnabled(not on and self.sw_points_cb.isChecked())))
        return w

    def _sweep_form_row(self, form, text, default):
        cb, txt = QCheckBox(text), QLineEdit(default)
        txt.setEnabled(False)
        cb.toggled.connect(txt.setEnabled)
        cb.setToolTip("Runs the whole plan once for every value (spec: 10k / 100k / 1M points, at least 3 values of K).")
        form.addRow(cb, txt)
        return cb, txt

    def _graph_panel(self):
        w = QGroupBox("Graph - dataset and parameters")
        f = QFormLayout(w)
        self.g_load, self.g_file = self._source_row(f, "Generate a random graph",
                                                    "edge list: one 'u v' pair per line")
        self.g_nodes = self._int_combo(["1000", "10000", "100000"], "10000")
        self.g_edges = QSpinBox(); self.g_edges.setRange(1, 50_000_000); self.g_edges.setValue(50000)
        self.g_directed = QCheckBox("Directed graph")
        self.g_density = QLabel()
        self.algo_g = QComboBox(); self.algo_g.addItems(list(P.GRAPH_ALGOS))
        self.g_sources = QSpinBox(); self.g_sources.setRange(1, 100000); self.g_sources.setValue(100)
        self.g_damp = QDoubleSpinBox(); self.g_damp.setRange(0.1, 0.99); self.g_damp.setSingleStep(0.05)
        self.g_damp.setValue(0.85)
        self.g_iter = QSpinBox(); self.g_iter.setRange(1, 10000); self.g_iter.setValue(100)
        f.addRow("Nodes:", self.g_nodes)
        f.addRow("Edges:", self.g_edges)
        f.addRow("", self.g_directed)
        f.addRow("Density:", self.g_density)
        f.addRow("Algorithm:", self.algo_g)
        f.addRow("BFS sources:", self.g_sources)
        f.addRow("PageRank damping:", self.g_damp)
        f.addRow("PageRank max iterations:", self.g_iter)
        self.g_load.toggled.connect(lambda on: [x.setEnabled(not on) for x in (self.g_nodes, self.g_edges, self.g_directed)])
        for sig in (self.g_nodes.editTextChanged, self.g_edges.valueChanged, self.g_directed.toggled):
            sig.connect(self._update_density)
        self._update_density()
        return w

    def _execution_box(self):
        box = QGroupBox("Execution")
        f = QFormLayout(box)
        self.mode = QComboBox()
        self.mode.addItems(["Sequential", "Multi-core", "Distributed", "Compare all three"])
        self.workers = QSpinBox(); self.workers.setRange(1, MAX_WORKERS); self.workers.setValue(min(4, MAX_WORKERS))
        try:
            import psutil
            cores = f"{psutil.cpu_count(logical=True)} logical / {psutil.cpu_count(logical=False)} physical cores"
        except Exception:
            cores = f"{os.cpu_count()} logical cores"
        self.workers.setToolTip(f"This machine: {cores}")
        self.chunk = self._int_combo(["100", "1000", "10000", "50000"], "10000")
        self.chunk.setValidator(None)               # must accept the word "Auto"
        self.chunk.insertItem(0, "Auto")
        self.chunk.setCurrentText("10000")
        self.chunk.lineEdit().setPlaceholderText("points / nodes per task")
        self.chunk.setToolTip("Points (K-Means) or nodes (PageRank, degree) per task. 'Auto' = about 4 tasks per worker.\n"
                              "For BFS the chunk counts source nodes; it is scaled by sources/nodes so that the number\n"
                              "of tasks is the same as for the other algorithms.")
        self.sched = QComboBox()
        self.sched.addItem("dynamic - a free worker takes the next task", "dynamic")
        self.sched.addItem("static - tasks assigned before the run", "static")
        self.sched.addItem("balanced - static, longest task first", "balanced")
        self.sched.setToolTip("balanced uses the task times measured in the previous iteration, so it only differs\n"
                              "from 'static' on iterative problems (K-Means, PageRank).")
        self.reps = QSpinBox(); self.reps.setRange(1, 20); self.reps.setValue(3)
        self.reps.setToolTip("The project asks for at least 3 repetitions per configuration (the average is reported).")
        self.seed = QSpinBox(); self.seed.setRange(0, 999999); self.seed.setValue(42)
        f.addRow("Mode:", self.mode)
        f.addRow("Workers:", self.workers)
        f.addRow("Chunk size:", self.chunk)
        f.addRow("Scheduling:", self.sched)
        f.addRow("Repetitions:", self.reps)
        f.addRow("Random seed:", self.seed)
        return box

    def _experiment_box(self):
        box = QGroupBox("Experiment options (feed the charts)")
        v = QVBoxLayout(box)
        self.verify = QCheckBox("Verify results against the sequential run")
        self.verify.setChecked(True)
        self.verify.setToolTip("Adds a sequential run when needed and checks that every mode gives the same result.")
        v.addWidget(self.verify)
        self.sw_workers_cb, self.sw_workers_txt = self._sweep_row(v, "Sweep workers  ->  speedup & efficiency chart",
                                                                   _default_worker_sweep())
        self.sw_chunks_cb, self.sw_chunks_txt = self._sweep_row(v, "Sweep chunk size  ->  chunk-size chart",
                                                                 "100,1000,10000,50000")
        self.sw_sched_cb = QCheckBox("Compare scheduling: static / dynamic / balanced")
        v.addWidget(self.sw_sched_cb)
        self.sweep_hint = QLabel("Each sweep changes one setting around the values above.")
        self.sweep_hint.setStyleSheet("color: #6b7280; font-weight: normal;")
        v.addWidget(self.sweep_hint)
        return box

    def _sweep_row(self, layout, text, default):
        cb, txt = QCheckBox(text), QLineEdit(default)
        txt.setEnabled(False)
        cb.toggled.connect(txt.setEnabled)
        layout.addWidget(cb)
        layout.addWidget(txt)
        return cb, txt

    def _fault_box(self):
        box = QGroupBox("Fault tolerance (Multi-core / Distributed)")
        v = QVBoxLayout(box)
        self.fault_cb = QCheckBox("Kill one worker while the computation runs")
        row = QHBoxLayout()
        self.fault_at = QDoubleSpinBox(); self.fault_at.setRange(0.1, 600); self.fault_at.setValue(2.0)
        self.fault_at.setSuffix(" s after the start"); self.fault_at.setEnabled(False)
        self.fault_cb.toggled.connect(self.fault_at.setEnabled)
        row.addWidget(QLabel("Kill after:")); row.addWidget(self.fault_at)
        v.addWidget(self.fault_cb)
        v.addLayout(row)
        self.fault_runner_cb = QCheckBox("Distributed: use the monitoring fault runner (confirms rescheduled chunks)")
        self.fault_runner_cb.setChecked(True)
        self.fault_runner_cb.setToolTip("Uses monitoring/fault_recovery.py: one future per chunk, bounded retries, live\n"
                                        "'rescheduled' and 'recovered' events. Needs >= 2 workers. The manual kill button\n"
                                        "does not work with it (use the timed kill). Untick to use the engine's own injection.")
        v.addWidget(self.fault_runner_cb)
        hint = QLabel("Or press 'Kill a worker' on the Live Monitor screen at any moment (engine / multi-core only).")
        hint.setStyleSheet("color: #6b7280; font-weight: normal;")
        v.addWidget(hint)
        self.fault_box = box
        return box

    # ================================================================== small helpers
    def _browse(self, line_edit, load_radio):
        path, _ = QFileDialog.getOpenFileName(self, "Choose file", "", "Data files (*.csv *.txt *.tsv *.edges *.el);;All files (*)")
        if path:
            line_edit.setText(path)
            load_radio.setChecked(True)

    @staticmethod
    def _to_int(text):
        return int(str(text).replace(",", "").replace(" ", ""))

    def _chunk_value(self):
        t = self.chunk.currentText().strip()
        if t.lower() == "auto":
            return 0
        try:
            return self._to_int(t)
        except ValueError:
            raise ValueError("Chunk size must be a positive integer (or Auto).")

    def _update_density(self):
        try:
            n, m = self._to_int(self.g_nodes.currentText()), self.g_edges.value()
            directed = self.g_directed.isChecked()
            max_e = n * (n - 1) if directed else n * (n - 1) // 2
            avg = (m if directed else 2 * m) / max(1, n)
            self.g_density.setText(f"{m / max(1, max_e):.2e}   (average degree {avg:.1f}, at most {max_e:,} edges)")
        except ValueError:
            self.g_density.setText("-")

    def _on_mode_changed(self, text):
        seq, parallel = text == "Sequential", text != "Sequential"
        self.workers.setEnabled(not seq)
        self.sched.setEnabled(not seq)
        for w in (self.sw_workers_cb, self.sw_chunks_cb, self.sw_sched_cb, self.fault_box):
            w.setEnabled(parallel)
        self.sw_workers_txt.setEnabled(parallel and self.sw_workers_cb.isChecked())
        self.sw_chunks_txt.setEnabled(parallel and self.sw_chunks_cb.isChecked())
        self.fault_at.setEnabled(parallel and self.fault_cb.isChecked())
        self._update_summary()

    def _update_summary(self, *_):
        try:
            cfg = self._read(validate=False)
            runs = P.count_runs(cfg)
            t = P.max_tasks_per_round(cfg)
            txt = f"Plan: {runs} run(s)"
            txt += f"  -  up to {t:,} tasks per iteration" if t else ""
            if t and t > TASK_WARNING:
                txt += "  -  very many tiny tasks: this will be slow"
                self.summary.setStyleSheet("color: #b45309; font-weight: bold;")
            else:
                self.summary.setStyleSheet("color: #374151;")
            self.summary.setText(txt)
        except Exception:
            self.summary.setText("Plan: check the values above")
            self.summary.setStyleSheet("color: #b45309;")

    # ================================================================== reading + validating the form
    def _read(self, validate=True):
        """Builds the cfg dict. With validate=True raises ValueError(message) for invalid input."""
        graph = self.problem.currentText() == "Graph"
        parallel = self.mode.currentText() != "Sequential"
        chunk = self._chunk_value()
        if validate and chunk < 0:
            raise ValueError("Chunk size must be a positive integer (or Auto).")
        cfg = {
            "problem": self.problem.currentText(), "mode": self.mode.currentText(),
            "n_workers": self.workers.value() if parallel else 1, "chunk_size": chunk,
            "scheduling": self.sched.currentData(), "repetitions": self.reps.value(), "seed": self.seed.value(),
            "verify": self.verify.isChecked(),
            "sweep_workers": None, "sweep_chunks": None, "sweep_sched": False,
            "inject_fault": False, "fault_at": self.fault_at.value(),
            "fault_runner": "monitoring" if self.fault_runner_cb.isChecked() else "engine",
            "sweep_points": None, "sweep_k": None,
        }
        if parallel:
            try:
                if self.sw_workers_cb.isChecked():
                    cfg["sweep_workers"] = P.parse_int_list(self.sw_workers_txt.text())
                if self.sw_chunks_cb.isChecked():
                    cfg["sweep_chunks"] = P.parse_int_list(self.sw_chunks_txt.text())
            except ValueError:
                if validate:
                    raise ValueError("Sweep lists must be positive integers separated by commas, e.g. 1,2,4,8.")
            cfg["sweep_sched"] = self.sw_sched_cb.isChecked()
            cfg["inject_fault"] = self.fault_cb.isChecked()

        if not graph:
            n = self._to_int(self.km_points.currentText()) if self.km_points.currentText() else 0
            if validate and not self.km_load.isChecked() and self.km_k.value() >= n:
                raise ValueError("K must be smaller than the number of points.")
            cfg.update(n_points=n, k=self.km_k.value(), dims=self.km_dims.value(), max_iter=self.km_iter.value(),
                       file=(self.km_file.text().strip() or None) if self.km_load.isChecked() else None)
            try:
                if self.sw_points_cb.isChecked() and not self.km_load.isChecked():
                    cfg["sweep_points"] = P.parse_int_list(self.sw_points_txt.text())
                if self.sw_k_cb.isChecked():
                    cfg["sweep_k"] = P.parse_int_list(self.sw_k_txt.text())
            except ValueError:
                if validate:
                    raise ValueError("Dataset-size and K sweeps must be positive integers separated by commas.")
            if validate and cfg["sweep_points"] and min(cfg["sweep_k"] or [cfg["k"]]) >= min(cfg["sweep_points"]):
                raise ValueError("Every K must be smaller than the smallest dataset size.")
        else:
            nodes = self._to_int(self.g_nodes.currentText()) if self.g_nodes.currentText() else 0
            directed = self.g_directed.isChecked()
            max_e = nodes * (nodes - 1) if directed else nodes * (nodes - 1) // 2
            if validate and not self.g_load.isChecked() and self.g_edges.value() > max_e:
                raise ValueError(f"A graph with {nodes:,} nodes has at most {max_e:,} edges.")
            cfg.update(n_nodes=nodes, n_edges=self.g_edges.value(), directed=directed,
                       algorithm=self.algo_g.currentText(), n_sources=self.g_sources.value(),
                       damping=self.g_damp.value(), max_iter=self.g_iter.value(),
                       file=(self.g_file.text().strip() or None) if self.g_load.isChecked() else None)
        if validate and cfg["inject_fault"] and cfg["fault_runner"] == "monitoring" \
                and cfg["mode"] in ("Distributed", "Compare all three") and cfg["n_workers"] < 2:
            raise ValueError("The monitoring fault runner needs at least 2 workers (or untick it to use the engine's injection).")
        if validate:
            loading = (self.km_load if not graph else self.g_load).isChecked()
            if loading and not cfg["file"]:
                raise ValueError("Choose the file to load (or switch back to 'generate').")
            if loading and not os.path.isfile(cfg["file"]):
                raise ValueError(f"File not found:\n{cfg['file']}")
        return cfg

    def _on_start(self):
        try:
            cfg = self._read(validate=True)
        except ValueError as e:
            QMessageBox.warning(self, "Invalid input", str(e))
            return
        tasks = P.max_tasks_per_round(cfg)
        if tasks and tasks > TASK_WARNING:
            ans = QMessageBox.question(
                self, "Many tasks",
                f"The smallest chunk size creates {tasks:,} tasks per iteration.\n"
                "Scheduling that many tiny tasks can take a very long time (especially in Distributed mode).\n\n"
                "Start anyway?")
            if ans != QMessageBox.StandardButton.Yes:
                return
        self.start_requested.emit(cfg)

    def set_running(self, running: bool):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.form.setEnabled(not running)
