"""Screen 3 - Results (spec section 2-C/D): the four charts, a history table of past experiments,
export to CSV and (bonus) a PDF performance report.

The history is saved to results/gui_history.json after every run, so it survives closing the app."""
import csv
import os

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as Canvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as Toolbar
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMessageBox,
                             QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from gui import analysis, charts, report

CHARTS = ["Execution time", "Speedup & efficiency", "Chunk size effect", "Worker timeline"]
BASES = [("Total time (end-to-end, includes start-up)", "total_time"), ("Run time (computation only)", "run_time")]


class ResultsScreen(QWidget):
    def __init__(self):
        super().__init__()
        self.history = analysis.load_history()          # list of record dicts, one per configuration
        root = QVBoxLayout(self)

        # ---------------- filters ----------------
        top = QHBoxLayout()
        top.addWidget(QLabel("Dataset / problem:"))
        self.group_cb = QComboBox()
        self.group_cb.setMinimumWidth(320)
        top.addWidget(self.group_cb, 1)
        top.addWidget(QLabel("Speedup based on:"))
        self.basis_cb = QComboBox()
        for text, key in BASES:
            self.basis_cb.addItem(text, key)
        top.addWidget(self.basis_cb)
        root.addLayout(top)

        # ---------------- the four charts ----------------
        self.tabs = QTabWidget()
        self.figures, self.canvases = {}, {}
        for name in CHARTS:
            w, fig, canvas = self._chart_tab(name)
            self.tabs.addTab(w, name.replace("&", "&&"))
            self.figures[name], self.canvases[name] = fig, canvas
        # charts above, history below: the splitter lets the user give more room to either
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.tabs)
        lower = QWidget()
        lv = QVBoxLayout(lower)
        lv.setContentsMargins(0, 0, 0, 0)

        # ---------------- history table ----------------
        lv.addWidget(QLabel("History of experiments (select a row to see its worker timeline):"))
        self.table = QTableWidget(0, 0)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        lv.addWidget(self.table, 1)

        row = QHBoxLayout()
        self.csv_btn = QPushButton("Export to CSV")
        self.png_btn = QPushButton("Save charts as PNG")
        self.pdf_btn = QPushButton("Export PDF report")
        self.clear_btn = QPushButton("Clear history")
        self.csv_btn.clicked.connect(self.export_csv)
        self.pdf_btn.clicked.connect(self.export_pdf)
        self.png_btn.clicked.connect(self.export_pngs)
        self.clear_btn.clicked.connect(self.clear_history)
        for b in (self.csv_btn, self.png_btn, self.pdf_btn, self.clear_btn):
            row.addWidget(b)
        lv.addLayout(row)
        split.addWidget(lower)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 1)
        split.setSizes([560, 200])
        split.setChildrenCollapsible(False)
        root.addWidget(split, 1)

        self.group_cb.currentIndexChanged.connect(self._draw_charts)
        self.basis_cb.currentIndexChanged.connect(self._on_basis_changed)
        self.run_a.currentIndexChanged.connect(self._draw_timeline)
        self.run_b.currentIndexChanged.connect(self._draw_timeline)
        self._refresh_all()

    # ------------------------------------------------------------------ building
    def _chart_tab(self, name):
        w = QWidget()
        v = QVBoxLayout(w)
        fig = Figure(figsize=(7, 4), dpi=100)   # dpi fixed: newer matplotlib versions default to 200
        canvas = Canvas(fig)
        if name == "Worker timeline":
            r = QHBoxLayout()
            r.addWidget(QLabel("Run:"))
            self.run_a = QComboBox()
            r.addWidget(self.run_a, 1)
            r.addWidget(QLabel("Compare with:"))
            self.run_b = QComboBox()
            r.addWidget(self.run_b, 1)
            v.addLayout(r)
        v.addWidget(Toolbar(canvas, w))
        v.addWidget(canvas, 1)
        return w, fig, canvas

    # ------------------------------------------------------------------ public API (used by MainWindow)
    def add_result(self, record: dict):
        record = dict(record)
        record["run_id"] = max([r["run_id"] for r in self.history], default=0) + 1
        self.history.append(record)
        analysis.save_history(self.history)
        self._refresh_all(select_group=record["group"], select_run=record)

    # ------------------------------------------------------------------ refresh
    @property
    def basis(self):
        return self.basis_cb.currentData() or "total_time"

    def _refresh_all(self, select_group=None, select_run=None):
        # dataset combo
        self.group_cb.blockSignals(True)
        current = select_group or self.group_cb.currentData()
        self.group_cb.clear()
        for g in analysis.groups_of(self.history):
            self.group_cb.addItem(g, g)
        i = self.group_cb.findData(current)
        self.group_cb.setCurrentIndex(i if i >= 0 else max(0, self.group_cb.count() - 1))
        self.group_cb.blockSignals(False)
        # timeline combos
        self._fill_run_combos(select_run)
        self._refresh_table()
        self._draw_charts()

    def _fill_run_combos(self, select_run=None):
        with_tasks = [r for r in self.history if r.get("tasks")]
        keep_a, keep_b = self.run_a.currentData(), self.run_b.currentData()
        for cb in (self.run_a, self.run_b):
            cb.blockSignals(True)
            cb.clear()
        self.run_b.addItem("(none)", None)
        for r in with_tasks:
            self.run_a.addItem(analysis.run_label(r), r["run_id"])
            self.run_b.addItem(analysis.run_label(r), r["run_id"])
        want_a = select_run["run_id"] if select_run else keep_a
        parallel = [r for r in with_tasks if r["mode"] != "Sequential"]
        if want_a is None and with_tasks:
            want_a = (parallel or with_tasks)[-1]["run_id"]
        ia = self.run_a.findData(want_a)
        self.run_a.setCurrentIndex(ia if ia >= 0 else max(0, self.run_a.count() - 1))
        ib = self.run_b.findData(keep_b)
        self.run_b.setCurrentIndex(ib if ib >= 0 else 0)
        for cb in (self.run_a, self.run_b):
            cb.blockSignals(False)

    def _record(self, run_id):
        return next((r for r in self.history if r["run_id"] == run_id), None)

    def _refresh_table(self):
        rows = analysis.with_derived(self.history, self.basis)
        cols = analysis.COLUMNS
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels([h for _, h, _ in cols])
        self.table.setRowCount(len(rows))
        for r, rec in enumerate(rows):
            fault = rec.get("fault_injected")
            for c, (key, _, _) in enumerate(cols):
                item = QTableWidgetItem(analysis.format_value(key, rec.get(key)))
                if key == "matches_sequential" and rec.get(key) is not None:
                    item.setForeground(QBrush(QColor("#166534" if rec[key] else "#b91c1c")))
                if fault:
                    item.setBackground(QBrush(QColor("#fff4e0")))
                self.table.setItem(r, c, item)
        self.table.resizeColumnsToContents()
        self.table.scrollToBottom()

    def _on_basis_changed(self):
        self._refresh_table()
        self._draw_charts()

    def _draw_charts(self):
        group = self.group_cb.currentData()
        if group is None:
            for name in CHARTS[:3]:
                charts._empty(self.figures[name], "No results yet.\nConfigure and start an experiment on the first tab.")
                self.canvases[name].draw_idle()
        else:
            charts.draw_time_chart(self.figures["Execution time"], self.history, group)
            charts.draw_speedup_chart(self.figures["Speedup & efficiency"], self.history, group, self.basis)
            charts.draw_chunk_chart(self.figures["Chunk size effect"], self.history, group)
            for name in CHARTS[:3]:
                self.canvases[name].draw_idle()
        self._draw_timeline()

    def _timeline_records(self):
        return [self._record(self.run_a.currentData()), self._record(self.run_b.currentData())]

    def _draw_timeline(self):
        charts.draw_timeline_chart(self.figures["Worker timeline"], self._timeline_records())
        self.canvases["Worker timeline"].draw_idle()

    def _on_row_selected(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        rec = self.history[rows[0].row()]
        i = self.run_a.findData(rec["run_id"])
        if i >= 0:
            self.run_a.setCurrentIndex(i)

    # ------------------------------------------------------------------ export
    def export_csv(self):
        if not self.history:
            QMessageBox.information(self, "Export", "No results to export yet.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save CSV", "results.csv", "CSV (*.csv)")
        if not path:
            return
        cols, rows = analysis.csv_rows(self.history, self.basis)
        try:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                w.writerows(rows)
        except OSError as e:
            QMessageBox.warning(self, "Export failed", str(e))
            return
        QMessageBox.information(self, "Export", f"Saved {len(rows)} rows to\n{path}")

    def export_pngs(self):
        """The four charts as PNG files (for the written report)."""
        if not self.history:
            QMessageBox.information(self, "Charts", "No results to save yet.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder for the chart images")
        if not folder:
            return
        names = {"Execution time": "1_execution_time", "Speedup & efficiency": "2_speedup_efficiency",
                 "Chunk size effect": "3_chunk_size", "Worker timeline": "4_worker_timeline"}
        try:
            for name, fname in names.items():
                self.figures[name].savefig(os.path.join(folder, fname + ".png"), dpi=200)
        except Exception as e:
            QMessageBox.warning(self, "Charts failed", f"{type(e).__name__}: {e}")
            return
        QMessageBox.information(self, "Charts", f"Saved 4 images to\n{folder}")

    def export_pdf(self):
        group = self.group_cb.currentData()
        if not self.history or group is None:
            QMessageBox.information(self, "Report", "No results to put in a report yet.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save PDF report", "performance_report.pdf", "PDF (*.pdf)")
        if not path:
            return
        try:
            report.export_pdf(path, self.history, group, self.basis, self._timeline_records())
        except Exception as e:
            QMessageBox.warning(self, "Report failed", f"{type(e).__name__}: {e}")
            return
        QMessageBox.information(self, "Report", f"PDF report saved to\n{path}")

    def clear_history(self):
        if not self.history:
            return
        ans = QMessageBox.question(self, "Clear history",
                                   "Delete all stored experiments? (Export them to CSV first if you need them.)")
        if ans == QMessageBox.StandardButton.Yes:
            self.history = []
            analysis.save_history(self.history)
            self._refresh_all()
