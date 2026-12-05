"""Bonus: PDF performance report generated from the Results screen (matplotlib only, no extra install).
Also provides sysinfo(): the machine / library versions asked for in the report's 'Experimental setup'."""
import importlib
import os
import platform
import time

import psutil
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from gui import charts
from gui.analysis import COLUMNS, format_value, with_derived, run_label


def sysinfo():
    cpu = platform.processor() or platform.machine()
    try:
        import cpuinfo                                  # optional: pip install py-cpuinfo
        cpu = cpuinfo.get_cpu_info().get("brand_raw", cpu)
    except Exception:
        try:                                            # Linux fallback
            with open("/proc/cpuinfo") as f:
                cpu = next(l.split(":")[1].strip() for l in f if l.startswith("model name"))
        except Exception:
            pass
    versions = {}
    for name in ("numpy", "pandas", "dask", "distributed", "psutil", "matplotlib", "PyQt6"):
        try:
            versions[name] = importlib.import_module(name).__version__
        except Exception:
            try:
                from PyQt6.QtCore import PYQT_VERSION_STR
                versions[name] = PYQT_VERSION_STR
            except Exception:
                versions[name] = "?"
    return {
        "CPU": cpu, "Logical cores": psutil.cpu_count(logical=True), "Physical cores": psutil.cpu_count(logical=False),
        "RAM": f"{psutil.virtual_memory().total / 1e9:.1f} GB", "OS": f"{platform.system()} {platform.release()}",
        "Python": platform.python_version(), **{k: v for k, v in versions.items()},
    }


def _text_page(pdf, title, lines, size=9):
    fig = Figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.95, title, fontsize=16, weight="bold", va="top")
    y = 0.90
    for line in lines:
        bold = line.startswith("##")
        fig.text(0.07, y, line.lstrip("# "), fontsize=size + (2 if bold else 0), weight="bold" if bold else "normal",
                 va="top", family="monospace" if not bold else None)
        y -= 0.03 if bold else 0.022
    pdf.savefig(fig)


def _table_page(pdf, records, max_rows=28):
    keys = ["run_id", "algorithm", "mode", "workers", "chunk_size", "scheduling", "total_time", "speedup",
            "efficiency", "peak_ram_mb", "matches_sequential"]
    heads = {k: h for k, h, _ in COLUMNS}
    rows = with_derived(records)
    for start in range(0, len(rows), max_rows):
        fig = Figure(figsize=(11.69, 8.27))
        ax = fig.add_subplot(111)
        ax.axis("off")
        chunk = rows[start:start + max_rows]
        tbl = ax.table(cellText=[[format_value(k, r.get(k)) for k in keys] for r in chunk],
                       colLabels=[heads[k] for k in keys], loc="upper center", cellLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7)
        tbl.scale(1, 1.3)
        ax.set_title(f"History of experiments ({start + 1}-{start + len(chunk)} of {len(rows)})", fontsize=11)
        pdf.savefig(fig)


def export_pdf(path, records, group, basis, timeline_recs):
    """records: whole history; group: the dataset selected on the Results screen."""
    info = sysinfo()
    with PdfPages(path) as pdf:
        lines = ["## Experimental setup"] + [f"{k:<16}{v}" for k, v in info.items()]
        total, ok = len(records), sum(1 for r in records if r["matches_sequential"])
        bad = sum(1 for r in records if r["matches_sequential"] is False)
        faults = [r for r in records if r.get("fault_injected")]
        lines += ["", "## Summary", f"Generated:       {time.strftime('%Y-%m-%d %H:%M:%S')}",
                  f"Configurations:  {total}", f"Same as sequential: {ok}   Different: {bad}",
                  f"Fault-tolerance runs: {len(faults)}"
                  + (f"  (all correct: {all(r['matches_sequential'] for r in faults if r['matches_sequential'] is not None)})"
                     if faults else ""),
                  "", f"Dataset shown in the charts:", f"  {group}"]
        _text_page(pdf, "Performance report - Distributed Processing Lab", lines)
        for draw, args in ((charts.draw_time_chart, (group,)), (charts.draw_speedup_chart, (group, basis)),
                           (charts.draw_chunk_chart, (group,))):
            fig = Figure(figsize=(11.69, 6.5))
            draw(fig, records, *args)
            pdf.savefig(fig)
        fig = Figure(figsize=(11.69, 6.5))
        charts.draw_timeline_chart(fig, timeline_recs)
        pdf.savefig(fig)
        if records:
            _table_page(pdf, records)
