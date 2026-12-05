"""Derived measures (spec section 7) and helpers shared by the Results screen, the charts, the CSV
export and the PDF report. Records are the flat dicts produced by experiment_worker.make_record()."""
import json
import os

# key, header, number format (None = text)
COLUMNS = [
    ("run_id", "#", "{:d}"), ("timestamp", "Time", None), ("algorithm", "Algorithm", None),
    ("dataset", "Dataset", None), ("mode", "Mode", None), ("workers", "Workers", "{:d}"),
    ("chunk_size", "Chunk", "{:,}"), ("scheduling", "Scheduling", None), ("reps", "Reps", "{:d}"),
    ("total_time", "Total (s)", "{:.3f}"), ("total_time_std", "Std (s)", "{:.3f}"),
    ("setup_time", "Setup (s)", "{:.3f}"), ("run_time", "Run (s)", "{:.3f}"),
    ("speedup", "Speedup", "{:.2f}"), ("efficiency", "Efficiency", "{:.2f}"),
    ("iterations", "Iterations", "{:d}"), ("sse", "SSE", "{:,.2f}"),
    ("n_tasks", "Tasks", "{:,}"), ("mean_task_ms", "Mean task (ms)", "{:.2f}"),
    ("max_task_ms", "Max task (ms)", "{:.2f}"),
    ("comm_overhead", "Comm. overhead (s)", "{:.3f}"), ("comm_pct", "Comm. %", "{:.1f}"),
    ("imbalance", "Imbalance (s)", "{:.3f}"), ("utilization", "Utilization", "{:.2f}"),
    ("peak_ram_mb", "Peak RAM (MB)", "{:.0f}"), ("failed_tasks", "Failed tasks", "{:d}"),
    ("recovered_tasks", "Rescheduled tasks", "{:d}"), ("worker_failures", "Worker failures", "{:d}"),
    ("matches_sequential", "Matches sequential", None), ("seed", "Seed", "{:d}"),
]
HIDDEN_KEYS = {"tasks", "events", "group", "problem", "effective_chunk", "n_chunks", "compute_time",
               "fault_injected", "tasks_truncated"}


def format_value(key, value):
    if value is None:
        return ""
    if key == "matches_sequential":
        return "yes" if value else "NO"
    fmt = dict((k, f) for k, _, f in COLUMNS).get(key)
    try:
        return fmt.format(value) if fmt else str(value)
    except (ValueError, TypeError):
        return str(value)


def run_key(r):
    """Two records with the same key are the same configuration (repeated experiments get averaged)."""
    return (r["group"], r["mode"], r["workers"], r["chunk_size"], r["scheduling"], r.get("fault_injected", False))


def baseline(records, rec, basis="total_time"):
    """T(1): the sequential time of the same problem (same chunk size if possible, else the latest)."""
    seq = [r for r in records if r["group"] == rec["group"] and r["mode"] == "Sequential"
           and not r.get("fault_injected")]
    if not seq:
        return None
    same = [r for r in seq if r["chunk_size"] == rec["chunk_size"]] or seq
    return same[-1][basis]


def with_derived(records, basis="total_time"):
    """Copies of the records with speedup S(n) = T(1)/T(n) and efficiency E(n) = S(n)/n added."""
    out = []
    for r in records:
        c = dict(r)
        t1 = baseline(records, r, basis)
        if t1 and r[basis] > 0:
            c["speedup"] = t1 / r[basis]
            c["efficiency"] = c["speedup"] / max(1, r["workers"])
        else:
            c["speedup"] = c["efficiency"] = None
        out.append(c)
    return out


def averaged(records):
    """Merge records of identical configuration (several experiments) by averaging the numbers."""
    groups = {}
    for r in records:
        groups.setdefault(run_key(r), []).append(r)
    out = []
    for rs in groups.values():
        m = dict(rs[-1])
        for k in ("total_time", "setup_time", "run_time", "comm_overhead", "comm_pct", "imbalance",
                  "utilization", "peak_ram_mb", "mean_task_ms"):
            m[k] = sum(x[k] for x in rs) / len(rs)
        out.append(m)
    return out


def groups_of(records):
    seen = []
    for r in records:
        if r["group"] not in seen:
            seen.append(r["group"])
    return seen


def csv_rows(records, basis="total_time"):
    """Rows for the CSV export: every column of the history table (with speedup / efficiency).
    The last column says which time speedup and efficiency were computed from."""
    cols = [k for k, _, _ in COLUMNS] + ["speedup_basis"]
    rows = []
    for r in with_derived(records, basis):
        row = {k: ("" if r.get(k) is None else r.get(k)) for k in cols[:-1]}
        row["speedup_basis"] = "total_time" if basis == "total_time" else "run_time"
        rows.append(row)
    return cols, rows


def run_label(r):
    return (f"#{r['run_id']}  {r['algorithm']} - {r['mode']} - {r['workers']}w - chunk {r['chunk_size']:,} - "
            f"{r['scheduling']}" + (" - fault" if r.get("fault_injected") else ""))


# ---------------------------------------------------------------- persistence of the history
def history_path():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "results", "gui_history.json")


def load_history():
    try:
        with open(history_path(), "r", encoding="utf-8") as f:
            data = json.load(f)
        return [r for r in data if isinstance(r, dict) and "group" in r]
    except Exception:
        return []


def save_history(records):
    try:
        os.makedirs(os.path.dirname(history_path()), exist_ok=True)
        with open(history_path(), "w", encoding="utf-8") as f:
            json.dump(records, f)
    except Exception:
        pass
