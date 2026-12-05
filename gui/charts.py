"""The four charts required by the project (spec section 2-C). Each function draws on a matplotlib
Figure, so the same code feeds the Results screen and the PDF report.

    1. draw_time_chart      execution time of the three modes
    2. draw_speedup_chart   speedup and efficiency against the number of workers
    3. draw_chunk_chart     effect of the chunk size (time, communication overhead, memory)
    4. draw_timeline_chart  worker timeline: which worker ran which task, and when
"""
import matplotlib

from gui.analysis import averaged, run_label, with_derived

matplotlib.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 8,
                            "ytick.labelsize": 8, "legend.fontsize": 7, "figure.titlesize": 9})

MODE_COLORS = {"Sequential": "#6b7280", "Multi-core": "#3b6fe0", "Distributed": "#e0773b"}
MODE_ORDER = {"Sequential": 0, "Multi-core": 1, "Distributed": 2}
SERIES_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def _empty(fig, message):
    fig.clear()
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=11, color="#6b7280", wrap=True)


def _new(fig):
    fig.clear()
    fig.set_layout_engine("constrained")


def _clean(ax):
    ax.grid(True, alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def _fmt_chunk(c):
    return f"{c / 1000:g}k" if c >= 1000 else str(c)


def _usable(records, group):
    return [r for r in records if r["group"] == group and not r.get("fault_injected")]


# ----------------------------------------------------------------------------- 1
def draw_time_chart(fig, records, group):
    rs = averaged(_usable(records, group))
    if not rs:
        return _empty(fig, "No results yet.\nRun an experiment (e.g. mode 'Compare all three').")
    rs.sort(key=lambda r: (MODE_ORDER[r["mode"]], r["workers"], r["chunk_size"], r["scheduling"]))
    _new(fig)
    ax = fig.add_subplot(111)
    labels, xs = [], range(len(rs))
    for i, r in zip(xs, rs):
        c = MODE_COLORS[r["mode"]]
        ax.bar(i, r["setup_time"], color=c, alpha=0.4, hatch="//", edgecolor="white")
        ax.bar(i, r["run_time"], bottom=r["setup_time"], color=c)
        ax.text(i, r["total_time"], f"{r['total_time']:.2f}s", ha="center", va="bottom", fontsize=8)
        labels.append("Sequential" if r["mode"] == "Sequential" else
                      f"{r['mode']}\n{r['workers']}w - c{_fmt_chunk(r['chunk_size'])}\n{r['scheduling']}")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, rotation=0 if len(rs) <= 6 else 35, ha="center" if len(rs) <= 6 else "right")
    ax.set_ylabel("seconds (mean of the repetitions)")
    ax.set_title(f"Execution time per mode - {group}")
    from matplotlib.patches import Patch
    handles = [Patch(color=c, label=m) for m, c in MODE_COLORS.items() if any(r["mode"] == m for r in rs)]
    handles.append(Patch(facecolor="#999999", alpha=0.4, hatch="//", edgecolor="white", label="setup (pool / cluster start + data)"))
    handles.append(Patch(facecolor="#999999", label="computation"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles))
    _clean(ax)
    ax.grid(axis="x", visible=False)


# ----------------------------------------------------------------------------- 2
def draw_speedup_chart(fig, records, group, basis="total_time"):
    derived = [r for r in averaged(with_derived(_usable(records, group), basis))
               if r["mode"] != "Sequential" and r["speedup"] is not None]
    if not derived:
        return _empty(fig, "Speedup needs a sequential run of the same problem.\n"
                           "Use mode 'Compare all three' (or keep 'verify against sequential' ticked)\n"
                           "and tick 'Sweep number of workers'.")
    _new(fig)
    ax1, ax2 = fig.subplots(1, 2)
    series = {}
    for r in derived:
        series.setdefault((r["mode"], r["scheduling"], r["chunk_size"]), []).append(r)
    nmax = max(r["workers"] for r in derived)
    ax1.plot([1, nmax], [1, nmax], "--", color="#9ca3af", label="ideal")
    ax2.axhline(1.0, ls="--", color="#9ca3af", label="ideal (1.0)")
    for i, (key, pts) in enumerate(sorted(series.items(), key=lambda kv: (MODE_ORDER[kv[0][0]], kv[0][1:]))):
        pts.sort(key=lambda r: r["workers"])
        x = [p["workers"] for p in pts]
        kw = dict(marker=SERIES_MARKERS[i % len(SERIES_MARKERS)], color=MODE_COLORS[key[0]], ms=4, lw=1.3,
                  ls="-" if i % 2 == 0 else ":", label=f"{key[0]} - {key[1]} - chunk {_fmt_chunk(key[2])}")
        ax1.plot(x, [p["speedup"] for p in pts], **kw)
        ax2.plot(x, [p["efficiency"] for p in pts], **kw)
    for ax, t, y in ((ax1, "Speedup  S(n) = T(1) / T(n)", "speedup"), (ax2, "Efficiency  E(n) = S(n) / n", "efficiency")):
        ax.set_title(t)
        ax.set_xlabel("number of workers n")
        ax.set_ylabel(y)
        ax.set_xticks(sorted({r["workers"] for r in derived}))
        _clean(ax)
    fig.legend(*ax1.get_legend_handles_labels(), loc="outside right center")
    fig.suptitle(f"{group}   (T(1) = {'total' if basis == 'total_time' else 'compute-only'} time of the sequential run)")


# ----------------------------------------------------------------------------- 3
def draw_chunk_chart(fig, records, group):
    rs = averaged(_usable(records, group))
    if not rs:
        return _empty(fig, "No results yet.")
    series = {}
    for r in rs:
        series.setdefault((r["mode"], r["workers"], r["scheduling"]), []).append(r)
    chunks = {r["chunk_size"] for r in rs}
    _new(fig)
    axes = fig.subplots(1, 3)
    panels = [("total_time", "Total execution time (s)"), ("comm_overhead", "Communication overhead est. (s)"),
              ("peak_ram_mb", "Peak RAM (MB)")]
    for i, (key, pts) in enumerate(sorted(series.items(), key=lambda kv: (MODE_ORDER[kv[0][0]], kv[0][1:]))):
        pts.sort(key=lambda r: r["chunk_size"])
        label = "Sequential" if key[0] == "Sequential" else f"{key[0]} - {key[1]}w - {key[2]}"
        for ax, (field, _) in zip(axes, panels):
            ax.plot([p["chunk_size"] for p in pts], [p[field] for p in pts], marker=SERIES_MARKERS[i % 8], ms=4, lw=1.3,
                    color=MODE_COLORS[key[0]], ls="-" if i % 2 == 0 else ":", label=label)
    for ax, (_, title) in zip(axes, panels):
        ax.set_xscale("log")
        ax.set_xlabel("chunk size (points / nodes per task)")
        ax.set_title(title)
        _clean(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right center")
    note = "" if len(chunks) > 1 else "   -  only one chunk size so far: tick 'Sweep chunk size' to see the effect"
    fig.suptitle(f"Effect of the chunk size - {group}{note}")


# ----------------------------------------------------------------------------- 4
def draw_timeline_chart(fig, recs):
    """recs: one run, or two runs (e.g. static vs balanced, to compare before / after load balancing)."""
    recs = [r for r in recs if r]
    if not recs or not any(r.get("tasks") for r in recs):
        return _empty(fig, "Pick a run to see its worker timeline.\n(Select a row in the history table.)")
    _new(fig)
    axes = fig.subplots(len(recs), 1, sharex=True, squeeze=False)[:, 0]
    xmax = max(max(t[3] for r in recs for t in r["tasks"]), 1e-3)
    for ax, r in zip(axes, recs):
        workers = sorted({t[1] for t in r["tasks"]},
                         key=lambda w: (int(w.split("-")[-1]) if w.split("-")[-1].isdigit() else 0, w))
        color = MODE_COLORS[r["mode"]]
        for row, w in enumerate(workers):
            bars = [(t[2], max(t[3] - t[2], xmax / 4000)) for t in r["tasks"] if t[1] == w]
            ax.broken_barh(bars, (row - 0.4, 0.8), facecolors=color, edgecolor="white", linewidth=0.15)
        ax.set_yticks(range(len(workers)))
        ax.set_yticklabels(workers)
        ax.invert_yaxis()
        ax.set_xlim(0, xmax * 1.01)
        trunc = f"  (first {len(r['tasks']):,} tasks shown)" if r.get("tasks_truncated") else ""
        ax.set_title(f"{run_label(r)}\nutilization {100 * r['utilization']:.0f}%  -  imbalance {r['imbalance']:.3f}s  -  "
                     f"total {r['total_time']:.2f}s{trunc}", fontsize=8, loc="left")
        _clean(ax)
    axes[-1].set_xlabel("time since the first task started (s)   -   white gaps = idle workers")
