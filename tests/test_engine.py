import threading, time
import numpy as np
from engine.engine import Engine
from problems.demo_problems import SumSquares, KMeansToy, SkewedIterative


def check(name, ok):
    print("PASS" if ok else "FAIL", name)
    assert ok, name


if __name__ == "__main__":
    eng = Engine()
    # 1. one-shot problem, chunk size that does not divide the data, all modes/schedulings
    p = SumSquares()
    ref = eng.run(p, "sequential", chunk_size=7_000).result
    check("no point lost/duplicated", ref[1] == 100_003)
    for mode, w in [("multicore", 1), ("multicore", 4), ("multicore", 40), ("dask", 3)]:
        for sched in ("static", "dynamic"):
            r = eng.run(p, mode, w, 7_000, sched)
            check(f"{mode} w={w} {sched} == sequential", r.result == ref and r.result[1] == ref[1])
    # 2. iterative problem
    k = KMeansToy()
    s = eng.run(k, "sequential", chunk_size=3_000)
    for mode in ("multicore", "dask"):
        r = eng.run(k, mode, 3, 3_000)
        check(f"kmeans {mode} same centers & iterations",
              np.allclose(r.result, s.result, atol=1e-9) and r.iterations == s.iterations)
    check("monitor: peak RAM + overhead recorded", s.peak_ram_mb > 0 and r.comm_overhead_est >= 0)
    # 3. stop button
    slow = SumSquares(delay=0.2)
    threading.Timer(0.8, eng.stop).start()
    r = eng.run(slow, "multicore", 2, 5_000)
    check("stop works", r.stopped)
    # 4. fault tolerance (Dask): kill a worker mid-run, result still correct
    slow = SumSquares(delay=0.3)
    ref2 = eng.run(slow, "sequential", chunk_size=10_000).result
    r = eng.run(slow, "dask", 3, 10_000, "dynamic", inject_fault_at=1.0)
    types = [e["type"] for e in r.events]
    check("worker_failed event emitted", "worker_failed" in types)
    check("active workers dropped during failure", min(e["active_workers"] for e in r.events if e["type"] == "sample") < 3)
    check("result correct after worker failure", r.result == ref2 and not r.stopped)

    # ---------------- tests added with the engine fixes ----------------
    # 5. Dask STATIC + worker killed: tasks pinned to the dead worker must move to survivors
    r = eng.run(slow, "dask", 3, 10_000, "static", inject_fault_at=1.0)
    check("dask static: worker_failed event", "worker_failed" in [e["type"] for e in r.events])
    check("dask static: result correct after failure", r.result == ref2 and not r.stopped)
    check("dask: failure is visible in the counters", r.failed_tasks > 0 and r.recovered_tasks > 0)

    # 6. Multicore: a killed worker PROCESS must be detected and its tasks redone
    for sched in ("dynamic", "static"):
        r = eng.run(slow, "multicore", 3, 10_000, sched, inject_fault_at=1.0)
        check(f"multicore {sched}: worker_failed event", "worker_failed" in [e["type"] for e in r.events])
        check(f"multicore {sched}: result correct after failure", r.result == ref2 and not r.stopped)
        check(f"multicore {sched}: failure counted", r.failed_tasks >= 1 and r.recovered_tasks >= 1)

    # 7. stall timeout: a run where nothing finishes must abort, not hang
    stuck = Engine(stall_timeout=1.0)
    try:
        stuck.run(SumSquares(delay=5), "multicore", 2, 20_000)
        check("stall timeout raises", False)
    except TimeoutError:
        check("stall timeout raises", True)

    # 8. timing: setup is reported and included in total_time
    r = eng.run(p, "multicore", 2, 7_000)
    check("total_time = setup_time + run_time", r.setup_time > 0 and abs(r.total_time - r.setup_time - r.run_time) < 0.05)

    # 9. worker labels are stable in every mode
    for mode in ("sequential", "multicore", "dask"):
        r = eng.run(p, mode, 2, 7_000)
        check(f"{mode}: worker labels are worker-N", all(t[1].startswith("worker-") for t in r.tasks))

    # 10. static really pins batch i to ONE worker (multicore, 2 pools)
    r = eng.run(SumSquares(delay=0.05), "multicore", 2, 10_000, "static")
    by_task = {t[0]: t[1] for t in r.tasks}
    check("multicore static: chunks i, i+2, ... share one worker", len({by_task[i] for i in range(0, 10, 2)}) == 1)

    # 11. load balancing: 'balanced' beats 'static' on skewed chunk costs, same result
    sk = SkewedIterative()
    rs = eng.run(sk, "multicore", 2, 1, "static")
    rb = eng.run(sk, "multicore", 2, 1, "balanced")
    check("balanced == static result", rs.result == rb.result and rs.iterations == rb.iterations)
    check("balanced has less imbalance than static", rb.imbalance_est < rs.imbalance_est)
    check("balanced is faster than static", rb.run_time < rs.run_time)

    # 12. early Stop is not lost
    eng2 = Engine()
    threading.Timer(0.3, eng2.stop).start()
    r = eng2.run(SumSquares(delay=0.2), "multicore", 2, 5_000)
    check("stop pressed during startup/run is honoured", r.stopped)
    print("ALL TESTS PASSED")
