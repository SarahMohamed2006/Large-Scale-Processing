from engine.engine import Engine
from problems.demo_problems import SumSquares

if __name__ == "__main__":
    eng = Engine()
    p = SumSquares()
    for mode in ("sequential", "multicore", "dask"):
        r = eng.run(p, mode, n_workers=3, chunk_size=10_000)
        print(mode, r.result, f"total={r.total_time:.2f}s setup={r.setup_time:.2f}s run={r.run_time:.3f}s")
