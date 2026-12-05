import sys
import time
import csv
import pickle
from pathlib import Path
import networkx as nx
import numpy as np
import pytest
from sklearn.cluster import KMeans

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.engine import Engine
from monitoring.experiments import (
    CsvResultWriter,
    _StaticLptProblem,
    SkewedDegreeProblem,
    build_problem,
    run_chunk_size_experiments,
    run_checkpoint_recovery,
    run_fault_tolerance,
    run_scheduling_comparison,
    summarize_run,
)
from problems.graph_problem import DegreeCentralityProblem, PageRankProblem
from problems.kmeans_problem import KMeansProblem
from monitoring.fault_recovery import _read_checkpoint, _write_checkpoint

MODES = ("sequential", "multicore", "dask")


class SlowDegreeCentralityProblem(DegreeCentralityProblem):
    def process(self, chunk, degrees, state):
        time.sleep(0.01)
        return super().process(chunk, degrees, state)


class SlowKMeansProblem(KMeansProblem):
    def process(self, chunk, shared, centroids):
        time.sleep(0.02)
        return super().process(chunk, shared, centroids)


class FourRoundProblem:
    def __init__(self, rounds=4):
        self.rounds = rounds

    def shared(self):
        return None

    def split(self, chunk_size):
        return list(range(0, 6, chunk_size))

    def init_state(self):
        return 0

    def process(self, chunk, shared, state):
        return chunk

    def update(self, state, partials):
        state += 1
        return state, state == self.rounds

    def finalize(self, state):
        return state


@pytest.mark.parametrize("mode", MODES)
def test_degree_results_match_between_modes(mode):
    graph = {0: [1], 1: [0, 2], 2: [1], 3: []}
    problem = DegreeCentralityProblem(graph)
    expected = Engine().run(problem, "sequential", chunk_size=2).result

    actual = Engine().run(problem, mode, n_workers=2, chunk_size=2).result

    assert actual == expected


@pytest.mark.parametrize("mode", MODES)
def test_kmeans_results_match_between_modes(mode):
    problem = KMeansProblem.generated(
        n_samples=73,
        k=3,
        n_features=2,
        n_clusters=3,
        data_seed=19,
    )
    expected = Engine().run(problem, "sequential", chunk_size=11)

    actual = Engine().run(problem, mode, n_workers=2, chunk_size=11)

    assert actual.iterations == expected.iterations
    assert np.allclose(
        actual.result["centroids"],
        expected.result["centroids"],
        rtol=0,
        atol=1e-12,
    )
    assert np.array_equal(actual.result["labels"], expected.result["labels"])
    assert np.isclose(actual.result["sse"], expected.result["sse"], rtol=0, atol=1e-10)


@pytest.mark.parametrize("mode", MODES)
def test_small_and_larger_kmeans_with_one_and_more_workers_than_chunks(mode):
    for samples, clusters, chunk_size in ((1, 1, 10), (1_001, 3, 10)):
        problem = KMeansProblem.generated(
            n_samples=samples,
            k=clusters,
            n_features=2,
            n_clusters=clusters,
            data_seed=27,
        )
        reference = Engine().run(
            problem, "sequential", n_workers=1, chunk_size=chunk_size
        )
        one_worker = Engine().run(
            problem, mode, n_workers=1, chunk_size=chunk_size
        )
        assert np.allclose(
            one_worker.result["centroids"],
            reference.result["centroids"],
            rtol=0,
            atol=1e-12,
        )
        if samples == 1_001:
            overprovisioned = Engine().run(
                problem, mode, n_workers=4, chunk_size=500
            )
            assert np.allclose(
                overprovisioned.result["centroids"],
                Engine().run(problem, "sequential", chunk_size=500).result["centroids"],
                rtol=0,
                atol=1e-12,
            )


@pytest.mark.parametrize("mode", MODES)
def test_empty_graph_and_large_chunk_are_supported(mode):
    result = Engine().run(PageRankProblem({}), mode, n_workers=2, chunk_size=50_000)
    assert result.result == {}


def test_invalid_chunk_size_is_rejected():
    problem = build_problem("kmeans", samples=8)
    with pytest.raises(ValueError, match="Invalid chunk size"):
        problem.split(0)


def test_summary_includes_task_timing_and_kmeans_metrics():
    problem = SlowKMeansProblem.generated(
        n_samples=40, k=2, n_features=2, n_clusters=2, data_seed=9
    )
    result = Engine().run(problem, "sequential", chunk_size=10)

    summary = summarize_run(result)

    assert summary["tasks"] > 0
    assert sum(summary["worker_task_seconds"].values()) > 0
    assert summary["iterations"] == result.iterations
    assert summary["sse"] == result.result["sse"]
    assert summary["task_timeline"]
    for metric in ("avg_cpu_percent", "peak_cpu_percent"):
        assert summary[metric] is None or 0 <= summary[metric] <= 100


def test_chunk_sweep_repeats_and_reports_mean_std_and_result_validity():
    problem = SlowKMeansProblem.generated(
        n_samples=250, k=3, n_features=2, n_clusters=3, data_seed=42
    )

    measurements = run_chunk_size_experiments(
        problem,
        chunk_sizes=(100, 1_000, 10_000, 50_000),
        modes=("sequential",),
        workers=1,
        repeats=3,
    )

    assert [item["chunk_size"] for item in measurements] == [100, 1_000, 10_000, 50_000]
    assert all(item["repeats_succeeded"] == 3 for item in measurements)
    assert all("run_seconds" in item["mean"] and "run_seconds" in item["std"]
               for item in measurements)
    assert all(
        sum(run["worker_task_seconds"].values()) > 0
        for item in measurements
        for run in item["runs"]
    )


def test_chunk_sweep_records_failures_and_continues():
    problem = build_problem("kmeans", samples=20)
    measurements = run_chunk_size_experiments(
        problem,
        chunk_sizes=(1, 10),
        modes=("sequential",),
        workers=1,
        repeats=3,
        max_chunks=5,
    )

    assert measurements[0]["repeats_succeeded"] == 0
    assert all("exceed" in error for error in measurements[0]["errors"])
    assert measurements[1]["repeats_succeeded"] == 3


def test_csv_writer_exports_summary_and_each_task(tmp_path):
    result = Engine().run(
        SlowDegreeCentralityProblem({0: [1], 1: [0]}),
        "sequential",
        chunk_size=1,
    )
    summary = summarize_run(result)
    path = tmp_path / "nested" / "measurements.csv"
    writer = CsvResultWriter(path, "degree")
    try:
        writer.write("test", summary, repeat=1)
    finally:
        writer.close()

    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert sum(row["record_type"] == "task" for row in rows) == summary["tasks"]
    assert any(row["record_type"] == "summary" and row["metric"] == "iterations"
               for row in rows)


def test_static_dynamic_and_lpt_preserve_results_and_lpt_reduces_skew():
    problem = SkewedDegreeProblem(nodes=16, chunk_size=2)
    result = run_scheduling_comparison(
        problem,
        mode="multicore",
        workers=2,
        chunk_size=2,
        repeats=3,
    )

    assert result["static"]["result_matches_reference"]
    assert result["dynamic"]["result_matches_reference"]
    assert result["static_balanced"]["result_matches_reference"]
    assert all(item["task_integrity"] for key, item in result.items()
               if isinstance(item, dict) and "task_integrity" in item)
    assert all(item["repeats_succeeded"] == 3 for item in
               (result["static"], result["dynamic"], result["static_balanced"]))
    static_imbalance = result["static"]["mean"]["imbalance_seconds"]
    balanced_imbalance = result["static_balanced"]["mean"]["imbalance_seconds"]
    assert balanced_imbalance < static_imbalance


def test_static_lpt_padding_preserves_planned_worker_assignment():
    problem = SkewedDegreeProblem(nodes=19, chunk_size=2)
    workers = 4
    adapter = _StaticLptProblem(problem, workers)
    scheduled = adapter.split(2)
    base_chunks = list(problem.split(2))

    assert len(scheduled) % workers == 0
    assert sorted(
        original_id
        for original_id, _ in scheduled
        if original_id is not None
    ) == list(range(len(base_chunks)))

    actual_loads = [0.0] * workers
    for schedule_id, (original_id, chunk) in enumerate(scheduled):
        if original_id is not None:
            actual_loads[schedule_id % workers] += adapter._cost(chunk)

    expected_loads = [0.0] * workers
    expected_groups = [[] for _ in range(workers)]
    for original_id, chunk in sorted(
        enumerate(base_chunks),
        key=lambda item: (-adapter._cost(item[1]), item[0]),
    ):
        worker = min(
            range(workers),
            key=lambda index: (expected_loads[index], index),
        )
        expected_groups[worker].append((original_id, chunk))
        expected_loads[worker] += adapter._cost(chunk)

    assert sorted(actual_loads) == sorted(expected_loads)


def test_static_lpt_preserves_iterative_kmeans_result():
    problem = KMeansProblem.generated(
        n_samples=1_001, k=3, n_features=2, n_clusters=3, data_seed=31
    )
    result = run_scheduling_comparison(
        problem,
        mode="multicore",
        workers=3,
        chunk_size=100,
        repeats=3,
    )

    assert result["static_balanced"]["result_matches_reference"]
    assert result["static_balanced"]["task_integrity"]


@pytest.mark.parametrize("mode", MODES)
def test_pagerank_results_match_between_modes(mode):
    graph = {0: [1, 2], 1: [2], 2: [0], 3: [2]}
    problem = PageRankProblem(graph, tol=1e-10)
    expected = Engine().run(
        problem, "sequential", n_workers=1, chunk_size=2, max_iter=1000
    ).result

    actual = Engine().run(
        problem, mode, n_workers=2, chunk_size=2, max_iter=1000
    ).result

    assert max(abs(actual[node] - expected[node]) for node in graph) < 1e-6


def test_stop_event_stops_a_running_sequential_run():
    engine = None

    def stop_after_sample(event):
        if event.get("type") == "sample":
            engine.stop()

    problem = SlowKMeansProblem.generated(
        n_samples=2_000, k=2, n_features=2, n_clusters=2, data_seed=3
    )
    engine = Engine(on_event=stop_after_sample)

    result = engine.run(problem, "sequential", n_workers=1, chunk_size=1)

    assert result.stopped


def test_dask_fault_requires_multiple_workers_and_injection_is_verified():
    problem = SlowKMeansProblem.generated(
        n_samples=40, k=2, n_features=2, n_clusters=2, data_seed=13
    )
    with pytest.raises(ValueError, match="at least 2 workers"):
        run_fault_tolerance(problem, workers=1)

    events = []
    outcome = run_fault_tolerance(
        problem,
        workers=2,
        chunk_size=2,
        inject_fault_at=0.1,
        on_event=events.append,
    )

    assert outcome["fault_injection_succeeded"]
    assert outcome["worker_failed_event"]
    assert outcome["recovered_event"]
    assert outcome["result_matches_reference"]
    assert outcome["task_integrity"]
    assert all(
        run["failed_tasks"] > 0
        and run["failed_tasks"] == run["recovered_tasks"]
        and run["confirmed_rescheduled_tasks"] > 0
        and run["recovered_chunk_keys"]
        and run["tasks"] == problem.data.shape[0] // 2 * run["iterations"]
        for run in outcome["runs"]
    ), [
        {
            key: run[key]
            for key in (
                "failed_tasks",
                "recovered_tasks",
                "recomputed_future_keys",
                "recovered_chunk_keys",
                "confirmed_rescheduled_tasks",
                "tasks",
                "iterations",
            )
        }
        for run in outcome["runs"]
    ]
    assert any(event["type"] == "worker_failed" for event in events)
    assert any(event["type"] == "task_rescheduled" for event in events)
    assert any(event["type"] == "recovered" for event in events)
    assert all(run["recovered_event_is_live"] for run in outcome["runs"])
    assert all(
        next(event["t"] for event in run["events"] if event["type"] == "recovered")
        <= run["run_finished_at"]
        for run in outcome["runs"]
    )
    assert all(0 <= run["avg_cpu_percent"] <= 100 for run in outcome["runs"])


def test_largest_kmeans_dataset_completes_sequentially():
    problem = KMeansProblem.generated(
        n_samples=1_000_000,
        k=3,
        n_features=2,
        n_clusters=3,
        data_seed=5,
    )

    result = Engine().run(problem, "sequential", n_workers=1, chunk_size=100_000)

    assert result.result["labels"].shape == (1_000_000,)
    assert np.isfinite(result.result["sse"])


def test_dask_checkpoint_can_resume_after_completed_rounds(tmp_path):
    problem = FourRoundProblem()
    checkpoint = tmp_path / "run.checkpoint"

    interrupted = run_checkpoint_recovery(
        problem,
        workers=2,
        chunk_size=2,
        checkpoint_path=checkpoint,
        stop_after_rounds=2,
    )

    assert interrupted["stopped"]
    assert interrupted["iterations"] == 2
    assert interrupted["tasks"] == 6
    assert interrupted["checkpoint_exists"]
    assert interrupted["task_integrity"]
    assert interrupted["result_matches_reference"] is None

    resumed = run_checkpoint_recovery(
        problem,
        workers=2,
        chunk_size=2,
        resume_from=checkpoint,
    )

    assert not resumed["stopped"]
    assert resumed["iterations"] == 4
    assert resumed["tasks"] == 12
    assert resumed["resumed"]
    assert resumed["task_integrity"]
    assert resumed["result_matches_reference"]
    assert any(event["type"] == "recovery_started" for event in resumed["events"])

    completed_resume = run_checkpoint_recovery(
        problem,
        workers=2,
        chunk_size=2,
        resume_from=checkpoint,
    )
    assert not completed_resume["stopped"]
    assert completed_resume["result_matches_reference"]
    assert completed_resume["iterations"] == 4


def test_dask_checkpoint_rejects_mismatched_and_invalid_files(tmp_path):
    problem = FourRoundProblem()
    checkpoint = tmp_path / "run.checkpoint"
    run_checkpoint_recovery(
        problem,
        workers=2,
        chunk_size=2,
        checkpoint_path=checkpoint,
        stop_after_rounds=1,
    )

    with pytest.raises(ValueError, match="configuration differs"):
        run_checkpoint_recovery(
            problem,
            workers=2,
            chunk_size=3,
            resume_from=checkpoint,
        )

    with pytest.raises(ValueError, match="different problem or input dataset"):
        run_checkpoint_recovery(
            FourRoundProblem(rounds=5),
            workers=2,
            chunk_size=2,
            resume_from=checkpoint,
        )

    with checkpoint.open("wb") as file:
        pickle.dump([], file)
    with pytest.raises(ValueError, match="invalid recovery checkpoint"):
        run_checkpoint_recovery(
            problem,
            workers=2,
            chunk_size=2,
            resume_from=checkpoint,
        )



def test_checkpoint_checksum_rejects_corrupted_payload(tmp_path):
    checkpoint = tmp_path / "integrity.checkpoint"
    payload = {
        "format_version": 2,
        "problem_fingerprint": "test-fingerprint",
        "configuration": {"workers": 2},
        "created_at": 1.0,
        "iteration": 1,
        "done": False,
        "state": 1,
        "result": None,
        "tasks": [],
        "compute_time": 0.0,
        "comm_overhead_est": 0.0,
        "imbalance_est": 0.0,
        "peak_ram_mb": 0.0,
        "setup_time": 0.0,
        "active_elapsed_seconds": 0.0,
        "retry_keys": [],
        "events": [],
    }
    _write_checkpoint(checkpoint, payload)
    assert _read_checkpoint(
        checkpoint,
        fingerprint="test-fingerprint",
        configuration={"workers": 2},
    ) == payload

    with checkpoint.open("rb") as file:
        envelope = pickle.load(file)
    corrupted = bytearray(envelope["payload"])
    corrupted[-1] ^= 0x01
    envelope["payload"] = bytes(corrupted)
    with checkpoint.open("wb") as file:
        pickle.dump(envelope, file)

    with pytest.raises(ValueError, match="checksum mismatch"):
        _read_checkpoint(
            checkpoint,
            fingerprint="test-fingerprint",
            configuration={"workers": 2},
        )

def test_pagerank_matches_networkx():
    graph = {0: [1, 2], 1: [2], 2: [0], 3: [2]}
    problem = PageRankProblem(graph, tol=1e-12)
    actual = Engine().run(problem, "sequential", chunk_size=2, max_iter=1000).result
    expected = nx.pagerank(nx.DiGraph(graph), alpha=0.85, tol=1e-12, max_iter=1000)

    assert max(abs(actual[node] - expected[node]) for node in graph) < 1e-9


def test_kmeans_matches_scikit_learn():
    problem = KMeansProblem.generated(
        n_samples=101,
        k=3,
        n_features=2,
        n_clusters=3,
        data_seed=17,
    )
    actual = Engine().run(problem, "sequential", chunk_size=13)
    expected = KMeans(
        n_clusters=3,
        init=problem.c0.copy(),
        n_init=1,
        max_iter=1000,
        tol=1e-4,
        algorithm="lloyd",
    ).fit(problem.data)

    assert np.allclose(
        actual.result["centroids"], expected.cluster_centers_, atol=1e-4, rtol=0
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
