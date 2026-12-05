"""Monitoring experiments: chunk-size sweeps, scheduling comparison (static,
dynamic, LPT), Dask fault injection, and checkpoint recovery.

"""

import argparse
import csv
import json
import logging
import math
import random
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from algorithms.graph.graph_generator import generate_random_graph
from engine.engine import Engine
from problems.graph_problem import (
    BFSProblem,
    DegreeCentralityProblem,
    PageRankProblem,
)
from problems.kmeans_problem import KMeansProblem
from monitoring.fault_recovery import run_recovering_dask

CHUNK_SIZES = (100, 1_000, 10_000, 50_000)
MODES = ("sequential", "multicore", "dask")
PARALLEL_MODES = ("multicore", "dask")
SCHEDULINGS = ("static", "dynamic", "static_balanced")
NUMERIC_METRICS = (
    "iterations",
    "sse",
    "failed_tasks",
    "recovered_tasks",
    "confirmed_rescheduled_tasks",
    "recomputed_future_keys",
    "setup_seconds",
    "run_seconds",
    "total_seconds",
    "compute_seconds",
    "estimated_utilization",
    "peak_ram_mb",
    "avg_cpu_percent",
    "peak_cpu_percent",
    "baseline_run_seconds",
    "baseline_total_seconds",
    "recovery_run_overhead_seconds",
    "recovery_total_overhead_seconds",
    "communication_overhead_seconds",
    "imbalance_seconds",
    "worker_time_spread_seconds",
    "worker_time_imbalance_ratio",
)


class _DaskLostFutureCapture(logging.Handler):
    _FUTURE_KEY = re.compile(r"exec_batch-[A-Za-z0-9-]+")

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.future_keys = set()

    def emit(self, record):
        # Best-effort corroboration only. Matching is keyed on this harness's own
        # task-key prefix plus a loose "lose/lost" check, so a rewording of the
        # Dask log message does not silently zero the count. The authoritative
        # reschedule record is the runner's own bookkeeping (recovered_chunk_keys).
        message = record.getMessage()
        lowered = message.lower()
        if "exec_batch-" in message and ("lose" in lowered or "lost" in lowered):
            self.future_keys.update(self._FUTURE_KEY.findall(message))


class SkewedDegreeProblem(DegreeCentralityProblem):
    def __init__(self, nodes=16, chunk_size=2, heavy_degree=100, cost_scale=0.001):
        if nodes < 8 or chunk_size < 1:
            raise ValueError("skewed-degree requires at least 8 nodes and a positive chunk size")
        heavy_chunks = {0, 4}
        graph = {
            node: [0] * (
                heavy_degree if node // chunk_size in heavy_chunks else 1
            )
            for node in range(nodes)
        }
        if cost_scale <= 0:
            raise ValueError("cost_scale must be positive")
        self.cost_scale = cost_scale
        super().__init__(graph)

    def estimate_chunk_cost(self, chunk, degrees):
        # this estimate is exact by construction (process() sleeps for
        # sum(degrees) * cost_scale), so LPT here is an oracle-cost best case.
        lo, hi = chunk
        return max(1, int(np.sum(degrees[lo:hi])))

    def process(self, chunk, degrees, state):
        lo, hi = chunk
        time.sleep(float(np.sum(degrees[lo:hi])) * self.cost_scale)
        return super().process(chunk, degrees, state)


class _StaticLptProblem:
    def __init__(self, problem, workers):
        self.problem = problem
        self.workers = workers
        self.name = getattr(problem, "name", "problem")
        self._shared = problem.shared()
        self.schedule_to_original = []

    def shared(self):
        return self._shared

    def _cost(self, chunk):
        estimate = getattr(self.problem, "estimate_chunk_cost", None)
        if callable(estimate):
            return max(0.0, float(estimate(chunk, self._shared)))
        if isinstance(self.problem, KMeansProblem):
            lo, hi = chunk
            return max(0.0, (hi - lo) * self.problem.k * self._shared.shape[1])
        if isinstance(self.problem, BFSProblem):
            return max(1.0, float(sum(len(self._shared[node]) for node in chunk)))
        if isinstance(self.problem, DegreeCentralityProblem):
            lo, hi = chunk
            return max(1.0, float(hi - lo))
        if isinstance(self.problem, PageRankProblem):
            lo, hi = chunk
            indptr, _, _ = self._shared
            return max(1.0, float(indptr[hi] - indptr[lo]))
        return max(1.0, float(len(chunk)) if hasattr(chunk, "__len__") else 1.0)

    def split(self, chunk_size):
        chunks = list(self.problem.split(chunk_size))
        groups = [[] for _ in range(self.workers)]
        loads = [0.0] * self.workers
        for original_id, chunk in sorted(
            enumerate(chunks), key=lambda item: (-self._cost(item[1]), item[0])
        ):
            target = min(range(self.workers), key=lambda index: (loads[index], index))
            groups[target].append((original_id, chunk))
            loads[target] += self._cost(chunk)

        group_size = max((len(group) for group in groups), default=0)
        ordered = []
        self.schedule_to_original = []
        for offset in range(group_size):
            for group in groups:
                if offset < len(group):
                    original_id, chunk = group[offset]
                    ordered.append((original_id, chunk))
                    self.schedule_to_original.append(original_id)
                else:
                    ordered.append((None, None))
                    self.schedule_to_original.append(None)
        return ordered

    def init_state(self):
        return self.problem.init_state()

    def process(self, tagged_chunk, shared, state):
        original_id, chunk = tagged_chunk
        if original_id is None:
            return None, None
        return original_id, self.problem.process(chunk, shared, state)

    def update(self, state, tagged_partials):
        ordered = [
            partial
            for original_id, partial in sorted(
                (item for item in tagged_partials if item[0] is not None),
                key=lambda item: item[0],
            )
        ]
        return self.problem.update(state, ordered)

    def finalize(self, state):
        return self.problem.finalize(state)

    def normalize_result(self, run_result):
        normalized = []
        schedule_length = len(self.schedule_to_original)
        if schedule_length:
            for start in range(0, len(run_result.tasks), schedule_length):
                round_tasks = []
                for task_id, worker, started, ended in run_result.tasks[
                    start : start + schedule_length
                ]:
                    original_id = self.schedule_to_original[task_id]
                    if original_id is not None:
                        round_tasks.append(
                            (original_id, worker, started, ended)
                        )
                normalized.extend(sorted(round_tasks, key=lambda task: task[0]))
        run_result.tasks = normalized
        run_result.compute_time = sum(task[3] - task[2] for task in normalized)
        return run_result

    def normalize_retry_keys(self, retry_keys):
        normalized = set()
        for iteration, scheduled_id in retry_keys:
            original_id = self.schedule_to_original[scheduled_id]
            if original_id is not None:
                normalized.add((iteration, original_id))
        return normalized

    def original_task_id(self, scheduled_id):
        if 0 <= scheduled_id < len(self.schedule_to_original):
            return self.schedule_to_original[scheduled_id]
        return scheduled_id

def build_problem(
    algorithm="kmeans",
    *,
    samples=20_000,
    features=2,
    clusters=3,
    nodes=2_000,
    edges=6_000,
    seed=42,
    chunk_size=2,
    cost_scale=0.001,
):

    if algorithm == "kmeans":
        return KMeansProblem.generated(
            n_samples=samples,
            k=clusters,
            n_features=features,
            n_clusters=clusters,
            data_seed=seed,
        )

    if algorithm == "skewed-degree":
        return SkewedDegreeProblem(
            nodes=nodes,
            chunk_size=chunk_size,
            cost_scale=cost_scale,
        )

    if algorithm not in ("bfs", "degree", "pagerank"):
        raise ValueError(f"Unknown algorithm: {algorithm}")
    if nodes < 0 or edges < 0:
        raise ValueError("nodes and edges must be non-negative")
    if nodes == 0 and algorithm == "bfs":
        return BFSProblem({}, [])

    directed = algorithm == "pagerank"
    graph = generate_random_graph(nodes, edges, directed=directed, seed=seed)
    if algorithm == "bfs":
        source_count = min(nodes, max(1, nodes // 20))
        sources = random.Random(seed).sample(range(nodes), source_count)
        return BFSProblem(graph, sources)
    if algorithm == "degree":
        return DegreeCentralityProblem(graph)
    return PageRankProblem(graph)


def _result_matches(actual, expected):
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _result_matches(actual[key], expected[key]) for key in actual
        )
    if isinstance(actual, np.ndarray) or isinstance(expected, np.ndarray):
        try:
            return bool(np.allclose(actual, expected, rtol=0, atol=1e-10, equal_nan=False))
        except (TypeError, ValueError):
            return bool(np.array_equal(actual, expected))
    if isinstance(actual, (float, np.floating)) and isinstance(
        expected, (float, np.floating)
    ):
        return math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-10)
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(
            _result_matches(a, b) for a, b in zip(actual, expected)
        )
    return actual == expected


def _task_timeline(run_result):
    timeline = []
    round_index = 0
    previous_task_id = None
    for task_id, worker, started, ended in run_result.tasks:
        if previous_task_id is not None and task_id <= previous_task_id:
            round_index += 1
        timeline.append(
            {
                "round": round_index + 1,
                "task_id": task_id,
                "worker": worker,
                "start": started,
                "end": ended,
                "duration_seconds": max(0.0, ended - started),
            }
        )
        previous_task_id = task_id
    return timeline


def _worker_times(timeline):
    totals = defaultdict(float)
    for task in timeline:
        totals[task["worker"]] += task["duration_seconds"]
    return dict(sorted(totals.items()))


def summarize_run(run_result):
    timeline = _task_timeline(run_result)
    worker_times = _worker_times(timeline)
    workers = 1 if run_result.mode == "sequential" else run_result.n_workers
    if len(worker_times) < workers:
        for idle_index in range(workers - len(worker_times)):
            worker_times[f"idle-worker-{idle_index + 1}"] = 0.0
    worker_values = list(worker_times.values())
    mean_worker_time = statistics.mean(worker_values) if worker_values else 0.0
    max_worker_time = max(worker_values, default=0.0)
    result = run_result.result
    cpu_samples = [
        float(event.get("cpu_percent", event.get("cpu")))
        for event in run_result.events
        if event.get("type") == "sample"
        and event.get("cpu_percent", event.get("cpu")) is not None
    ]
    summary = {
        "mode": run_result.mode,
        "scheduling": run_result.scheduling,
        "chunk_size": run_result.chunk_size,
        "workers": workers,
        "iterations": run_result.iterations,
        "tasks": len(timeline),
        "setup_seconds": run_result.setup_time,
        "run_seconds": run_result.run_time,
        "total_seconds": run_result.total_time,
        "compute_seconds": run_result.compute_time,
        "estimated_utilization": (
            run_result.compute_time / (run_result.run_time * workers)
            if run_result.run_time > 0 and workers > 0
            else 0.0
        ),
        "peak_ram_mb": run_result.peak_ram_mb,
        "avg_cpu_percent": statistics.mean(cpu_samples) if cpu_samples else None,
        "peak_cpu_percent": max(cpu_samples) if cpu_samples else None,
        "communication_overhead_seconds": run_result.comm_overhead_est,
        "imbalance_seconds": run_result.imbalance_est,
        "worker_task_seconds": worker_times,
        "worker_time_spread_seconds": max(worker_values, default=0.0)
        - min(worker_values, default=0.0),
        "worker_time_imbalance_ratio": (
            max_worker_time / mean_worker_time if mean_worker_time > 0 else 1.0
        ),
        "imbalance_detected": (
            max_worker_time / mean_worker_time > 1.1 if mean_worker_time > 0 else False
        ),
        "failed_tasks": run_result.failed_tasks,
        "recovered_tasks": run_result.recovered_tasks,
        "stopped": run_result.stopped,
        "task_timeline": timeline,
    }
    if isinstance(result, dict) and "sse" in result:
        summary["sse"] = float(result["sse"])
    return summary


def _aggregate_runs(runs, *, repeats, errors=()):
    successful = [run for run in runs if "error" not in run]
    means = {}
    stds = {}
    for metric in NUMERIC_METRICS:
        values = [
            float(run[metric])
            for run in successful
            if metric in run and run[metric] is not None
        ]
        if values:
            means[metric] = statistics.mean(values)
            stds[metric] = statistics.stdev(values) if len(values) > 1 else 0.0
    return {
        "repeats_requested": repeats,
        "repeats_succeeded": len(successful),
        "errors": list(errors),
        "mean": means,
        "std": stds,
        "runs": runs,
    }


class CsvResultWriter:
    fields = (
        "record_type",
        "experiment",
        "algorithm",
        "mode",
        "scheduling",
        "repeat",
        "chunk_size",
        "worker",
        "task_id",
        "round",
        "start",
        "end",
        "duration_seconds",
        "metric",
        "value",
        "error",
    )

    def __init__(self, path, algorithm):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=self.fields)
        self.writer.writeheader()
        self.algorithm = algorithm
        self.file.flush()

    @staticmethod
    def _flatten_metrics(value, prefix):
        if isinstance(value, dict):
            for key, nested in value.items():
                yield from CsvResultWriter._flatten_metrics(
                    nested, f"{prefix}.{key}" if prefix else str(key)
                )
        elif isinstance(value, (list, tuple)):
            for index, nested in enumerate(value):
                yield from CsvResultWriter._flatten_metrics(
                    nested, f"{prefix}.{index}" if prefix else str(index)
                )
        else:
            yield prefix, value

    def write(self, experiment, summary, repeat=0, error=None):
        base = {
            "experiment": experiment,
            "algorithm": self.algorithm,
            "mode": summary.get("mode", ""),
            "scheduling": summary.get("scheduling", ""),
            "repeat": repeat,
            "chunk_size": summary.get("chunk_size", ""),
        }
        if error is not None:
            self.writer.writerow(
                {"record_type": "error", **base, "error": repr(error)}
            )
        else:
            timeline = summary.get("task_timeline", ())
            for key, value in summary.items():
                if key in ("task_timeline", "runs", "events"):
                    continue
                for metric, scalar in self._flatten_metrics(value, key):
                    self.writer.writerow({
                        "record_type": "summary",
                        **base,
                        "metric": metric,
                        "value": scalar,
                    })
            for task in timeline:
                self.writer.writerow(
                    {
                        "record_type": "task",
                        **base,
                        "worker": task["worker"],
                        "task_id": task["task_id"],
                        "round": task["round"],
                        "start": task["start"],
                        "end": task["end"],
                        "duration_seconds": task["duration_seconds"],
                    }
                )
        self.file.flush()

    def close(self):
        self.file.close()


def run_chunk_size_experiments(
    problem,
    *,
    chunk_sizes=CHUNK_SIZES,
    modes=MODES,
    workers=4,
    scheduling="dynamic",
    repeats=3,
    max_chunks=10_000,
    on_run=None,
):
    _validate_repeats(repeats)
    if max_chunks < 1:
        raise ValueError("max_chunks must be positive")
    measurements = []
    for mode in modes:
        for chunk_size in chunk_sizes:
            run_summaries = []
            errors = []
            try:
                chunk_count = len(problem.split(chunk_size))
                split_error = None
            except Exception as exc:
                chunk_count = None
                split_error = exc
            for repeat in range(1, repeats + 1):
                if split_error is not None:
                    error = split_error
                elif chunk_count > max_chunks:
                    error = ValueError(
                        f"{chunk_count} chunks exceed the configured max_chunks={max_chunks}"
                    )
                else:
                    error = None
                if error is not None:
                    row = {
                        "mode": mode,
                        "scheduling": scheduling,
                        "chunk_size": chunk_size,
                        "repeat": repeat,
                        "error": repr(error),
                    }
                    errors.append(row["error"])
                    run_summaries.append(row)
                    if on_run:
                        on_run("chunks", row, repeat, error)
                    continue
                try:
                    result = Engine().run(
                        problem,
                        mode=mode,
                        n_workers=workers,
                        chunk_size=chunk_size,
                        scheduling=scheduling,
                    )
                    summary = summarize_run(result)
                    summary["repeat"] = repeat
                    run_summaries.append(summary)
                    if on_run:
                        on_run("chunks", summary, repeat, None)
                except Exception as exc:
                    row = {
                        "mode": mode,
                        "scheduling": scheduling,
                        "chunk_size": chunk_size,
                        "repeat": repeat,
                        "error": repr(exc),
                    }
                    errors.append(row["error"])
                    run_summaries.append(row)
                    if on_run:
                        on_run("chunks", row, repeat, exc)
            aggregate = {
                "mode": mode,
                "scheduling": scheduling,
                "chunk_size": chunk_size,
                **_aggregate_runs(run_summaries, repeats=repeats, errors=errors),
            }
            measurements.append(aggregate)
            if on_run:
                on_run("chunks_aggregate", aggregate, 0, None)
    return measurements


def _validate_repeats(repeats):
    if repeats < 3:
        raise ValueError("repeats must be at least 3")


def _check_task_integrity(summary, problem, chunk_size):
    expected_ids = list(range(len(problem.split(chunk_size))))
    rounds = defaultdict(list)
    for task in summary["task_timeline"]:
        rounds[task["round"]].append(task["task_id"])
    return all(sorted(ids) == expected_ids for ids in rounds.values()) and (
        len(rounds) == summary["iterations"] or not expected_ids
    )


def run_checkpoint_recovery(
    problem,
    *,
    workers=4,
    chunk_size=1_000,
    scheduling="dynamic",
    checkpoint_path=None,
    resume_from=None,
    stop_after_rounds=None,
    max_iterations=100,
    on_event=None,
):
    """Create or resume a local checkpoint, validating completed results."""
    if checkpoint_path is None and resume_from is None:
        raise ValueError("provide checkpoint_path or resume_from")
    destination = checkpoint_path or resume_from
    run_result, retry_keys = run_recovering_dask(
        problem,
        workers=workers,
        chunk_size=chunk_size,
        scheduling=scheduling,
        checkpoint_path=checkpoint_path,
        resume_from=resume_from,
        stop_after_rounds=stop_after_rounds,
        max_iterations=max_iterations,
        on_event=on_event,
    )
    summary = summarize_run(run_result)
    summary["checkpoint_path"] = str(destination)
    summary["checkpoint_exists"] = Path(destination).is_file()
    summary["resumed"] = resume_from is not None
    summary["events"] = run_result.events
    summary["recovered_chunk_keys"] = [
        {"iteration": iteration, "task_id": task_id}
        for iteration, task_id in sorted(retry_keys)
    ]
    summary["task_integrity"] = _check_task_integrity(
        summary, problem, chunk_size
    )
    summary["result_matches_reference"] = None
    if not summary["task_integrity"]:
        raise RuntimeError("Checkpointed run has missing or duplicate chunk results.")
    if not run_result.stopped:
        reference = Engine().run(
            problem,
            mode="sequential",
            n_workers=1,
            chunk_size=chunk_size,
            max_iter=max_iterations,
        ).result
        summary["result_matches_reference"] = _result_matches(
            run_result.result, reference
        )
        if not summary["result_matches_reference"]:
            raise RuntimeError(
                "Resumed Dask result does not match the sequential reference."
            )
    return summary


def run_scheduling_comparison(
    problem,
    *,
    mode="multicore",
    workers=4,
    chunk_size=1_000,
    repeats=3,
    schedulings=SCHEDULINGS,
    on_run=None,
):
    _validate_repeats(repeats)
    if mode not in PARALLEL_MODES:
        raise ValueError("scheduling comparison mode must be multicore or dask")
    policies = tuple(dict.fromkeys(("static", "dynamic", "static_balanced", *schedulings)))
    if any(policy not in ("static", "dynamic", "balanced", "static_balanced") for policy in policies):
        raise ValueError(f"Unsupported scheduling policy in {policies}")
    reference = Engine().run(
        problem, mode="sequential", n_workers=1, chunk_size=chunk_size
    ).result

    for policy in policies:
        run_problem = (
            _StaticLptProblem(problem, workers)
            if policy == "static_balanced"
            else problem
        )
        warmup = Engine().run(
            run_problem,
            mode=mode,
            n_workers=workers,
            chunk_size=chunk_size,
            scheduling="static" if policy == "static_balanced" else policy,
        )
        if policy == "static_balanced":
            run_problem.normalize_result(warmup)

    runs_by_policy = {policy: [] for policy in policies}
    for repeat in range(1, repeats + 1):
        order = list(policies)
        if repeat % 2 == 0:
            order.reverse()
        else:
            shift = (repeat - 1) % len(order)
            order = order[shift:] + order[:shift]
        for policy in order:
            run_problem = (
                _StaticLptProblem(problem, workers)
                if policy == "static_balanced"
                else problem
            )
            result = Engine().run(
                run_problem,
                mode=mode,
                n_workers=workers,
                chunk_size=chunk_size,
                scheduling="static" if policy == "static_balanced" else policy,
            )
            if policy == "static_balanced":
                result = run_problem.normalize_result(result)
            summary = summarize_run(result)
            summary["repeat"] = repeat
            summary["scheduling"] = policy
            summary["result_matches_reference"] = _result_matches(result.result, reference)
            summary["task_integrity"] = _check_task_integrity(
                summary, problem, chunk_size
            )
            runs_by_policy[policy].append(summary)
            if on_run:
                on_run("scheduling", summary, repeat, None)

    results = {}
    for policy, runs in runs_by_policy.items():
        aggregate = {
            "mode": mode,
            "scheduling": policy,
            "chunk_size": chunk_size,
            "result_matches_reference": all(
                run["result_matches_reference"] for run in runs
            ),
            "task_integrity": all(run["task_integrity"] for run in runs),
            **_aggregate_runs(runs, repeats=repeats),
        }
        results[policy] = aggregate
        if on_run:
            on_run("scheduling_aggregate", aggregate, 0, None)
    results["balanced_vs_static_run_time_change_seconds"] = (
        results["static_balanced"]["mean"]["run_seconds"]
        - results["static"]["mean"]["run_seconds"]
        if "static_balanced" in results
        else results["balanced"]["mean"]["run_seconds"]
        - results["static"]["mean"]["run_seconds"]
    )
    results["dynamic_vs_static_run_time_change_seconds"] = (
        results["dynamic"]["mean"]["run_seconds"]
        - results["static"]["mean"]["run_seconds"]
    )
    results["balanced_vs_static_imbalance_change_seconds"] = (
        results["static_balanced"]["mean"]["imbalance_seconds"]
        - results["static"]["mean"]["imbalance_seconds"]
        if "static_balanced" in results
        else results["balanced"]["mean"]["imbalance_seconds"]
        - results["static"]["mean"]["imbalance_seconds"]
    )
    return results


def run_fault_tolerance(
    problem,
    *,
    workers=4,
    chunk_size=1_000,
    scheduling="dynamic",
    inject_fault_at=0.5,
    repeats=3,
    max_iterations=100,
    on_event=None,
    on_run=None,
):
    """Kill a Dask worker after ``inject_fault_at`` seconds and validate recovery."""
    _validate_repeats(repeats)
    if workers < 2:
        raise ValueError("fault tolerance requires at least 2 workers")
    if inject_fault_at is None or inject_fault_at < 0:
        raise ValueError("inject_fault_at must be a non-negative number of seconds")
    reference = Engine().run(
        problem,
        mode="sequential",
        n_workers=1,
        chunk_size=chunk_size,
        max_iter=max_iterations,
    ).result
    runs = []
    for repeat in range(1, repeats + 1):
        baseline_result, _ = run_recovering_dask(
            problem,
            workers=workers,
            chunk_size=chunk_size,
            scheduling=scheduling,
            max_iterations=max_iterations,
        )
        baseline_matches_reference = _result_matches(
            baseline_result.result, reference
        )
        if not baseline_matches_reference:
            raise RuntimeError(
                "Baseline Dask result does not match the sequential reference."
            )
        scheduler_logger = logging.getLogger("distributed.scheduler")
        lost_future_capture = _DaskLostFutureCapture()
        scheduler_logger.addHandler(lost_future_capture)
        try:
            run_result, recovered_chunk_keys = run_recovering_dask(
                problem,
                workers=workers,
                chunk_size=chunk_size,
                scheduling=scheduling,
                inject_fault_at=inject_fault_at,
                max_iterations=max_iterations,
                on_event=on_event,
            )
        finally:
            scheduler_logger.removeHandler(lost_future_capture)
        summary = summarize_run(run_result)
        summary["repeat"] = repeat
        summary["events"] = run_result.events
        summary["run_finished_at"] = next(
            (
                event["t"]
                for event in reversed(run_result.events)
                if event.get("type") == "run_finished"
            ),
            None,
        )
        summary["baseline_run_seconds"] = baseline_result.run_time
        summary["baseline_total_seconds"] = baseline_result.total_time
        summary["baseline_result_matches_reference"] = baseline_matches_reference
        summary["recovery_run_overhead_seconds"] = (
            run_result.run_time - baseline_result.run_time
        )
        summary["recovery_total_overhead_seconds"] = (
            run_result.total_time - baseline_result.total_time
        )
        summary["worker_failed_event"] = any(
            event.get("type") == "worker_failed" for event in run_result.events
        )
        summary["recovered_event"] = any(
            event.get("type") == "recovered" for event in run_result.events
        )
        summary["result_matches_reference"] = _result_matches(
            run_result.result, reference
        )
        summary["recomputed_future_keys"] = len(lost_future_capture.future_keys)
        lost_chunk_keys = set()
        for key in lost_future_capture.future_keys:
            match = re.search(
                r"exec_batch-[a-f0-9]+-r(\d+)-c(\d+)-a\d+", key
            )
            if match:
                lost_chunk_keys.add((int(match.group(1)), int(match.group(2))))
        confirmed_retry_keys = set(recovered_chunk_keys) | lost_chunk_keys
        summary["confirmed_rescheduled_tasks"] = len(confirmed_retry_keys)
        summary["recovered_chunk_keys"] = [
            {"iteration": iteration, "task_id": task_id}
            for iteration, task_id in sorted(confirmed_retry_keys)
        ]
        observed_retries = max(summary["recovered_tasks"], len(confirmed_retry_keys))
        summary["failed_tasks"] = max(summary["failed_tasks"], observed_retries)
        summary["recovered_tasks"] = observed_retries
        summary["task_integrity"] = _check_task_integrity(
            summary, problem, chunk_size
        )
        summary["fault_injection_succeeded"] = summary["worker_failed_event"]
        if not summary["worker_failed_event"]:
            raise RuntimeError(
                "The run completed without a worker_failed event; increase workload duration "
                "or adjust --fault-after (seconds after worker startup)."
            )
        if not summary["result_matches_reference"]:
            raise RuntimeError(
                "Recovered Dask result does not match the sequential reference."
            )
        if not summary["task_integrity"]:
            raise RuntimeError(
                "The run produced missing or duplicate chunk results after worker loss."
            )
        if summary["recovered_tasks"] < 1:
            raise RuntimeError(
                "A worker failed, but no in-flight chunk was counted as rescheduled; "
                "increase workload duration or adjust --fault-after."
            )
        emitted_reschedules = {
            (event.get("iteration"), event.get("task_id"))
            for event in run_result.events
            if event.get("type") == "task_rescheduled"
        }
        for iteration, task_id in sorted(confirmed_retry_keys):
            if (iteration, task_id) in emitted_reschedules:
                continue
            recovery_event = {
                "type": "task_rescheduled",
                "iteration": iteration,
                "task_id": task_id,
                "confirmed_by": "completed_round_validation",
                "fallback": True,
                "t": time.time(),
            }
            run_result.events.append(recovery_event)
            if on_event:
                on_event(recovery_event)
        if not summary["recovered_event"]:
            recovery_event = {
                "type": "recovered",
                "workers": None,
                "rescheduled": summary["recovered_tasks"],
                "confirmed_by": "completed_result_validation",
                "fallback": True,
                "t": time.time(),
            }
            run_result.events.append(recovery_event)
            if on_event:
                on_event(recovery_event)
            summary["events"] = run_result.events
            summary["recovered_event"] = True
        summary["recovered_event_is_live"] = not any(
            event.get("type") == "recovered" and event.get("fallback")
            for event in run_result.events
        )
        runs.append(summary)
        if on_run:
            on_run("fault", summary, repeat, None)
    aggregate = {
        "mode": "dask",
        "scheduling": scheduling,
        "chunk_size": chunk_size,
        "workers": workers,
        "fault_after_seconds": inject_fault_at,
        "fault_injection_succeeded": all(
            run["fault_injection_succeeded"] for run in runs
        ),
        "worker_failed_event": all(run["worker_failed_event"] for run in runs),
        "recovered_event": all(run["recovered_event"] for run in runs),
        "recovered_event_is_live": all(
            run["recovered_event_is_live"] for run in runs
        ),
        "result_matches_reference": all(
            run["result_matches_reference"] for run in runs
        ),
        "task_integrity": all(run["task_integrity"] for run in runs),
        **_aggregate_runs(runs, repeats=repeats),
    }
    if on_run:
        on_run("fault_aggregate", aggregate, 0, None)
    return aggregate


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--algorithm",
        choices=("kmeans", "bfs", "degree", "pagerank", "skewed-degree"),
        default="kmeans",
    )
    parser.add_argument("--samples", type=int, default=20_000)
    parser.add_argument("--features", type=int, default=2)
    parser.add_argument("--clusters", type=int, default=3)
    parser.add_argument("--nodes", type=int, default=2_000)
    parser.add_argument("--edges", type=int, default=6_000)
    parser.add_argument("--cost-scale", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--experiment",
        choices=("chunks", "scheduling", "fault", "recovery"),
        default="chunks",
    )
    parser.add_argument("--mode", choices=("all", *MODES), default="all")
    parser.add_argument(
        "--scheduling",
        choices=("static", "dynamic", "balanced", "static_balanced"),
        default="dynamic",
    )
    parser.add_argument("--chunk-size", type=int, default=1_000)
    parser.add_argument("--fault-after", type=float, default=0.5)
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--checkpoint", help="Write local round checkpoints to this path.")
    parser.add_argument("--resume-from", help="Resume from a trusted local checkpoint.")
    parser.add_argument(
        "--stop-after-rounds",
        type=int,
        help="Save a resumable checkpoint after this many additional rounds.",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-chunks", type=int, default=10_000)
    parser.add_argument("--output", help="Write summary and per-task timeline CSV incrementally.")
    return parser.parse_args()


def main():
    args = _parse_args()
    _validate_repeats(args.repeats)
    problem = build_problem(
        args.algorithm,
        samples=args.samples,
        features=args.features,
        clusters=args.clusters,
        nodes=args.nodes,
        edges=args.edges,
        seed=args.seed,
        chunk_size=args.chunk_size,
        cost_scale=args.cost_scale,
    )
    writer = CsvResultWriter(args.output, args.algorithm) if args.output else None
    try:
        on_run = (
            (lambda experiment, summary, repeat, error: writer.write(
                experiment, summary, repeat, error
            ))
            if writer
            else None
        )
        if args.experiment == "chunks":
            modes = MODES if args.mode == "all" else (args.mode,)
            output = run_chunk_size_experiments(
                problem,
                modes=modes,
                workers=args.workers,
                scheduling=args.scheduling,
                repeats=args.repeats,
                max_chunks=args.max_chunks,
                on_run=on_run,
            )
        elif args.experiment == "scheduling":
            modes = PARALLEL_MODES if args.mode == "all" else (args.mode,)
            if any(mode not in PARALLEL_MODES for mode in modes):
                raise ValueError("scheduling comparison supports --mode multicore, dask, or all")
            output = {
                mode: run_scheduling_comparison(
                    problem,
                    mode=mode,
                    workers=args.workers,
                    chunk_size=args.chunk_size,
                    repeats=args.repeats,
                    schedulings=("static_balanced", args.scheduling),
                    on_run=on_run,
                )
                for mode in modes
            }
        elif args.experiment == "fault":
            if args.mode not in ("all", "dask"):
                raise ValueError("fault-tolerance experiment requires Dask (--mode dask)")
            output = run_fault_tolerance(
                problem,
                workers=args.workers,
                chunk_size=args.chunk_size,
                scheduling=args.scheduling,
                inject_fault_at=args.fault_after,
                repeats=args.repeats,
                max_iterations=args.max_iterations,
                on_run=on_run,
            )
            output.pop("runs", None)
        else:
            if args.mode not in ("all", "dask"):
                raise ValueError("checkpoint recovery requires Dask (--mode dask)")
            output = run_checkpoint_recovery(
                problem,
                workers=args.workers,
                chunk_size=args.chunk_size,
                scheduling=args.scheduling,
                checkpoint_path=args.checkpoint,
                resume_from=args.resume_from,
                stop_after_rounds=args.stop_after_rounds,
                max_iterations=args.max_iterations,
            )
            if writer:
                writer.write("recovery", output, 1, None)
        print(json.dumps(output, indent=2, default=_json_default))
    finally:
        if writer:
            writer.close()


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


if __name__ == "__main__":
    main()
