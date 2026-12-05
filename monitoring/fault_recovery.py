import hashlib
import hmac
import math
import os
import pickle
import re
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.engine_common import RunResult


_WORKER_LOSS_ERRORS = {
    "CancelledError",
    "CommClosedError",
    "FutureCancelledError",
    "KilledWorker",
    "WorkerLostError",
}
_CHECKPOINT_VERSION = 2
_CHECKPOINT_MAGIC = "monitoring-recovery-checkpoint"


def _checkpoint_fingerprint(problem, shared):
    payload = pickle.dumps(
        (type(problem), problem.__dict__, shared),
        protocol=pickle.HIGHEST_PROTOCOL,
    )
    return hashlib.sha256(payload).hexdigest()


def _read_checkpoint(path, *, fingerprint, configuration):
    """Read a trusted checkpoint and reject truncated or corrupted payloads.

    Pickle is intentionally retained for arbitrary problem state. The checksum
    detects accidental corruption; it is not an authenticity mechanism. Never
    load checkpoint files supplied by an untrusted party.
    """
    try:
        with Path(path).open("rb") as file:
            envelope = pickle.load(file)
        if (
            not isinstance(envelope, dict)
            or envelope.get("magic") != _CHECKPOINT_MAGIC
            or not isinstance(envelope.get("payload"), bytes)
            or not isinstance(envelope.get("sha256"), str)
        ):
            raise ValueError("invalid recovery checkpoint")
        payload = envelope["payload"]
        actual_digest = hashlib.sha256(payload).hexdigest()
        if not hmac.compare_digest(actual_digest, envelope["sha256"]):
            raise ValueError("recovery checkpoint checksum mismatch")
        checkpoint = pickle.loads(payload)
    except ValueError:
        raise
    except (OSError, EOFError, pickle.PickleError, AttributeError, TypeError) as exc:
        raise ValueError("invalid recovery checkpoint") from exc
    if not isinstance(checkpoint, dict):
        raise ValueError("invalid recovery checkpoint")
    required = {
        "format_version", "problem_fingerprint", "configuration", "iteration",
        "done", "state", "result", "tasks", "compute_time",
        "comm_overhead_est", "imbalance_est", "peak_ram_mb", "setup_time",
        "active_elapsed_seconds", "retry_keys", "events", "created_at",
    }
    if not required.issubset(checkpoint):
        raise ValueError("invalid recovery checkpoint")
    if checkpoint.get("format_version") != _CHECKPOINT_VERSION:
        raise ValueError("unsupported recovery checkpoint format")
    if checkpoint.get("problem_fingerprint") != fingerprint:
        raise ValueError(
            "checkpoint belongs to a different problem or input dataset"
        )
    if checkpoint.get("configuration") != configuration:
        raise ValueError(
            "checkpoint configuration differs; keep workers, chunk size, "
            "scheduling, retry limit, and max iterations unchanged"
        )
    return checkpoint


def _write_checkpoint(path, checkpoint):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            payload = pickle.dumps(checkpoint, protocol=pickle.HIGHEST_PROTOCOL)
            envelope = {
                "magic": _CHECKPOINT_MAGIC,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "payload": payload,
            }
            pickle.dump(envelope, file, protocol=pickle.HIGHEST_PROTOCOL)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _process_fault_chunk(task_id, chunk, state, context):
    from distributed import get_worker

    problem, shared = context
    try:
        worker = f"{get_worker().name} (pid={os.getpid()})"
    except ValueError:
        worker = str(os.getpid())
    started = time.time()
    partial = problem.process(chunk, shared, state)
    return task_id, worker, started, time.time(), partial


def run_recovering_dask(
    problem,
    *,
    workers,
    chunk_size,
    scheduling,
    inject_fault_at=None,
    on_event=None,
    checkpoint_path=None,
    resume_from=None,
    stop_after_rounds=None,
    max_iterations=100,
    max_retries=2,
    stall_timeout=300.0,
):
    """Run Dask rounds with worker retries and atomic, resumable checkpoints."""
    from distributed import Client, LocalCluster

    if workers < 1:
        raise ValueError("workers must be positive")
    if scheduling not in {"static", "dynamic", "static_balanced"}:
        raise ValueError("scheduling must be 'static', 'dynamic', or 'static_balanced'")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative")
    if inject_fault_at is not None and (
        not math.isfinite(inject_fault_at) or inject_fault_at < 0
    ):
        raise ValueError("inject_fault_at must be finite and non-negative")
    if not math.isfinite(stall_timeout) or stall_timeout <= 0:
        raise ValueError("stall_timeout must be finite and positive")
    if stop_after_rounds is not None and stop_after_rounds < 1:
        raise ValueError("stop_after_rounds must be positive")

    run_id = uuid.uuid4().hex
    events = []
    event_lock = threading.Lock()
    callback_errors = []

    def emit(event):
        task_id = event.get("task_id")
        mapper = getattr(execution_problem, "original_task_id", None)
        if task_id is not None and callable(mapper):
            event["task_id"] = mapper(task_id)
        with event_lock:
            events.append(event)
        if on_event:
            try:
                on_event(event)
            except Exception as exc:
                with event_lock:
                    callback_errors.append(exc)

    execution_problem = problem
    if scheduling == "static_balanced":
        from monitoring.experiments import _StaticLptProblem

        execution_problem = _StaticLptProblem(problem, workers)
    shared = execution_problem.shared()
    chunks = list(execution_problem.split(chunk_size))
    fingerprint = _checkpoint_fingerprint(execution_problem, shared)
    configuration = {
        "workers": workers,
        "chunk_size": chunk_size,
        "scheduling": scheduling,
        "max_iterations": max_iterations,
        "max_retries": max_retries,
        "stall_timeout": stall_timeout,
    }

    result = RunResult(
        mode="dask",
        n_workers=workers,
        chunk_size=chunk_size,
        scheduling=scheduling,
    )
    iteration = 0
    done = False
    retry_keys = set()
    created_at = time.time()
    elapsed_before_session = 0.0
    resume_payload = None
    if resume_from is not None:
        resume_payload = _read_checkpoint(
            resume_from,
            fingerprint=fingerprint,
            configuration=configuration,
        )
        iteration = resume_payload["iteration"]
        done = resume_payload["done"]
        state = resume_payload["state"]
        retry_keys = {tuple(item) for item in resume_payload["retry_keys"]}
        result.tasks = list(resume_payload["tasks"])
        result.iterations = iteration
        result.compute_time = resume_payload["compute_time"]
        result.comm_overhead_est = resume_payload["comm_overhead_est"]
        result.imbalance_est = resume_payload["imbalance_est"]
        result.peak_ram_mb = resume_payload["peak_ram_mb"]
        result.setup_time = resume_payload["setup_time"]
        result.total_time = resume_payload["active_elapsed_seconds"]
        result.run_time = result.total_time - result.setup_time
        result.result = resume_payload["result"]
        result.stopped = False
        events.extend(resume_payload["events"])
        created_at = resume_payload["created_at"]
        elapsed_before_session = resume_payload["active_elapsed_seconds"]
    else:
        state = execution_problem.init_state()

    destination = checkpoint_path or resume_from
    run_started = time.monotonic()

    def save_checkpoint(*, completed, final_result=None):
        if destination is None:
            return
        checkpoint = {
            "format_version": _CHECKPOINT_VERSION,
            "problem_fingerprint": fingerprint,
            "configuration": configuration,
            "created_at": created_at,
            "iteration": iteration,
            "done": completed,
            "state": state,
            "result": final_result,
            "tasks": result.tasks,
            "compute_time": result.compute_time,
            "comm_overhead_est": result.comm_overhead_est,
            "imbalance_est": result.imbalance_est,
            "peak_ram_mb": result.peak_ram_mb,
            "setup_time": result.setup_time,
            "active_elapsed_seconds": (
                elapsed_before_session + time.monotonic() - run_started
            ),
            "retry_keys": sorted(retry_keys),
            "events": events,
        }
        _write_checkpoint(destination, checkpoint)

    if resume_payload is None:
        save_checkpoint(completed=False)

    if resume_payload is not None:
        emit(
            {
                "type": "recovery_started",
                "checkpoint": str(resume_from),
                "completed_iterations": iteration,
                "checkpoint_already_complete": done,
                "t": time.time(),
            }
        )
        if done:
            save_checkpoint(completed=True, final_result=result.result)
            emit({"type": "run_finished", "t": time.time()})
            normalizer = getattr(execution_problem, "normalize_result", None)
            if callable(normalizer):
                normalizer(result)
                retry_normalizer = getattr(
                    execution_problem, "normalize_retry_keys", None
                )
                if callable(retry_normalizer):
                    retry_keys = retry_normalizer(retry_keys)
            result.failed_tasks = len(retry_keys)
            result.recovered_tasks = len(retry_keys)
            result.events = events
            if callback_errors:
                raise RuntimeError("an on_event callback failed") from callback_errors[0]
            return result, retry_keys

    cluster = None
    client = None
    inject_stop = threading.Event()
    injection = {"succeeded": False, "error": None}
    resolved_retry_keys = set()
    injected_lost_keys = set()
    failure_seen = False
    recovery_emitted = False
    injector = None

    try:
        setup_started = time.monotonic()
        cluster = LocalCluster(
            n_workers=workers,
            threads_per_worker=1,
            processes=True,
            dashboard_address=None,
        )
        client = Client(cluster)
        client.wait_for_workers(workers)
        context_future = client.scatter(
            (execution_problem, shared), broadcast=True
        )
        result.setup_time += time.monotonic() - setup_started
        work_started = (
            time.monotonic() + inject_fault_at
            if inject_fault_at is not None
            else None
        )

        def inject_worker_loss():
            nonlocal failure_seen
            assert work_started is not None
            while not inject_stop.is_set():
                remaining = work_started - time.monotonic()
                if remaining > 0:
                    inject_stop.wait(min(remaining, 0.05))
                    continue
                processing = client.processing()
                candidates = sorted(
                    (
                        (address, len(keys))
                        for address, keys in processing.items()
                        if keys
                    ),
                    key=lambda item: (-item[1], item[0]),
                )
                if not candidates:
                    inject_stop.wait(0.01)
                    continue
                address, _ = candidates[0]
                task_keys = sorted(processing[address])
                try:
                    pid = client.run(os.getpid, workers=[address])[address]
                    process = psutil.Process(pid)
                    process.kill()
                except Exception as exc:
                    injection["error"] = repr(exc)
                    inject_stop.wait(0.02)
                    continue
                injection["succeeded"] = True
                injection["lost_task_keys"] = task_keys
                for key in task_keys:
                    match = re.search(
                        rf"exec_batch-{run_id}-r(\d+)-c(\d+)-a\d+", key
                    )
                    if match:
                        injected_lost_keys.add(
                            (int(match.group(1)), int(match.group(2)))
                        )
                emit(
                    {
                        "type": "worker_failed",
                        "worker": address,
                        "lost_task_keys": task_keys,
                        "t": time.time(),
                    }
                )
                failure_seen = True
                return

        if inject_fault_at is not None:
            injector = threading.Thread(target=inject_worker_loss, daemon=True)
            injector.start()

        process = psutil.Process()
        monitor_state = {"last_sample": 0.0}

        def sample_runtime():
            now = time.monotonic()
            if now - monitor_state["last_sample"] < 0.5:
                return
            monitor_state["last_sample"] = now
            rss = 0
            for child in [process] + process.children(recursive=True):
                try:
                    if child.is_running():
                        rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            result.peak_ram_mb = max(result.peak_ram_mb, rss / 1e6)
            active = len(client.scheduler_info()["workers"])
            cpu_percent = psutil.cpu_percent(interval=None)
            emit(
                {
                    "type": "sample",
                    "t": time.time(),
                    "cpu_percent": cpu_percent,
                    "ram_mb": rss / 1e6,
                    "active_workers": active,
                    "completed": len(result.tasks),
                    "failed": len(retry_keys),
                    "rescheduled": len(retry_keys),
                }
            )

        def emit_recovered_if_ready(active_workers, round_complete=False):
            nonlocal recovery_emitted
            if not failure_seen or recovery_emitted or active_workers < workers:
                return
            if injected_lost_keys and not injected_lost_keys.issubset(
                resolved_retry_keys
            ):
                return
            if not injected_lost_keys and not round_complete:
                return
            recovery_emitted = True
            emit(
                {
                    "type": "recovered",
                    "workers": active_workers,
                    "rescheduled": len(resolved_retry_keys),
                    "t": time.time(),
                }
            )

        def confirm_injected_tasks(iteration, completed_ids):
            for failed_iteration, task_id in injected_lost_keys:
                logical_key = (failed_iteration, task_id)
                if failed_iteration != iteration or task_id not in completed_ids:
                    continue
                if logical_key not in retry_keys:
                    retry_keys.add(logical_key)
                    emit(
                        {
                            "type": "task_rescheduled",
                            "iteration": iteration,
                            "task_id": task_id,
                            "confirmed_by": "completed_round_validation",
                            "t": time.time(),
                        }
                    )
                resolved_retry_keys.add(logical_key)

        def wait_for_worker_recovery():
            timeout = min(stall_timeout or 15.0, 15.0)
            deadline = time.monotonic() + timeout
            while not recovery_emitted and time.monotonic() < deadline:
                active_workers = len(client.scheduler_info()["workers"])
                emit_recovered_if_ready(active_workers, round_complete=True)
                if recovery_emitted:
                    return
                sample_runtime()
                time.sleep(0.05)

        rounds_this_session = 0
        while (
            not done
            and iteration < max_iterations
            and (
                stop_after_rounds is None
                or rounds_this_session < stop_after_rounds
            )
        ):
            iteration += 1
            rounds_this_session += 1
            state_future = client.scatter(state, broadcast=True)
            jobs = []
            for task_id, chunk in enumerate(chunks):
                preferred_worker = None
                if scheduling in ("static", "balanced", "static_balanced"):
                    addresses = sorted(client.scheduler_info()["workers"])
                    if addresses:
                        preferred_worker = addresses[task_id % len(addresses)]
                jobs.append(
                    {
                        "task_id": task_id,
                        "chunk": chunk,
                        "attempt": 0,
                        "preferred_worker": preferred_worker,
                    }
                )

            pending = {}

            def submit(job):
                attempt = job["attempt"]
                key = (
                    f"exec_batch-{run_id}-r{iteration}-c{job['task_id']}-a{attempt}"
                )
                options = {
                    "key": key,
                    "pure": False,
                    "retries": 0,
                }
                if job["preferred_worker"]:
                    # Soft pin only. allow_other_workers=True lets Dask run (and
                    # steal) the task elsewhere, which is required so work pinned
                    # to a killed worker can still be recomputed after the nanny
                    # restarts it under a new address. Static/LPT placement is
                    # therefore a preference in this runner, not a guarantee.
                    options.update(
                        workers=[job["preferred_worker"]],
                        allow_other_workers=True,
                    )
                future = client.submit(
                    _process_fault_chunk,
                    job["task_id"],
                    job["chunk"],
                    state_future,
                    context_future,
                    **options,
                )
                pending[future] = job

            for job in jobs:
                submit(job)

            round_started = time.monotonic()
            last_progress = round_started
            outputs = []
            completed_ids = set()
            while pending:
                sample_runtime()
                active_workers = len(client.scheduler_info()["workers"])
                if active_workers < workers and not any(
                    event["type"] == "worker_failed" for event in events
                ):
                    failure_seen = True
                    emit(
                        {
                            "type": "worker_failed",
                            "worker": None,
                            "t": time.time(),
                        }
                    )
                emit_recovered_if_ready(active_workers)
                for future, job in list(pending.items()):
                    if future.status == "finished":
                        task_id, worker, started, ended, partial = future.result()
                        if task_id in completed_ids:
                            raise RuntimeError(
                                f"chunk {task_id} completed more than once in round {iteration}"
                            )
                        completed_ids.add(task_id)
                        logical_key = (iteration, task_id)
                        if logical_key in injected_lost_keys and logical_key not in retry_keys:
                            retry_keys.add(logical_key)
                            emit(
                                {
                                    "type": "task_rescheduled",
                                    "iteration": iteration,
                                    "task_id": task_id,
                                    "confirmed_by": "worker_lost_future_recomputed",
                                    "t": time.time(),
                                }
                            )
                        if logical_key in retry_keys:
                            resolved_retry_keys.add(logical_key)
                        outputs.append(
                            ((task_id, worker, started, ended), partial)
                        )
                        result.compute_time += max(0.0, ended - started)
                        result.iterations = iteration
                        pending.pop(future)
                        last_progress = time.monotonic()
                        emit_recovered_if_ready(
                            len(client.scheduler_info()["workers"])
                        )
                    elif future.status in ("error", "cancelled"):
                        try:
                            error = future.exception()
                        except Exception as exc:
                            error = exc
                        if (
                            type(error).__name__ not in _WORKER_LOSS_ERRORS
                            or job["attempt"] >= max_retries
                        ):
                            raise error
                        retry_keys.add((iteration, job["task_id"]))
                        job["attempt"] += 1
                        pending.pop(future)
                        submit(job)
                        emit(
                            {
                                "type": "task_rescheduled",
                                "iteration": iteration,
                                "task_id": job["task_id"],
                                "attempt": job["attempt"],
                                "reason": type(error).__name__,
                                "t": time.time(),
                            }
                        )
                        last_progress = time.monotonic()
                if pending and stall_timeout and (
                    time.monotonic() - last_progress > stall_timeout
                ):
                    raise TimeoutError(
                        f"no chunk completed for {stall_timeout} seconds"
                    )
                if pending:
                    time.sleep(0.01)

            if completed_ids != set(range(len(chunks))):
                raise RuntimeError(
                    f"round {iteration} completed chunks {sorted(completed_ids)}, "
                    f"expected {list(range(len(chunks)))}"
                )
            confirm_injected_tasks(iteration, completed_ids)
            outputs.sort(key=lambda item: item[0][0])
            result.tasks.extend(record for record, _ in outputs)
            busy = {}
            for (task_id, worker, started, ended), _ in outputs:
                busy[worker] = busy.get(worker, 0.0) + max(0.0, ended - started)
            if busy:
                busiest = max(busy.values())
                elapsed = time.monotonic() - round_started
                result.comm_overhead_est += max(0.0, elapsed - busiest)
                result.imbalance_est += max(
                    0.0, busiest - sum(busy.values()) / workers
                )
            state, done = execution_problem.update(
                state, [partial for _, partial in outputs]
            )
            emit(
                {
                    "type": "progress",
                    "mode": "dask",
                    "iteration": iteration,
                    "completed": len(result.tasks),
                    "failed": len(retry_keys),
                    "elapsed": time.monotonic() - run_started,
                }
            )
            emit_recovered_if_ready(
                len(client.scheduler_info()["workers"]), round_complete=True
            )
            if failure_seen and not recovery_emitted:
                wait_for_worker_recovery()
            result.failed_tasks = len(retry_keys)
            result.recovered_tasks = len(retry_keys)
            if done:
                result.result = execution_problem.finalize(state)
            save_checkpoint(
                completed=done,
                final_result=result.result if done else None,
            )

        if (
            not done
            and iteration >= max_iterations
            and (
                stop_after_rounds is None
                or rounds_this_session < stop_after_rounds
            )
        ):
            raise RuntimeError("maximum iterations reached before convergence")
        result.stopped = not done
        result.total_time = (
            elapsed_before_session + time.monotonic() - run_started
        )
        result.run_time = result.total_time - result.setup_time
        result.failed_tasks = len(retry_keys)
        result.recovered_tasks = len(retry_keys)
        result.events = events
        save_checkpoint(
            completed=done,
            final_result=result.result if done else None,
        )
    finally:
        inject_stop.set()
        if injector is not None:
            injector.join(timeout=1)
        if client is not None:
            client.close()
        if cluster is not None:
            cluster.close()

    if inject_fault_at is not None and not injection["succeeded"]:
        detail = f" ({injection['error']})" if injection["error"] else ""
        raise RuntimeError(
            "worker loss was not injected while a task was processing; "
            "increase workload duration or adjust fault timing" + detail
        )
    if callback_errors:
        raise RuntimeError("an on_event callback failed") from callback_errors[0]

    if result.stopped:
        emit(
            {
                "type": "checkpoint_saved",
                "checkpoint": str(destination) if destination else None,
                "completed_iterations": iteration,
                "t": time.time(),
            }
        )
    emit({"type": "run_finished", "t": time.time()})
    normalizer = getattr(execution_problem, "normalize_result", None)
    if callable(normalizer):
        normalizer(result)
        retry_normalizer = getattr(execution_problem, "normalize_retry_keys", None)
        if callable(retry_normalizer):
            retry_keys = retry_normalizer(retry_keys)
    result.failed_tasks = len(retry_keys)
    result.recovered_tasks = len(retry_keys)
    result.events = events
    if callback_errors:
        raise RuntimeError("an on_event callback failed") from callback_errors[0]
    return result, retry_keys
