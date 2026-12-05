# Monitoring, Fault Tolerance, Scheduling, and Chunk-Size Report

## Executive summary

The monitoring harness provides repeatable benchmark runs, per-task timeline
exports, correctness checks, worker-loss injection, and three parallel scheduling
policies: static round-robin, dynamic work distribution, and static LPT balancing.
LPT uses algorithm-specific estimated chunk costs to assign each iteration's chunks;
the monitoring adapter rearranges chunk order for the existing Engine's static
round-robin assignment, without changing shared Engine or algorithm source files.

The benchmark CSVs and this report were regenerated together on the same Python 3.14
environment. On the deliberately skewed workload, static LPT reduced measured
imbalance for both multicore and Dask; runtime results are reported with run-to-run
variation and are not claimed as universal speedups. Three Dask fault runs each
observed a live recovery event, matched the sequential result, and passed
chunk-integrity validation.

## Implementation and commands

Monitoring implementation is in this folder:

- `experiments.py`: repeated experiments, summary statistics, correctness validation,
  failure handling, and CSV export.
- `fault_recovery.py`: per-chunk Dask futures, bounded worker-loss retry handling,
  live failure/recovery events, CPU/RAM samples, round-completion checks, and local
  checkpoints for resuming after a driver restart.
- `test_experiments.py`: correctness, edge-case, load-balancing, external-reference,
  and fault-injection tests.
- `requirements.txt`: exact direct dependency versions used for validation.

Example runs from the repository root:

```powershell
python -m pip install -r monitoring\requirements.txt
python -m monitoring.experiments --experiment chunks --algorithm kmeans --samples 100000 --workers 4 --repeats 3 --max-chunks 10000 --output monitoring\chunk-metrics.csv
python -m monitoring.experiments --experiment scheduling --algorithm skewed-degree --nodes 64 --mode all --workers 4 --chunk-size 2 --cost-scale 0.001 --repeats 3 --output monitoring\scheduling-metrics.csv
python -m monitoring.experiments --experiment fault --algorithm kmeans --samples 50000 --clusters 5 --workers 4 --chunk-size 1000 --fault-after 0.5 --repeats 3 --output monitoring\fault-metrics.csv
python -m monitoring.experiments --experiment recovery --algorithm kmeans --samples 50000 --workers 4 --chunk-size 1000 --checkpoint monitoring\recovery.chk --stop-after-rounds 1
python -m monitoring.experiments --experiment recovery --algorithm kmeans --samples 50000 --workers 4 --chunk-size 1000 --resume-from monitoring\recovery.chk
python -m pytest monitoring\test_experiments.py -q
```

`--fault-after` is measured in seconds from the end of Dask cluster startup. The
fault experiment rejects fewer than two workers and fails if a worker failure is not
observed, results differ from the sequential reference, task IDs are missing or
duplicated, or no recovered tasks are counted. The CSV is written and flushed after
each individual run; it contains summary metric rows and one row per completed task
with round, worker name and process ID, start/end timestamps, and duration. It also
records a no-fault Dask baseline and paired run/total time differences for each fault
repeat.

Chunk and scheduling experiments require at least three repeats and report arithmetic
mean and sample standard deviation (`std` is zero for one sample, though the CLI
requires three). The chunk sweep has a configurable `--max-chunks` guard and records
errors per configuration rather than discarding other measurements.

## Environment and reproducibility

The pinned dependency set was installed and the complete monitoring suite passed on
Python 3.14.6. `requirements.txt` pins:

| Package | Version |
|---|---:|
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| psutil | 7.2.2 |
| dask / distributed | 2026.11.0 |
| pytest | 9.2.0 |
| networkx | 3.7 |
| scikit-learn | 1.9.1 |

All benchmark figures below were collected on Windows using Python 3.14.6 and the
pinned dependency versions above. Hardware:

- CPU: Intel Core i5-12450HX, 8 physical cores / 12 logical processors.
- Installed RAM: 23.71 GiB.

Measurements are from three runs per configuration. Process startup, operating-system
load, and runtime noise affect wall-clock values. The estimated utilization is task
compute time divided by measured run time and worker count; it is not CPU utilization.
CSV CPU averages/peaks come from system-wide `psutil` samples. Very short runs may not
capture a representative sample. Peak RAM is the sampled sum of process-tree RSS, which
can count shared pages more than once and can miss brief peaks between samples.

## Chunk-size experiment

Workload: K-Means, 100,000 generated samples, 2 features, 3 clusters, seed 42.
Multicore and Dask used 4 workers; sequential used 1. The experiment CSVs contain
three successful runs per configuration. Table entries are mean ± sample standard
deviation.

| Mode | Chunk | Run time (s) | Total time (s) | Peak RAM (MB) | Est. utilization | Communication estimate (s) |
|---|---:|---:|---:|---:|---:|---:|
| Sequential | 100 | 0.11271 ± 0.00523 | 0.11271 ± 0.00523 | 85.68 ± 2.74 | 89.3% | 0.00227 |
| Sequential | 1,000 | 0.04438 ± 0.00035 | 0.04438 ± 0.00035 | 87.98 ± 0.13 | 82.6% | 0.00029 |
| Sequential | 10,000 | 0.03608 ± 0.00047 | 0.03608 ± 0.00047 | 88.64 ± 0.83 | 81.3% | 0.00007 |
| Sequential | 50,000 | 0.04455 ± 0.00183 | 0.04455 ± 0.00183 | 88.25 ± 0.47 | 84.5% | 0.00003 |
| Multicore | 100 | 0.34776 ± 0.01043 | 2.73912 ± 0.03884 | 421.14 ± 3.08 | 13.5% | 0.28848 |
| Multicore | 1,000 | 0.06921 ± 0.00853 | 2.14396 ± 0.09156 | 424.97 ± 0.58 | 31.4% | 0.04129 |
| Multicore | 10,000 | 0.04555 ± 0.01115 | 2.34024 ± 0.23240 | 426.22 ± 0.68 | 36.3% | 0.01906 |
| Multicore | 50,000 | 0.04634 ± 0.00136 | 2.10363 ± 0.25467 | 426.25 ± 0.04 | 21.6% | 0.01906 |
| Dask | 100 | 8.98127 ± 0.08919 | 10.28221 ± 0.06991 | 648.82 ± 14.41 | 1.6% | 8.75663 |
| Dask | 1,000 | 0.99526 ± 0.01367 | 2.14535 ± 0.05114 | 639.03 ± 1.22 | 2.2% | 0.96185 |
| Dask | 10,000 | 0.23725 ± 0.02656 | 1.30778 ± 0.05561 | 632.14 ± 0.85 | 7.7% | 0.20747 |
| Dask | 50,000 | 0.20383 ± 0.01116 | 1.36328 ± 0.07988 | 631.41 ± 0.34 | 6.9% | 0.16689 |

### Interpretation

- Dask with chunk size 100 had about 8.76 s estimated scheduling/communication
  overhead, compared with about 0.17–0.21 s for chunks 10,000 and 50,000.
- For this 100k workload, Dask had its lowest mean total time at chunk size 10,000
  (1.308 s); 50,000 was close (1.363 s). Unlike the earlier 5k run, these settings
  create 10 and 2 chunks per iteration respectively.
- Sequential was fastest end-to-end. Multicore and Dask process startup dominated
  several configurations; fine-grained chunks increased measured run time.
- Peak process-tree RSS averaged about 86–89 MB sequentially, 421–426 MB multicore,
  and 631–649 MB for Dask.
- `chunk-check.csv` is a second sweep of the same chunk-size experiment (same modes,
  chunk sizes and per-run task counts), kept as a replication check. Its means differ
  from `chunk-metrics.csv` by up to about 17% (multicore chunk 100 total time), and
  the ranking of chunk sizes within each mode is unchanged. Treat differences of
  that size as run-to-run noise.
- A separate correctness test runs 1,000,000 K-Means samples sequentially. The
  million-sample configuration is correctness-tested, not included in this timing
  sweep. `--max-chunks` defaults to 10,000, so 1M samples with chunk size 100 is
  permitted but may be slow, particularly with repeated Dask runs.

## Load balancing: static, dynamic, and LPT

Workload: 64-node synthetic degree-centrality stress problem, chunk size 2, four workers,
three repetitions per scheduling policy and executor. The workload gives two chunks
much higher costs; round-robin static scheduling places both on the same worker. LPT
(`static_balanced`) estimates chunk cost from degree totals, orders expensive chunks
first, and greedily assigns each to the currently least-loaded worker. Scheduling order
was rotated across repetitions after a warm-up run. The adapter pads worker groups with
no-op tasks so every round-robin slot maps to the worker used by its plan; padding tasks
are removed from result timelines and task-integrity counts.

| Executor | Policy | Mean run time (s) | Mean imbalance (s) | Mean worker-time imbalance ratio |
|---|---|---:|---:|---:|
| Multicore | Static | 0.94815 ± 0.01445 | 0.29760 ± 0.00076 | 3.505 |
| Multicore | Dynamic | 0.74062 ± 0.01484 | 0.08665 ± 0.00434 | 1.731 |
| Multicore | Static LPT | 0.74059 ± 0.01444 | 0.08148 ± 0.00034 | 1.683 |
| Dask | Static | 0.48167 ± 0.01006 | 0.29777 ± 0.00154 | 3.481 |
| Dask | Dynamic | 0.43524 ± 0.12494 | 0.21749 ± 0.11265 | 2.831 |
| Dask | Static LPT | 0.26757 ± 0.00692 | 0.08104 ± 0.00051 | 1.676 |

All policy runs matched the sequential reference and passed per-iteration task-ID
integrity checks. Relative to static, LPT reduced measured imbalance by about 72.6%
with multicore and 72.8% with Dask. For run time, the picture depends on the executor:
on Dask, LPT had the lowest mean (0.268 s, versus 0.435 ± 0.125 s dynamic and 0.482 s
static); on multicore, LPT and dynamic tie (0.7406 s each) and both beat static
(0.948 s). These results validate assignment and show a benefit for this skew pattern;
they do not prove a speedup for every algorithm or graph.

Limitations of this comparison:

- **LPT has an exact cost estimate here.** The synthetic task sleeps for
  `sum(degrees) * cost_scale`, which is exactly the cost LPT plans with, so this is a
  best case for LPT. Real algorithms have noisy estimates. LPT is checked for
  correctness on K-Means (`test_static_lpt_preserves_iterative_kmeans_result`) but its
  performance has only been measured on this synthetic workload.
- **The skew is constructed.** The two heavy chunks are chosen so that round-robin puts
  them on the same worker; the large static imbalance is therefore by design.
- **Three repeats are noisy for dynamic scheduling on Dask.** Its imbalance ratio has
  a standard deviation of about 0.95 on a mean of 2.83, so its position relative to
  static and LPT should not be over-read. `--repeats 10` gives tighter estimates.

## Fault tolerance

Three paired Dask fault and no-fault baseline runs used K-Means with 50,000 generated
samples, 2 features, 5 clusters, seed 42, four workers, dynamic scheduling, chunk size
1,000, and a worker kill 0.5 seconds after cluster startup.

| Measure | Observed |
|---|---:|
| Runs with `worker_failed` event | 3 / 3 |
| Runs with a live `recovered` event | 3 / 3 |
| Runs matching sequential reference | 3 / 3 |
| Runs passing task-integrity check | 3 / 3 |
| Lost futures seen in the Dask scheduler log (best-effort) | 2, 2, 12 |
| Confirmed rescheduled chunks | 2, 2, 12 |
| Mean confirmed rescheduled chunks | 5.33 ± 5.77 |
| Iterations / completed tasks | 39 / 1,950 each |
| Faulted mean run time | 8.252 ± 0.300 s |
| No-fault baseline mean run time | 8.503 ± 0.351 s |
| Paired run-time difference (fault - baseline) | -0.250 ± 0.398 s |
| Faulted mean end-to-end time | 9.376 ± 0.318 s |
| No-fault baseline mean end-to-end time | 9.735 ± 0.430 s |
| Faulted mean peak process-tree RSS | 625.3 ± 10.97 MB |

The monitoring fault runner submits one keyed Dask future per chunk and iteration.
Each round waits for every expected chunk ID exactly once before updating iterative
algorithm state. If a future reports worker-loss, it is resubmitted up to the configured
retry limit; Dask also recomputes futures whose worker disappears. A live `recovered`
event is emitted once the replacement worker is back and the affected in-flight tasks
have completed. This event means that worker recovery and affected work are complete;
the experiment's final success flag is set only after result/reference validation.
The event precedes the `run_finished` event. A clearly marked
`fallback=true` event is added by the experiment wrapper only if live recovery could
not be observed; these three runs needed no fallback. Final recovery is reported only
after round integrity and equality with the sequential reference are verified.
The runner captures in-flight task keys on the killed worker and associates them with
completed chunk IDs before reporting rescheduling. The scheduler-log count is a
secondary cross-check: it matches this harness's own task-key prefix together with a
loose "lose/lost" test on Dask's warning text, so a rewording of that message does not
zero the count, but it still depends on Dask logging the event. The confirmed
rescheduled-chunk figure is driven by the runner's own bookkeeping and does not depend
on the log.

Each fault repeat also runs the same Dask workload without injection. The measured
paired fault-minus-baseline time difference was -0.250 ± 0.398 s, so this run set does
not show a statistically clear runtime penalty; timing variability is larger than the
observed mean difference. Do not interpret the negative mean as recovery making a run
faster.

### Dask worker restart and retry behavior

The tested Dask Distributed version is 2026.11.0. `LocalCluster(processes=True)` uses
Dask's nanny-managed workers by default; logs during the fault test show the nanny
restarting the killed worker. Consequently, the surviving workers can recompute lost
work while the replacement worker returns. The test demonstrates scheduler-level
recomputation and nanny restart; it does not claim that every retried task ran only on
pre-existing survivor processes.

In the fault runner, `static` and `static_balanced` placement is a soft preference
(`allow_other_workers=True`), so Dask may run or steal a task on another worker. This is
deliberate: a task hard-pinned to a killed worker's address could never be recomputed
once the nanny restarts the worker under a new address. The static-versus-LPT
comparison in the scheduling experiment uses the main Engine and is not affected; the
fault experiment itself uses dynamic scheduling.

Dask's installed `distributed.scheduler.allowed-failures` default is 3. The monitoring
runner sets task-level exception retries to zero and performs bounded application-level
resubmission for recognized worker-loss exceptions; Dask itself can also recompute work
after a worker disappears. Ordinary task-code exceptions are surfaced rather than
silently retried. The fault test compares output and checks for missing or duplicate
logical chunk results.

**Recoverable:** unfinished, pure chunk computations can be recomputed. Iterative
algorithm state is maintained in the driver and only advanced after a completed round.
For driver/application restarts on the same machine, the recovery runner can save
atomic checkpoints after completed rounds and resume from them. It validates the
problem/input fingerprint and run configuration before starting workers. A crash in
the middle of a round resumes from the previous checkpoint and recomputes that whole
round; completed task outputs within the uncommitted round are intentionally discarded.

**Not recoverable:** side effects inside tasks are not rolled back; worker-local files
and in-memory state are not restored. Checkpoints are local Python pickle files with a versioned SHA-256 integrity envelope and atomic replacement:
resume only from trusted files and do not treat them as portable or shared storage. The checksum detects accidental corruption, not malicious tampering; pickle files remain unsafe to load from untrusted sources.
External side effects performed by tasks must be idempotent or independently
compensated; this harness cannot undo them.

`run_fault_tolerance()` exposes an `on_event` callback with `progress`, `sample`
(CPU/RAM), `worker_failed`, `task_rescheduled`, and `recovered` events. The recovery
event reports the restored worker count and is emitted during the run, after the lost
work completes. The fault runner is a monitoring-owned Dask implementation; it does
not call `Engine().run(mode="dask")`. A GUI demo should invoke this recovery experiment
to receive its live events. The existing GUI is not wired to this API by this change.
Fault task labels include both Dask worker name and process ID, so a nanny restart that
reuses a worker name appears as a new process in the timeline. Task counts can differ
substantially among workers because Dask dynamically schedules tasks and a replacement
process may receive recomputed work; equal-sized chunks do not imply equal task counts.

## Validation and tests

The complete 30-test monitoring suite passed on Python 3.14.6. The suite covers:

- K-Means and degree-centrality result equivalence across sequential, multicore, and
  Dask execution.
- One worker, workers outnumbering chunks, tiny and larger K-Means datasets, empty
  PageRank input, uneven chunk boundaries, and large chunk sizes.
- Three-run chunk statistics, per-task non-zero timing, and incremental CSV timeline
  output.
- Static, dynamic, and LPT correctness against sequential, plus no missing or duplicate
  chunk IDs and reduced LPT imbalance on a skewed test workload.
- Dask K-Means worker loss, worker/recovery events, task retry counts, output equality,
  live-event ordering, baseline measurements, and chunk integrity.
- PageRank equivalence across all three Engine modes, a Stop event, and a sequential
  run with one million K-Means samples.
- Same-machine checkpoint/resume after committed rounds, sequential-reference and
  integrity checks, and rejection of mismatched or invalid checkpoint files.
- Small reference checks against NetworkX PageRank and scikit-learn K-Means.

Run them with:

```powershell
python -m pytest monitoring\test_experiments.py -q
```

## Conclusions and remaining scope

The requested monitoring measurements, three-repeat statistics, per-task CSV export,
load-balancing strategy, live worker-recovery events, fault baseline, and edge/reference
tests are implemented. The skewed workload demonstrates that LPT reduces measured
worker-time imbalance; runtime improvements remain executor- and workload-dependent.
For K-Means at 100,000 samples, sequential was fastest end-to-end, while larger Dask
chunks reduced scheduling overhead compared with chunk size 100.

The measured commands and generated timeline exports are available as
`chunk-metrics.csv`, `scheduling-metrics.csv`, and `fault-metrics.csv` in this folder
(plus `chunk-check.csv`, the chunk-size replication described above).
GUI wiring remains for the GUI team; the monitoring side exposes the event callback.
