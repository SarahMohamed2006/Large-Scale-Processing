# Distributed Processing Lab

A Python desktop application for experimenting with sequential, multi-core, and distributed execution of large computational workloads. The application lets users configure datasets and execution parameters, monitor experiments while they run, compare performance, verify results against a sequential reference, and export experiment data.

> **Implemented project scope:** This repository includes **K-Means clustering** and **graph processing** (BFS, PageRank, and degree centrality).

## Contents

- [Project objectives](#project-objectives)
- [Project structure](#project-structure)
- [Implemented functionality](#implemented-functionality)
- [Execution modes](#execution-modes)
- [Architecture](#architecture)
- [Algorithms and workloads](#algorithms-and-workloads)
- [Requirements](#requirements)
- [Installation](#installation)
- [Run the application](#run-the-application)
- [Using the GUI](#using-the-gui)
- [Input data formats](#input-data-formats)
- [Performance measurements](#performance-measurements)
- [Results, history, and exports](#results-history-and-exports)
- [Testing and correctness](#testing-and-correctness)
- [Benchmarks](#benchmarks)
- [Command-line experiments](#command-line-experiments)
- [Known limitations](#known-limitations)

## Project objectives

The project explores how the same computational problem behaves under three execution strategies:

1. **Sequential:** execute the workload in one process and use its output as the correctness reference.
2. **Multi-core:** divide work into chunks and execute them in multiple Python processes.
3. **Distributed:** submit chunks as tasks to workers managed by Dask Distributed. A local Dask cluster on one machine is used; a multi-machine cluster is not required.

The goal is not only to compare elapsed time, but also to understand startup and communication overhead, chunk size, scheduling, worker utilization, memory use, scalability, and the effect of worker failures.

## Project structure

```text
├── algorithms/
│   ├── graph/               # BFS, PageRank, degree centrality, graph generation
│   └── kmeans/              # K-Means implementation and chunk processing
├── benchmarks/
│   ├── graph/               # Graph benchmarks and validation scripts
│   └── kmeans/              # K-Means benchmarks and plotting scripts
├── datasets/                # Dataset generation and loading
├── data.csv                 # Sample 2-D K-Means CSV (x,y header, 50,000 rows)
├── engine/
│   ├── engine.py            # Execution-mode dispatcher
│   ├── engine_common.py     # Shared problem/result interfaces
│   ├── sequential_engine.py
│   ├── multicore_engine.py
│   └── distributed_engine.py
├── gui/                     # PyQt6 screens, monitoring worker, charts, analysis, reports
├── monitoring/              # Monitoring, scheduling, chunk-size and Dask fault-recovery experiments (see REPORT.md)
├── problems/                # K-Means and graph adapters (plus demo problems) for the execution engine
├── results/                 # Benchmark CSVs and generated GUI history
├── tests/                   # Algorithm and engine tests (monitoring tests are in monitoring/)
├── controller.py            # GUI-to-engine controller
├── main.py                  # Desktop application entry point
├── run_demo.py              # Minimal engine demo (sum of squares in all three modes)
├── run_graph.py             # Graph command-line experiments
├── run_kmeans.py            # K-Means command-line experiments
└── requirements.txt         # Main application dependencies
```

## Implemented functionality

The application provides:

- Synthetic dataset generation and file loading for supported workloads.
- Configuration of the problem, algorithm, dataset parameters, execution mode, worker count, chunk size, scheduling policy, repetitions, and random seed.
- Sequential, multi-core, distributed, and **Compare all three** experiment modes.
- Optional verification of parallel/distributed results against a sequential reference.
- Live progress, elapsed time, active workers, completed/failed tasks, CPU usage, RAM usage, and event messages.
- Stop controls and worker-failure injection for supported parallel runs.
- Four result visualizations: execution time, speedup and efficiency, chunk-size effect, and worker timeline.
- Experiment history persisted locally between application sessions.
- CSV export, chart image export, and PDF performance-report export.
- Experiment sweeps for worker count, chunk size, scheduling policy, and (for K-Means) dataset size and K.

## Execution modes

| Mode | Implementation | Description |
|---|---|---|
| Sequential | `engine/sequential_engine.py` | Runs chunks in the main execution process and provides the reference output. |
| Multi-core | `engine/multicore_engine.py` | Uses Python multiprocessing to execute work in separate processes. |
| Distributed | `engine/distributed_engine.py` | Uses Dask Distributed workers and a local cluster. |

The engine is coordinated through `engine/engine.py`. Shared problem data and chunk results are handled through the common problem interface in `engine/engine_common.py`.

## Architecture

The application is organized into four main layers, corresponding to the project specification:

- **Computational engine (`engine/`, `problems/`, `algorithms/`)** — runs the selected algorithm in sequential, multi-core, or Dask mode. Problem adapters define how work is divided, processed, and combined.
- **Monitoring (`gui/experiment_worker.py`, `monitoring/`)** — runs experiments outside the GUI event loop, collects progress and resource/task events, and supports fault-recovery demonstrations.
- **Results (`gui/analysis.py`, `gui/charts.py`, `gui/report.py`)** — calculates derived performance measures, stores history, draws charts, and creates CSV/PNG/PDF exports.
- **Graphical interface (`gui/`)** — provides the Configure & Run, Live Monitor, and Results screens.

The high-level flow is:

```text
User configuration
       |
       v
PyQt6 desktop interface
       |
       v
Controller / experiment worker
       |
       v
Problem adapter and computational engine
       |
       +------ Sequential runner
       +------ Multi-core runner (multiprocessing)
       +------ Distributed runner (Dask)
       |
       v
Progress events + result records
       |
       v
Live Monitor / Results / History / Exports
```

## Algorithms and workloads

### K-Means clustering

The K-Means implementation is provided in `algorithms/kmeans/` and integrated through `problems/kmeans_problem.py`.

The workload assigns each numerical data point to its nearest cluster center, calculates per-cluster partial sums and counts, combines those partial results, updates the centers, and repeats until convergence or the configured iteration limit is reached. The three execution modes use the same initial centers for a fair correctness comparison.

GUI parameters include:

- Dataset: generate synthetic points or load a CSV file.
- Number of points (generated data): 10,000, 100,000, or 1,000,000.
- Number of clusters (`K`).
- Number of dimensions/features.
- Maximum iterations.
- Optional sweeps over dataset size and K.

### Graph processing

Graph algorithms are implemented in `algorithms/graph/` and connected to the engine through `problems/graph_problem.py`.

The available algorithms are:

- **Breadth-First Search (BFS):** computes shortest-path distances from selected source nodes in an unweighted graph. Unreachable nodes have distance `-1`.
- **PageRank:** iteratively updates node ranks using the damping factor and convergence tolerance.
- **Degree centrality:** calculates each node's degree divided by `n - 1` (zero for graphs with at most one node).

Graphs can be generated synthetically or loaded from an edge-list file. The GUI exposes node and edge counts, directed/undirected selection for generated graphs, algorithm selection, BFS source count, PageRank damping, and maximum iterations.

**Algorithm validation:** NetworkX and scikit-learn are included as validation/test dependencies; they are not used as the application's main implementations of graph processing or K-Means.

## Requirements

- Python (the monitoring report in `monitoring/REPORT.md` was generated with **Python 3.14.6**).
- Packages listed in the root `requirements.txt`:
  - NumPy
  - pandas
  - psutil
  - Matplotlib
  - PyQt6
  - Dask with Distributed
  - scikit-learn, NetworkX, and pytest for validation/testing
  - Optional: `py-cpuinfo`, which adds the CPU model name to the PDF report

The root `requirements.txt` currently lists its dependencies without version pins. `monitoring/requirements.txt` contains a separately pinned environment for the monitoring experiments. For the main GUI application, install the root requirements file.

## Installation

Run these commands from the repository root (the directory containing `main.py` and `requirements.txt`).

### Windows (PowerShell)

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, either allow script activation for the current terminal according to your system policy or use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If installation fails on a particular Python version, use a Python version supported by the installed PyQt6, NumPy, pandas, and Dask releases, then reinstall the requirements in a fresh virtual environment.

## Run the application

From the repository root, with the virtual environment activated:

```bash
python main.py
```

This starts the real application and uses the sequential, multiprocessing, and Dask execution backends.

To open the GUI in mock mode (for checking screen layout and basic UI interactions without running the real algorithms):

```bash
python main.py --mock
```

> Mock mode is only for interface demonstrations. Its simulated results do **not** validate algorithm correctness or real performance.

Run commands from the repository root so Python can resolve the project packages correctly. On Windows, the application uses multiprocessing's `spawn` start method; keep the `if __name__ == "__main__":` entry-point guard when creating additional scripts that start worker processes.

## Using the GUI

The interface contains three main screens/tabs.

### 1. Configure & Run

1. Select **K-Means** or **Graph**.
2. Choose whether to generate a synthetic dataset or **Load from file**.
3. Set the algorithm-specific parameters.
4. Choose **Sequential**, **Multi-core**, **Distributed**, or **Compare all three**.
5. Set the number of workers, chunk size (or `Auto`), scheduling policy, number of repetitions, and random seed.
6. Keep **Verify results against the sequential run** enabled when checking correctness.
7. Optionally enable worker-count, chunk-size, scheduling, dataset-size, or K sweeps. Each sweep varies the selected setting around the base configuration.
8. Start the experiment. Use Stop to request cancellation.

The default number of workers is limited by the logical CPU count detected on the machine. The worker control is disabled for Sequential mode because that mode uses one process.

### 2. Live Monitor

While an experiment runs, the monitor displays progress, the current configuration, elapsed time, active workers, completed and failed tasks, CPU and RAM measurements, and event messages. The worker timeline information is also recorded for later inspection in Results.

The monitor includes a **Kill a worker** button for supported engine runs (it is disabled in Sequential mode). For the fault-tolerance demonstration, the Configure & Run screen also provides a timed worker-kill option (kill one worker a set number of seconds into the run) and, for Distributed mode, a monitoring fault runner that reports failure, rescheduling, and recovery events. The monitoring fault runner requires at least two workers. A very short computation may finish before the configured failure time, so use a sufficiently large workload and choose a suitable delay.

### 3. Results

Use **Dataset / problem** to choose which group of experiments is shown, and **Speedup based on** to calculate speedup and efficiency from either total time (end-to-end, including start-up) or run time (computation only).

The Results screen provides four charts:

1. **Execution time:** compares sequential, multi-core, and distributed execution. The report distinguishes end-to-end total time (including setup) from computation/run time.
2. **Speedup and efficiency:** plots performance against the number of workers.
3. **Chunk-size effect:** compares total time, estimated communication overhead, and peak RAM across chunk sizes.
4. **Worker timeline:** shows which worker executed tasks and when, helping inspect worker utilization and load balance.

A history table stores individual experiment records. Select a history row to display its worker timeline.

## Input data formats

### K-Means CSV

- Select **Load from file** in the K-Means section and browse to the CSV.
- The file must be a CSV with a header row and numeric feature columns.
- Each row represents one data point; each numeric column represents one feature.
- The loader rejects empty data and non-finite values (such as NaN or infinity).
- Do not include a non-numeric identifier or label column unless it is removed before loading.

Example:

```csv
feature_1,feature_2,feature_3
1.2,3.4,5.6
2.1,4.0,6.2
```

### Graph edge list

- Select **Load from file** in the Graph section and browse to the edge list.
- Use a text edge-list file with one edge per line, represented by two node identifiers separated by whitespace (for example `0 1`).
- Lines beginning with `#` are comments; an optional header is supported by the graph loader.
- Use consistent node identifiers throughout the file. The application converts the loaded graph into its internal representation.

Example:

```text
# source target
0 1
1 2
2 3
0 3
```

For generated graphs, set the node count, edge count, and directed/undirected option in the GUI.

## Performance measurements

For each configuration, the application records performance information used by the Results screen and exported report.

- **Execution time:** end-to-end total time and computation/run time.
- **Speedup:** `S(n) = T(1) / T(n)`, where `T(1)` is the sequential reference time and `T(n)` is the time with `n` workers.
- **Efficiency:** `E(n) = S(n) / n`.
- **Scalability:** interpreted from speedup as worker count and workload size change.
- **Communication overhead estimate:** time attributed to setup/data transfer/result collection relative to computation.
- **Memory consumption:** sampled peak RAM usage.
- **Worker activity:** task events and worker timeline data, used to inspect utilization and imbalance.

Set repetitions to at least **3** for measurements intended for the final report, as required by the assignment. Report averages and identify the machine, software versions, workload sizes, and parameters used. Results depend on hardware, operating-system load, dataset size, task granularity, and process/cluster startup costs; parallel execution is not guaranteed to be faster for small workloads.

### Scheduling and load balancing

The application supports three scheduling choices:

- **Static:** tasks are assigned to workers before execution.
- **Dynamic:** a worker receives another task when it becomes available.
- **Balanced:** a static longest-task-first strategy that uses previously measured task durations to order work (particularly relevant to iterative workloads).

Use the scheduling sweep to compare the policies. Use the worker timeline to inspect idle periods and differences in worker completion times. The observed benefit depends on the workload and how uneven task costs are.

### Chunk size

Chunk size controls how many points/nodes (or BFS source nodes, as adapted by the problem) are grouped into one task. The GUI offers common values and `Auto`; it also supports a chunk-size sweep. Small chunks can increase scheduling and communication overhead, while large chunks can reduce parallelism and affect memory use. Compare multiple chunk sizes rather than assuming one is optimal.

### Fault tolerance

The Dask fault-tolerance workflow is intended to demonstrate worker failure detection, rescheduling of unfinished work, completion, and correctness checking against the sequential result. Tick the timed worker-kill option in **Fault tolerance**, select Distributed mode with at least two workers, use a workload long enough to still be running at the failure time, and inspect the Live Monitor events. Record the fault run separately in the final report. The monitoring harness, its commands and its measured scheduling, chunk-size and fault-recovery results are documented in `monitoring/REPORT.md`.

## Results, history, and exports

- Experiment history is saved locally to `results/gui_history.json` after completed runs and is reloaded when the application starts.
- **Export to CSV** saves the experiment-history measurements and derived speedup/efficiency fields.
- **Save charts as PNG** exports the charts as image files.
- **Export PDF report** generates a performance report from the Results screen (bonus functionality in the assignment).
- **Clear history** removes the locally stored experiment history. Export any records you need before clearing it.

Generated result files are stored or exported separately from the source code. The `results/` directory also contains benchmark result CSVs committed with the project.

## Testing and correctness

Run all tests from the repository root.

```bash
# pytest / unittest suites
python -m pytest tests/test_kmeans.py tests/test_graph.py monitoring/test_experiments.py

# script-style suites (they print PASS / FAIL for every check; pytest does not collect them)
python tests/test_engine.py
python tests/test_kmeans_engine.py
python tests/test_graph_engine.py
```

The test files are organized as follows:

- `tests/test_kmeans.py` — K-Means algorithm checks.
- `tests/test_graph.py` — graph algorithm checks (unittest).
- `tests/test_engine.py` — engine checks on demo problems (script style).
- `tests/test_kmeans_engine.py` — K-Means integration with the execution modes (script style).
- `tests/test_graph_engine.py` — graph integration with the execution modes (script style).
- `monitoring/test_experiments.py` — correctness, edge-case, load-balancing and fault-injection tests for the monitoring harness.

The correctness principle is that multi-core and distributed results should match the sequential reference for the same input and configuration. For additional validation, the project includes benchmark/validation scripts that compare selected results with scikit-learn or NetworkX. Run tests and experiments with identical input data, parameters, and initial centers when comparing numerical outputs.

The assignment also calls for checking uneven chunk divisions, one worker, more workers than chunks, very small and large datasets, and correctness after a fault-tolerance scenario. Include the tests actually performed and their outcomes in the final report; do not mark an unperformed scenario as passed.

## Benchmarks

Run these from the repository root. Each configuration is repeated several times and the raw and summary CSVs are written to `results/`.

K-Means (results in `results/kmeans/`):

```bash
python -m benchmarks.kmeans.benchmark              # dataset sizes 10k / 100k / 1M
python -m benchmarks.kmeans.worker_benchmark       # number of workers
python -m benchmarks.kmeans.chunk_benchmark        # chunk size
python -m benchmarks.kmeans.scheduling_benchmark   # static / dynamic / balanced
python -m benchmarks.kmeans.k_values_benchmark     # K = 3, 5, 10
```

Plot scripts read the summary CSVs and write the charts to `results/kmeans/plots/`:

```bash
python -m benchmarks.kmeans.plot_results
python -m benchmarks.kmeans.plot_worker_results
python -m benchmarks.kmeans.plot_chunk_results
python -m benchmarks.kmeans.plot_scheduling_results
python -m benchmarks.kmeans.plot_k_values_results
```

Graph processing (CSVs in `results/graph/`; these call the standalone multi-core and Dask modules in `algorithms/graph/`, not the GUI engine):

```bash
python -m benchmarks.graph.benchmark                         # BFS, graph density
python -m benchmarks.graph.benchmark_pagerank                # PageRank, graph density
python -m benchmarks.graph.benchmark_pagerank_scalability    # PageRank, workers / graph size
python -m benchmarks.graph.benchmark_degree                  # degree centrality, graph density
python -m benchmarks.graph.benchmark_degree_scalability      # degree centrality, workers / graph size
python -m benchmarks.graph.communication_benchmark           # data exchanged per algorithm
python -m benchmarks.graph.memory_benchmark                  # peak memory
python -m benchmarks.graph.validate_networkx                 # check results against NetworkX
python -m benchmarks.graph.plots.plot_all                    # all graph plots -> results/graph/plots/
```

The scheduling, chunk-size and fault-recovery experiments of the monitoring harness are separate; see `monitoring/REPORT.md`.

## Command-line experiments

The GUI is the main entry point. Two additional scripts can run algorithm experiments directly from a terminal.

### K-Means

```bash
python run_kmeans.py --n 100000 --features 2 --k 3 --workers 4 --chunk 10000
```

Load a CSV instead of generating data:

```bash
python run_kmeans.py --csv path/to/data.csv --k 3 --workers 4 --chunk 10000
```

### Graph processing

Run all graph algorithms:

```bash
python run_graph.py --algo all --nodes 20000 --edges 100000 --workers 4 --chunk 10000
```

Run one algorithm (valid choices: `bfs`, `pagerank`, `degree`, `all`):

```bash
python run_graph.py --algo pagerank --nodes 20000 --edges 100000 --workers 4
```

Both scripts accept options for execution modes, scheduling, seed, and other algorithm parameters. Use `--help` to see the available arguments:

```bash
python run_kmeans.py --help
python run_graph.py --help
```

## Known limitations

- The Dask configuration runs a local cluster on one machine. It demonstrates distributed task execution but is not a multi-node deployment guide.
- Performance depends strongly on workload size and machine resources. Worker startup, serialization, scheduling, and communication can make parallel/distributed runs slower than sequential runs, especially for small tasks.
- The GUI's worker-count maximum is based on the detected logical CPU count. Sequential mode always uses one process.
- Fault-tolerance results depend on the workload lasting long enough for the configured worker failure to occur. A run that finishes first does not demonstrate recovery.
- The repository's root dependency file is not version-pinned. Record the actual Python and package versions used when reporting experimental results.
