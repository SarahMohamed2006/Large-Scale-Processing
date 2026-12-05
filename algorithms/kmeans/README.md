# Large-Scale K-Means Clustering

## 1. Overview

This module implements the K-Means clustering algorithm
from scratch using Python and NumPy.

The algorithm groups numerical data points into K clusters
by minimizing the sum of squared distances between points
and their assigned cluster centers (SSE).

The implementation supports three execution modes:

- Sequential Processing
- Multi-core Processing
- Distributed Processing using Dask

All three modes use the same initial centroids to ensure
consistent and comparable results.

Scikit-learn is used only for validating the correctness
of the implementation.

## 2. Project Structure

### Algorithm Implementation

- `algorithms/kmeans/kmeans.py`
  Implements the main K-Means algorithm, centroid initialization,
  cluster assignment, centroid updates, convergence checking, and SSE calculation.

- `algorithms/kmeans/chunk_processing.py`
  Implements chunk processing, partial sums and counts,
  result aggregation, and global centroid updates.

### Dataset Management

- `datasets/kmeans_data.py`
  Handles synthetic dataset generation and CSV loading.

### Engine Integration

- `problems/kmeans_problem.py`
  Connects the K-Means implementation to the shared computational engine.

- `run_kmeans.py`
  Provides a command-line interface for running K-Means experiments.

### Testing

- `tests/test_kmeans.py`
  Validates the algorithm and compares its results with Scikit-learn.

- `tests/test_kmeans_engine.py`
  Validates correctness across execution modes, scheduling strategies,
  different worker counts, chunk sizes, and worker failure scenarios.

### Benchmarking

- `benchmarks/kmeans/benchmark.py`
  Evaluates the effect of dataset size.

- `benchmarks/kmeans/worker_benchmark.py`
  Evaluates the effect of the number of workers.

- `benchmarks/kmeans/chunk_benchmark.py`
  Evaluates the effect of chunk size.

- `benchmarks/kmeans/scheduling_benchmark.py`
  Compares scheduling strategies.

- `benchmarks/kmeans/k_values_benchmark.py`
  Evaluates the effect of the number of clusters (K).

- `benchmarks/kmeans/plot_*_results.py`
  Generates performance and clustering quality charts.

### Results

- `results/kmeans/`
  Contains raw benchmark results and summarized CSV files.

- `results/kmeans/plots/`
  Contains generated charts organized by experiment type.

## 3. Algorithm Workflow

### Sequential Processing

1. Generate or load the dataset.
2. Initialize K centroids.
3. Calculate the distance between each point and every centroid.
4. Assign each point to its nearest centroid.
5. Update the centroids using the mean of assigned points.
6. Repeat until convergence or the maximum number of iterations is reached.
7. Return the final centroids, labels, SSE, and number of iterations.

### Multi-core Processing

1. Divide the dataset into chunks.
2. Distribute chunks among multiple CPU processes.
3. Each worker assigns its points to the nearest global centroid.
4. Each worker calculates partial sums and counts for each cluster.
5. The main process aggregates the partial results.
6. Update the global centroids.
7. Repeat until convergence or the maximum number of iterations is reached.

### Distributed Processing (Dask)

1. Divide the dataset into chunks.
2. Distribute tasks among Dask workers.
3. Each worker processes its assigned chunk using the current global centroids.
4. Collect partial sums and counts from the workers.
5. Aggregate the results and update the global centroids.
6. Repeat until convergence or the maximum number of iterations is reached.

All execution modes start from the same initial centroids
to ensure a fair comparison and consistent clustering results.

The sequential engine also supports chunk-based processing,
but processes chunks one at a time without parallel execution.

## 4. Running K-Means

All commands should be executed from the project root directory.

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run All Execution Modes

```bash
python run_kmeans.py --n 100000 --k 3 --workers 3 --chunk 10000 --scheduling dynamic
```

### Run Sequential Mode

```bash
python run_kmeans.py --n 100000 --k 3 --modes sequential
```

### Run Multi-core Mode

```bash
python run_kmeans.py --n 100000 --k 3 --workers 3 --modes multicore
```

### Run Distributed Mode

```bash
python run_kmeans.py --n 100000 --k 3 --workers 3 --modes dask
```

### Run K-Means Using a CSV Dataset

```bash
python run_kmeans.py --csv data.csv --k 3 --workers 3
```

### Available Parameters

| Parameter | Description |
|---|---|
| --n | Number of generated data points |
| --features | Number of features |
| --k | Number of clusters |
| --workers | Number of workers |
| --chunk | Number of points per chunk |
| --scheduling | Static, dynamic, or balanced |
| --seed | Random seed for centroid initialization |
| --max-iter | Maximum number of iterations |
| --modes | Execution modes |
| --csv | Path to an existing CSV dataset |

## 5. Running Tests

### Algorithm Validation

```bash
python -m tests.test_kmeans
```

Validates the K-Means implementation against Scikit-learn.

### Engine Integration Tests

```bash
python -m tests.test_kmeans_engine
```

Verifies correctness across execution modes, scheduling strategies,
different chunk sizes, worker counts, and worker failure scenarios.

## 6. Running Benchmarks

Each benchmark configuration is repeated three times,
and the average performance metrics are calculated.

### Dataset Size Benchmark

```bash
python -m benchmarks.kmeans.benchmark
python -m benchmarks.kmeans.plot_results
```

### Worker Count Benchmark

```bash
python -m benchmarks.kmeans.worker_benchmark
python -m benchmarks.kmeans.plot_worker_results
```

### Chunk Size Benchmark

```bash
python -m benchmarks.kmeans.chunk_benchmark
python -m benchmarks.kmeans.plot_chunk_results
```

### Scheduling Strategy Benchmark

```bash
python -m benchmarks.kmeans.scheduling_benchmark
python -m benchmarks.kmeans.plot_scheduling_results
```

### K Values Benchmark

```bash
python -m benchmarks.kmeans.k_values_benchmark
python -m benchmarks.kmeans.plot_k_values_results
```

Benchmark results are saved as CSV files under `results/kmeans/`.

Generated charts are saved under `results/kmeans/plots/`,
organized by experiment type.

## 7. Experimental Results and Findings

### Dataset Size

- Sequential processing performed better for small datasets
  due to its minimal overhead.
- Multi-core processing benefited from larger datasets.
- For 1,000,000 points, multi-core achieved an execution
  speedup of approximately 1.78x.
- Dask introduced additional scheduling and communication overhead.

### Worker Count

- Increasing the number of workers reduced execution time
  in both multi-core and Dask modes.
- Multi-core achieved a speedup of approximately 1.85x
  with three workers.
- Parallel efficiency decreased as the number of workers increased.
- Increasing the number of workers does not always reduce total time.

### Chunk Size

- Very small chunks increased task scheduling and communication overhead.
- Very large chunks limited parallelism and worker utilization.
- A chunk size of 50,000 achieved the best measured execution
  performance for multi-core processing.
- A chunk size of 100,000 achieved the best measured execution
  performance for Dask.

### Scheduling Strategy

- Dynamic and balanced scheduling achieved nearly identical
  execution performance in multi-core mode.
- Balanced scheduling achieved the best average execution
  performance in Dask mode.
- The effectiveness of each scheduling strategy depends
  on the workload and execution environment.

### Number of Clusters (K)

- Increasing K increased computational workload and execution time.
- The number of iterations increased from 3 to 19 and 75
  for K values of 3, 5, and 10, respectively.
- SSE decreased as the number of clusters increased.
- All three execution modes produced matching SSE values
  and iteration counts for each tested K.
- A lower SSE does not necessarily indicate an optimal K.

### Performance Notes

- Speedup and efficiency were calculated using execution time
  (excluding setup time).
- Total time includes both setup and execution time.
- Sequential processing achieved the lowest total time
  in the conducted benchmark experiments.
- Performance results depend on hardware, dataset characteristics,
  and experiment configuration.
- Dask experiments were conducted on a local cluster,
  not across multiple physical machines.

## 8. Validation and Correctness

The K-Means implementation was validated against Scikit-learn
using the same initial centroids.

All 26 engine integration checks passed successfully.

| Test | Result |
|---|---|
| Centroids match Scikit-learn | PASS |
| SSE matches Scikit-learn within numerical tolerance | PASS |
| Number of iterations matches Scikit-learn | PASS |
| Consistency across execution modes | PASS |
| Static scheduling correctness | PASS |
| Dynamic scheduling correctness | PASS |
| Balanced scheduling correctness | PASS |
| No data points lost | PASS |
| Uneven chunk sizes | PASS |
| Single worker execution | PASS |
| More workers than chunks | PASS |
| Small dataset execution | PASS |
| Dask fault recovery | PASS |
| Multi-core fault recovery | PASS |

The results confirm that parallel and distributed execution
preserve the correctness of the K-Means algorithm
under the tested configurations.

## 9. Conclusion

The K-Means algorithm was successfully implemented from scratch
using Python and NumPy and integrated with the shared computational engine.

The implementation supports sequential, multi-core, and distributed
execution while maintaining consistent clustering results.

The experiments demonstrated that performance depends on dataset size,
number of workers, chunk size, scheduling strategy, and number of clusters.

Multi-core processing demonstrated execution-time improvements
for larger workloads, while sequential processing benefited from
minimal setup overhead.

The results also highlighted the importance of balancing computational
workload against parallelization and communication overhead.

All required K-Means experiments were completed, and the implementation
was successfully validated against Scikit-learn.