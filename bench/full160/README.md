# Do faster bootstraps reproduce the reference solution?

## Workload

R 4.3.3 on Linux (WSL2), Ryzen 9 9950X, 16 workers, RTX 5080. Reference [bce5f9a](https://github.com/hfgolino/EGAnet/commit/bce5f9a2c8c537f6d0792db62b4cf856daa275b6), experimental companion 0.3.0.9000. Run from a clean process. [Input](input.R) generates 100 respondents and 100 binary items, seed 307, latent correlation 0.35. We used resampling with 160 replicates and bootstrap seed 1. This uses the same original questionnaire and batch size as the 792,000-pair microbenchmark. EGAnet generates its own resampling indices. The microbenchmark and the full bootstrap do not share a frozen index array.

Reported times are medians of three measured runs. Repeated runs with the same seed describe timing variability, not three independent studies. The workload has as many variables as respondents. Resampling introduces duplicate rows. Positive-definite repair is unusually important here.

## Original comparison

[Raw results](results.csv). Every backend had a separate 20-replicate warm-up. The reference was the first one-worker upstream run. Partitions were compared after relabeling by first appearance. An exact dimension count is a weaker check than an exact partition.

| Full procedure | Seconds | Same partitions / 160 | Same counts / 160 | Maximum item stability difference |
|---|---:|---:|---:|---:|
| EGAnet, one worker | 305.516 | 160 | 160 | 0 |
| EGAnet, 16 workers | 34.564 | 160 | 160 | 0 |
| Companion CPU | 13.513 | 149 | 153 | 0.025 |
| Companion with upstream C correlations | 12.982 | 150 | 154 | 0.025 |
| Companion CUDA | 43.126 | 149 | 153 | 0.025 |

When we replaced the correlation step with the pinned estimator, all correlation matrices matched. The largest absolute network difference remained 0.04297. The first observable divergence was therefore downstream of correlation estimation. This does not establish the cause of every changed assignment.

## Reference-preserving path

[Raw paired comparison](strict.csv). This separate experiment included setup inside the timed calls and cycled method order. The original EGAnet took 32.665 s. The round-robin variant took 31.675 s. The alternative schedule, distributing samples sorted by mean absolute correlation across workers, took 30.181 s. This modest reduction (~7.6% of elapsed time versus the paired upstream baseline) is specific to this machine and sample. The result does not isolate scheduling from the change in parallel runtime.

We keep the upstream resampling routine, precompute each batch of binary correlations in a single native thread and use forked R workers for the remaining original EGAnet operations. Each worker checks the identity of the input to the cached computation. No installed package files change. The adapter checks that every replicate consumed one cached result. Each run matched all partitions, dimension counts, missing assignment masks, correlations, networks, empirical item stability and TEFI. This is a pinned research harness for complete binary data on Linux, not a general replacement for bootEGA. Use a fresh Rscript process without an initialized GPU context or multithreaded BLAS.

## Profiling

[Stage times](profile.csv), one run per backend, CPU overlap disabled to isolate stages. These single-run timings are separate from the benchmark medians. Wall time around R calls includes CPU preparation, GPU synchronization and copies. No hardware counters were collected. Stage totals may omit setup and summary work.

| Stage | CPU seconds | CUDA path seconds |
|---|---:|---:|
| Generation | 0.001 | 0.001 |
| Correlations including positive-definite repair | 11.857 | 11.071 |
| EBICglasso | 2.927 | 28.491 |
| Community detection | 0.040 | 3.361 |
| Unidimensionality | 0.470 | 0.228 |
| Full call | 15.656 | 43.501 |

The main gap is in network estimation. The baseline CUDA kernel assigns one warp per replicate. For 160 replicates and four warps per block this gives 40 blocks. The Walktrap launch has 160 threads in just three blocks. Limited parallel work is a plausible explanation. We have not measured achieved occupancy or isolated memory stalls.

## Exploratory split

All 160 matrices entered the repair step in the instrumented mixed run. The experiment distributes Matrix::nearPD across 12 persistent R workers, with CPU network estimation. Warm calls after worker setup took 4.658 s on CPU and 5.067 s using CUDA correlations. Pool setup took 0.93 s and is excluded. All six calls matched the companion CPU reference on the reported numerical outputs. This is **not** full upstream equivalence. Do not substitute this path for the reference without checking your data.

## Reading and method

- Higham, *Accuracy and Stability of Numerical Algorithms*, sections 1.6 and 8.1. Compare numerical outputs before interpreting changes in discrete assignments. No formal backward-error bound is claimed.
- Hager and Wellein, *Introduction to High Performance Computing for Scientists and Engineers*, section 6.1.6. Measure load distribution and worker overhead.
- Hwu, Kirk and El Hajj, *Programming Massively Parallel Processors*, fifth edition, sections 4.5–4.7 and 6.1–6.5. Test launch geometry and movement of data.
- [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html). Profile a realistic workload, compare against a reference, and remeasure after each change.

## Run

From the project root, install the pinned EGAnet and the companion package. Use bash bench/full160/check.sh test for two small CPU examples. Use bash bench/full160/check.sh strict for the strict benchmark. Use EXTRA_FLAGS=-mpopcnt bash bench/full160/check.sh full for the full suite on an x86-64 machine with POPCNT and CUDA. Each run prints the path of a fresh temporary output directory. The full suite can take more than 20 minutes. Do not run timing jobs concurrently.

## CUDA experiments

- [tune.R](tune.R) changed the EBICglasso launch from 128 threads per block to 32, and the Walktrap launch from 64 to one. In a two-round exploratory comparison the total went from 43.99 and 43.05 s to 36.30 and 34.58 s. Matrices, membership assignments, dimension counts, TEFI and numerical stability scores matched the original CUDA output. This does not repair its upstream disagreements.
- [mixed.R](mixed.R) measured the exploratory split described above. [Results](mixed.log).
- [hybrid.R](hybrid.R) uses a separate CUDA process for double-precision batched Gram matrices on 0/1 data. The integer counts are exactly representable at this size. We reconstruct one representative table per key and evaluate the upstream solver on CPU. The 792,000-pair precheck and worker startup took 2.23 s combined, excluded from the three runs. The full calls took 30.926, 30.768 and 30.017 s, including interprocess communication. The strict hybrid matched a fresh upstream run on all listed outputs. See [the log](hybrid.log). The CPU-only strict path remains competitive.
- Comparisons target actual output arrays and numerical measures of item and dimension stability, not the entire R object or its metadata. Timings of the separate profiling, scheduling and hybrid experiments are not paired with one another.

Use bash check.sh gpu to run the added profiles and CUDA comparisons in a fresh directory. Use a computer with at least 16 CPU threads, sufficient memory for a 12-worker R pool and an NVIDIA GPU. All experimental overrides end when the Rscript process exits.

## Five-category correlation study

[ordinal.tsv](ordinal.tsv) contains N, p, B, seed, round, engine, seconds, maximum error against the corresponding CPU path, and maximum error against the upstream C reference. Five trials per method, two seeds, three workloads, 150 measurements. Default CUDA matched the default companion CPU values exactly in these tests. With 100 items and 160 batches, N=300, CUDA took about 0.15 s versus 0.23–0.25 s on the CPU. At N=1000 with 80 batches the upstream C wrapper was faster. Against the newer upstream estimator, the maximum observed default-path discrepancy across all workloads was 0.000643 or less. The precise option is a separate estimator. Its CPU and GPU outputs were close but not bitwise identical.
