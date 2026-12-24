# Reusing binary tables across workers

The new experimental C wrapper shares one table of completed results across all OpenMP workers in **one call**. It only reuses an estimate if the complete ordered key matches. The cache stores 131,072 entries, about 2 MiB on the test machine. Only one thread can publish a given slot. Readers use acquire/release ordering. Busy slots and long collision chains fall back to the original solver. No results persist across calls.

## Benchmark on December 24, 2026

Same machine, reference and warm protocol as the [earlier experiment](../README.md). The comparison uses R 4.3.3, GCC 13.3, EGAnet bce5f9a, EGA.optimization 0.3.0.9000, Ryzen 9 9950X and RTX 5080. We fixed seed 307 and rotated the timing order for eight rounds. The reference runs before the first comparison. All 792,000 pair estimates in every C16 call matched the upstream solver exactly. Initialization of the process pool and CUDA is excluded.

| Method | Median ms |
|---|---:|
| Sequential EGAnet loop in R | 724.414 |
| EGAnet in 16 R workers | 105.571 |
| Package CPU | 89.338 |
| Package CUDA | 50.750 |
| New wrapper, one thread | 21.998 |
| New wrapper, 16 threads | 2.890 |

This is a high-reuse workload with 25,678 distinct tables. **The optimization itself** is better isolated by the second interleaved trial with seed 307. The previous wrapper took 17.917 ms and the shared wrapper took 3.018 ms (5.94×). On seed 441 the times were 17.306 and 2.936 ms (5.89×). The much larger ratio versus a sequential R loop combines batching, parallelism and reuse. There is no corresponding claim for the entire bootstrap.

## Experiments behind the selection

- Divakar Viswanath, Scientific Programming and Computer Architecture, PDF pp. 170–171. Fused conversion and validation remove a serial pass. Allocating cache pages on first use on each thread did not consistently help.
- Agner Fog, Optimizing software in C++, section 15.1. Shared table lookup with exact key comparison gave the largest improvement. AVX2 mask packing on top gave inconsistent gains, so the selected implementation does not require AVX2.
- Hager and Wellein, Introduction to High Performance Computing for Scientists and Engineers. The available preview, pp. 18–19, motivates measuring scalability. In a separate experiment across three seeds, 16 threads took 3.36–4.11 ms vs 22.50–24.28 ms on one thread. Ten observations per cell. Timing varies with load and run order.

## Reading the files

- compare.log uses the same columns as the parent fast.log. C1 and C16 now refer to the shared wrapper. The two initial lines are package versions.
- first.tsv and second.tsv are space-delimited without headers. Fields are seed, N, items, batches, categories, round, variant, elapsed seconds. old is the parent wrapper, fused combines validation and conversion, local initializes tables on the owning thread, simd adds AVX2 packing, shared uses the new common lookup table, simd-shared adds AVX2 to shared. Every measured output was compared with old. The two series contain 420 timed calls.
- scale.tsv contains seed, round, threads and seconds. Each output was compared with the upstream single-matrix C routine. Seeds 902 and 1306 were held out during tuning.
- The two times files contain N, items, resamples, method, round, backend, seconds, matched partitions, matching missing masks and maximum item-stability discrepancy. The C16 label replaces only the correlation step in the companion's pipeline.

## Full bootstrap and limitations

For 300 respondents and 12 five-category items, all 1,000 partitions matched in all three rounds. C16 took 0.276 s vs 0.215 s for the existing package CPU path. For 12 binary items, C16 took 0.356 s vs 0.276 s for the package CPU path. **Do not replace the general default** on the basis of the correlation microbenchmark.

For binary data, C16 reproduced every reference correlation matrix but produced three rather than four dimensions in replicate 45. The earlier wrapper reproduced the same discrepancy. In the package CPU and CUDA paths a different item membership occurred at replicate 378 without changing the dimension count. See trace.log. These are reproducible observations, not an attribution to a particular estimator or community algorithm.

## Reproduce

Start in this directory. Run bash reproduce.sh from a clean checkout with the same dependencies as the parent experiment. This script uses GCC and POPCNT on x86-64. For the portable CPU checks use bash check.sh. For the optional ablation experiments, run bash ablate.sh with AVX2 available. All scripts write to temporary working copies and report their location.

A complete independent execution of ablate.sh is recorded in repeat-first.tsv and repeat-second.tsv. It repeated the same seeds and 420 timing checks. The shared variant was 5.54× and 6.03× faster than the previous wrapper on the two 100-item datasets. These are replications of timing, not additional independent samples.
