# Which items stay together?

A questionnaire may yield partitions with different numbers or labels of communities across bootstrap replications. For each pair of items, count how often the two receive the same label, divided by the number of replicates in which both have an assignment. A missing pair has an undefined probability (NA). The result is invariant to arbitrary renumbering within each replicate.

This is a **post-processing stage**. It starts with a B by p matrix of memberships, not raw item responses. A large value describes frequent co-assignment. It is not a significance test or a reliability coefficient.

## Try it

Use R with GCC and OpenMP. The CUDA example additionally needs the companion package, its NVRTC bindings and a compatible NVIDIA GPU. From this directory run:

    PKG_CFLAGS="-fopenmp -march=native" PKG_LIBS="-fopenmp" R CMD SHLIB pairs.c
    Rscript test.R cpu
    Rscript test.R

Then in R, with a bootEGA result named fit:

    source("pairs.R")
    x <- as.matrix(fit$boot.wc)
    stopifnot(is.numeric(x), all(is.na(x) | (is.finite(x) & x == trunc(x) & abs(x) < 2^31)))
    storage.mode(x) <- "integer"
    cpu <- coassignment(x, "cpu", threads=16L)
    gpu <- coassignment(x, "cuda")
    stopifnot(identical(cpu,gpu))

Use integer membership labels with missing values represented by NA. For a CUDA-free run omit the last two R statements and the GPU test. The implementation is experimental and is not installed as an exported function.

## Results

We generated synthetic partitions with five starting groups, random reassignment of 10% of entries and 2% missing labels. Times include host-to-device and device-to-host copies, symmetric output and normalization in R. They exclude input generation, compilation and initial warm-up. Each case used eight timed calls per method with alternating order. CPU baseline: C with OpenMP SIMD, native compiler target, 16 threads on a Ryzen 9 9950X. GPU: RTX 5080, one warp per pair, adjacent lanes reading adjacent rows, shuffle reduction. Both paths compute integer counts before division.

| Items | Replicates | CPU ms | CUDA ms | CPU time / CUDA time |
|---:|---:|---:|---:|---:|
|100|10000|0.94|2.44|0.38|
|200|10000|2.10|3.01|0.70|
|300|10000|4.46|4.02|1.11|
|400|10000|7.48|5.16|1.45|
|500|10000|11.33|6.77|1.67|
|750|10000|27.94|10.88|2.57|
|1000|10000|54.40|18.08|3.01|

Second series, seed 882. At 1,000 items this evaluates 499,500 distinct pairs across 10,000 partitions. In the first series (seed 307) the same size measured 58.67 ms vs 17.98 ms, or 3.26×. At 300 items and 5,000 replicates the CPU still won. The crossover is specific to workload and hardware. This saves tens of milliseconds per large matrix, which matters primarily in repeated simulation studies.

All 192 timed results matched the CPU matrix exactly. Sixteen smaller matrices also matched independent R counts, including empty denominators, missing values, relabeled communities and replicate counts around warp boundaries.

Run `EXTRA_FLAGS=-march=native bash check.sh gpu` to reproduce in a temporary directory. [First series](timings.txt) and [second series](crossover.tsv) are whitespace-delimited: items, replicates, round, device, elapsed seconds. The design follows the treatment of warp scheduling, memory coalescing and reductions in Hwu et al., chapters 4, 6 and 10, and the [NVIDIA best practices guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html).
