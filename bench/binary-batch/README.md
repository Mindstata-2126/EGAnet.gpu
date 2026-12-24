# EGAnet — a reproducible comparison of correlation estimators

**Question.** Can we reuse exactly repeated binary contingency tables without changing the coefficients, and how large are differences between estimators compared with bootstrap variability?

## Design
Linux under WSL2, R 4.3.3, GCC 13.3, Ryzen 9 9950X, RTX 5080. Use the EGAnet source at bce5f9a2c8c537f6d0792db62b4cf856daa275b6 (24 December 2026), EGA.optimization 0.3.0.9000 (now EGA.optimization 0.3.0.9001) and a CUDA-enabled torch installation. The upstream polychoric_matrix.c and .h are unmodified. The C batch interface is experimental. License and upstream authorship are recorded in UPSTREAM-LICENSE and UPSTREAM-DESCRIPTION. The runner is local, not an upstream EGAnet release.

In compare.R, seed 307, 100 respondents, 100 binary items from thresholded equicorrelated Gaussian data (latent correlation 0.35), 160 resamples of the same respondents, 4950 distinct pairs per resample. Eight timed calls per method after warm-up. The order rotates. The timings include the call from R, not cluster setup. EGAnet16 uses a pool of 16 fork workers and includes splitting and transferring matrices. Entries in the table are warm medians in seconds.

|Method | Seconds |
|---|---:|
|EGAnet::polychoric.matrix, sequential R loop|0.722917|
|Same function, 16 R workers|0.097778|
|EGA.optimization CPU 16|0.088641|
|EGA.optimization CUDA|0.052671|
|New C batch with reuse, one thread|0.062765|
|New C batch with reuse, 16 threads|0.016627|

The plain batch in plain-batch.log took 0.045459 s on 16 threads in a different run. The additional gain of roughly 2.73 times is an exploratory comparison across runs. The main benchmark in fast.log compares the six methods in the same run. Results do not predict speed on unrelated data.

## Why reuse is possible
For complete binary responses coded 1 and 2 with fixed sample size n, the ordered counts of upper-category X, upper-category Y and their intersection determine all four cells. We pack columns, count intersections with popcount, and check all three counts before reusing a result. Cache lifetime is one call. Collisions force recomputation. The actual solver is the upstream estimator. For other complete ordinal data or n above 1024 the code uses the ordinary batch estimator. Missing data and constant columns are deliberately rejected. No fast-math flags.

## Accuracy and sampling uncertainty
For each of 25,678 unique ordered tables, let a and b count low responses, c count joint low responses, u = qnorm(a/n), v = qnorm(b/n). Solve Phi2(u,v;rho)=c/n. For a=b=n/2 the exact formula is rho=sin(2*pi*(c/n-1/4)). Otherwise integrate Plackett's identity with rho=sin(theta), then use uniroot. See https://arxiv.org/abs/0912.2816. The numerical solution is a high-accuracy reference, not an exact symbolic certificate. For 202 tables the maximum residual against a separate conditional normal integral was 3.25e-15 in probability units. The symmetric subset contains 2541 estimates from 22 tables.

For each pair j, s_j is the sample SD of its 160 reference correlations. The largest |CUDA - EGAnet|/s_j over all pairs and resamples was approximately 0.00005059. Median s_j was 0.14095. The estimators agree closely at the scale observed here; the newer EGAnet kernel was closer to the reference (maximum absolute error 1.43e-9 versus 5.76e-6 for default CUDA). No proof of universal equivalence follows. This ratio describes the observed sample only. It is not a confidence bound or an estimate of population bias. Bootstrap samples reuse the same data; the 792,000 estimates are dependent. Zero cells, missing responses, rare categories and borderline communities deserve separate testing. The main binary benchmark has no boundary solutions.

## Separate end-to-end test
boot.R is a research harness. It substitutes only the resampled ordinal correlation step inside EGA.optimization for C16 in the current R process and checks that every replicate used it. Other stages retain the companion implementation. This is a separate five-category dataset of size 300 x 12 with 1000 resamples, seed 1. The binary shortcut does not apply. Against the current single-worker reference all 1000 partitions agreed after label normalization in each run. Missing masks matched and the maximum item stability difference was zero. Times were 3.061 s for EGAnet16, 0.245 s for C16, 0.215 s for companion CPU and 0.405 s for CUDA. This is not a complete rewrite of bootEGA in C.

## Reproduce
Use a fresh working copy. The script below writes new output files. The benchmark machine supports POPCNT. Remove -mpopcnt on other CPUs. The supplied logs and CSV contain the original results.  Do not load two batch.so libraries into the same R process.

    bash run.sh

Files: fast.log and plain-batch.log contain N, p, B, categories, round, engine, seconds, maximum absolute difference. Skip the first two version lines. noise.csv lists pairwise SDs and errors. roots.csv encodes tables as a*1000000+b*1000+c. precise.R measures the optional precise mode. tests run serially across timing arms to prevent hardware contention.

## CPU-only verification

Run `bash check.sh` from this directory with R, its development headers, GCC and OpenMP. The native tests use the pinned upstream C function without requiring CUDA. The full suite uses the version of EGAnet specified above. Run it from a disposable checkout because it regenerates CSV files. To reproduce the earlier uncached comparison, use plain-batch.c in place of batch.c in that copy.

The package source for this experiment is available at [the upstream commit](https://github.com/hfgolino/EGAnet/tree/bce5f9a2c8c537f6d0792db62b4cf856daa275b6/src). For the independent probability check see [Meyer, The Bivariate Normal Copula](https://arxiv.org/abs/0912.2816).
