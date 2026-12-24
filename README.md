# EGA Optimization

**Which questionnaire items keep measuring the same thing when you resample respondents?** This project helps researchers check the stability of dimensions, inspect which items stay together, and test whether a faster implementation changes their conclusions. It is an independent companion to [EGAnet](https://github.com/hfgolino/EGAnet).

| Goal | Start here |
|---|---|
| Check dimension counts and partitions on a CPU | [CPU example](examples/cpu/README.md) |
| Compare repeated pairwise correlations using CUDA | [GPU example](examples/gpu/README.md) |
| See which items are assigned to the same community | [Co-assignment matrix](bench/coassignment/README.md) |
| Audit the full bootstrap against upstream EGAnet | [Full calculation](bench/full160/README.md) |
| Examine open methods questions | [Research questions](Научные%20вопросы/README.md) |

Install the R package as `EGA.optimization`. Earlier releases used `EGAnet.gpu`. Existing function names such as `bootEGA_gpu` are retained. Use `device="cpu"` or `device="cuda"` explicitly. The experimental batch and strict wrappers remain separate research scripts.

## New in the R package

Use the same function on either device to see which items stay together across replications. With a fitted bootEGA object named `fit`:

```r
library(EGA.optimization)
x <- as.matrix(fit$boot.wc)
a <- coassignment(x, device="cpu", threads=16, denominator="all")
# Optional on a CUDA machine
b <- coassignment(x, device="cuda", denominator="all")
stopifnot(identical(a,b))
```

The default denominator uses jointly observed assignments. Use `"all"` to match the [upstream comparison](bench/original/README.md). At 1,000 items and 10,000 synthetic partitions, repeated CUDA calls were 2.76x faster than a native 16-thread C baseline. For a single call, CPU avoids GPU startup costs. Existing R option prefixes change from `EGAnet.gpu.` to `EGA.optimization.`.

## What can I trust?

On one synthetic binary questionnaire with 100 respondents, 100 items and 160 bootstrap replicates, a reference-preserving CPU experiment produced **160 of 160 matching partitions** in each run. It took **30.18 s** versus **32.67 s** for upstream EGAnet in the same series. A separate hybrid experiment used CUDA to count joint responses and retained the upstream estimator and community detection. Its median was **30.77 s**, with matching outputs on the same workload.

A faster experimental configuration took **12.98 s** but matched only **150 of 160 partitions**. Do not treat it as interchangeable with the upstream analysis. The measured acceleration of a single step does not transfer to the full method.

[Installation](#try-it) · [Timings and accuracy checks](bench/full160/README.md) · [Numerical methods](CLEANROOM.md)

## Where does the GPU help?
For **co-assignment after bootstrapping**, our CUDA kernel processed 1,000 items across 10,000 synthetic partitions in 18.08 ms versus 54.40 ms on 16 CPU threads, with identical output. For 100 items the CPU won. [See the crossover](bench/coassignment/README.md).

For **five-category correlation batches**, CUDA also beat the package CPU path in the tested workloads. [See the estimator comparison](bench/full160/README.md#five-category-correlation-study).


Use the separate GPU exercises to measure your workload. In a profile of the original CUDA bootstrap, network estimation took 28.49 seconds of a 43.50-second call. The same stage took 2.93 seconds on the CPU. The project therefore evaluates devices separately for each stage, with a reference check before interpreting timings.


## New experiment · Shared reuse across threads

For a batch of binary questionnaires, many item pairs produce identical contingency tables. Sharing previously computed estimates across threads reduced the correlation stage from **17.92 ms to 3.02 ms** in an interleaved comparison with the earlier C wrapper. A repeat measured 16.45 ms and 2.97 ms. Both runs used 160 resamples of 100 respondents answering 100 binary items.

In the six-way benchmark, the new wrapper took **2.89 ms** versus 105.57 ms with 16 EGAnet workers and 724.41 ms in a sequential R loop. All 792,000 coefficients matched. These figures apply only to the correlation step. **They do not imply an equivalent speedup for bootEGA.**

A separate 12-item binary test exposed an important limit. All correlation matrices matched, yet one of 1,000 resamples yielded three dimensions instead of four. The discrepancy also occurred before the optimization. The experimental code remains separate from the package default.

[Reproduce the new results](bench/binary-batch/shared/README.md) · [Inspect replicate 45](bench/binary-batch/shared/trace.log)

## First experiment with a per-thread table

In 160 bootstrap samples of a synthetic questionnaire with 100 respondents and 100 binary items, **792,000 pairs of responses produced just 25,678 distinct ordered contingency tables**. With a fixed sample size and coding, those counts determine the tetrachoric estimate. A new C wrapper checks the counts before calling the [December 24 EGAnet estimator](https://github.com/hfgolino/EGAnet/commit/bce5f9a2c8c537f6d0792db62b4cf856daa275b6). It reuses exact matches within a batch.

| Correlation stage | Warm median, 8 runs |
|---|---:|
| EGAnet, sequential R loop | 722.9 ms |
| EGAnet, 16 R workers | 97.8 ms |
| EGA.optimization, 16 CPU threads | 88.6 ms |
| EGA.optimization, RTX 5080 | 52.7 ms |
| Experimental C wrapper, 1 thread | 62.8 ms |
| Experimental C wrapper, 16 threads | **16.6 ms** |

On this workload the 16-thread wrapper was **43.5× as fast as the sequential loop and 5.9× as fast as the parallel R benchmark**. All 792,000 estimates matched the reference exactly. The wrapper lives in the experiment directory. Installing the package alone does not enable it. The numbers measure correlation estimation only.

The CUDA path differed from the December 24 reference by at most 0.00000577. For each of 4,950 item pairs we divided the largest absolute discrepancy by that pair’s bootstrap standard deviation. The largest ratio was about **0.0051%**. A small coefficient difference could still affect a borderline community decision. [Methods and data](bench/binary-batch/README.md) · [Pairwise errors](bench/binary-batch/noise.csv)

## Earlier end-to-end bootEGA experiment

The following timings use EGAnet 2.4.1 and the December 18 development snapshot labeled 2.5.0. They predate the December 24 fixes. The binary-table optimization above does not apply to this five-category dataset.

We used the same synthetic matrix for every run: 300 respondents, 12 five-category items, four correlated factors. We used seed 1, 1,000 replicates and three measured calls per cell. The table reports median elapsed seconds with a monotonic clock. Each engine also ran 20 warm-up replicates before timing.

| EGAnet version | Bootstrap | EGAnet 1 worker | EGAnet 16 workers | CUDA | CPU 16 threads | CUDA speedup |
|---|---|---:|---:|---:|---:|---:|
| 2.4.1 | parametric | 7.587 | 2.919 | 0.471 | 0.302 | 6.20x |
| 2.4.1 | resampling | 8.991 | 3.077 | 0.411 | 0.232 | 7.49x |
| 2.5.0 | parametric | 7.889 | 3.005 | 0.477 | 0.291 | 6.30x |
| 2.5.0 | resampling | 8.342 | 3.024 | 0.410 | 0.229 | 7.38x |

The speedup column compares CUDA with the **16-worker EGAnet** baseline. This measures the whole implementation, including algorithm and batching changes. The companion's CPU backend was fastest here. If you have a comparable CPU, try that first. The timings exclude installation and warm-up. A fresh GPU process may spend much longer on initialization and kernel compilation than on the computation itself.

**Agreement.** Both accelerated paths matched the single-worker EGAnet reference on all 1,000 bootstrap partitions for each version and bootstrap type, in every measured call. The maximum observed item-stability difference was zero. Community labels were compared after renumbering in order of first appearance. Missing-value masks were checked separately. We also compared the empirical dimension item-stability vector. A match on this matrix does not establish equality on other inputs, particularly for near-ties or different random-number streams.

[Raw timings and warm-ups](bench/timings.csv) · [Benchmark script](bench/compare.R) · [Numerical methods](CLEANROOM.md)

## Try it

Install R, a C compiler and the R build tools. Use a recent R package library. The CUDA backend requires a compatible NVIDIA driver and CUDA-enabled libtorch. For GPU installation follow the [torch instructions](https://torch.mlverse.org/docs/articles/installation.html).

```r
install.packages(c("EGAnet", "torch", "igraph", "testthat", "glasso", "psych", "mvtnorm"))
torch::install_torch()
```

From the repository root, run `R CMD INSTALL .` and then in R:

```r
library(EGA.optimization)
X <- readRDS("tests/testthat/fixtures/data.rds")$data$four
device <- "cpu"
set.seed(1)
b <- bootEGA_gpu(X, iter = 1000, type = "resampling", seed = 1,
                 device = device, ncores = 16, louvain.rng = "caller",
                 plot.itemStability = FALSE, verbose = FALSE)
table(b$boot.ndim)
```

Requesting CUDA explicitly fails when the backend cannot initialize. The package also exposes `EGA_gpu()`, `UVA_gpu()`, `polychoric_gpu()`, `EBICglasso_gpu()` and `walktrap_gpu()`. Run `?bootEGA_gpu` for options and limitations.

## Reproduce and challenge the result

1. Run `Rscript tools/check-local.R` from the source root. Run the fixture tests against EGAnet 2.4.1. CUDA tests run when the backend is available.
2. Run `Rscript bench/compare.R bench/local/run1` on a CUDA machine. Use a fresh output directory each time. The reference and accelerated functions use the same EGAnet installation. Start a new R process when switching versions.
3. For the development comparison we installed the unmodified [EGAnet commit 8b794c4](https://github.com/hfgolino/EGAnet/commit/8b794c474c5b86d9508180406f7d93ce5da5789a) into an isolated R library. Run `Rscript tools/check-upstream.R` for the two CPU smoke tests on either version. Internal EGAnet interfaces can change.
4. The fixture generators in `tools/` use synthetic populations. Run `make_fixtures.R` then `make_fixtures_conv.R` under EGAnet 2.4.1 if you want to regenerate the reference data. The 2.5.0 benchmark uses the very same input.

Test system: R 4.3.3, Linux under WSL2, AMD Ryzen 9 9950X, NVIDIA RTX 5080 (driver 617.42), torch 0.17.0, igraph 2.3.4, Matrix 1.6-5. Environment: `OMP_NUM_THREADS=16`, `OPENBLAS_NUM_THREADS=1`. These are local timings from one machine. The three trials repeat one seed to measure time variation. They are not independent validation samples.

**A useful next test** would be a small synthetic or public example with unstable dimensions, sparse categories or nearly tied model selections. Please report the seed, reference version, item count and which outputs diverge. Do not send participant data.

## License and citation

AGPL-3.0-or-later. See [LICENSE](LICENSE), [third-party notices](inst/COPYRIGHTS) and [CITATION.cff](CITATION.cff). Please cite EGAnet and its underlying methods in research using this software. This review build is independent of the EGAnet maintainers.
