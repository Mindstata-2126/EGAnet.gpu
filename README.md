# EGAnet.gpu

**How fast can we run 1,000 bootstrap replications while keeping the same community assignments?** This experimental R package runs exploratory graph analysis on an NVIDIA GPU or a multicore CPU. It is a companion to [EGAnet](https://github.com/hfgolino/EGAnet). No changes to the upstream package are required.

## First experiment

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
library(EGAnet.gpu)
X <- readRDS("tests/testthat/fixtures/data.rds")$data$four
device <- if (isTRUE(gpu_info()$kernels)) "cuda" else "cpu"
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
