# Research questions · Научные вопросы

This is a running record of questions that could change how a researcher interprets an EGA result. [First experiment and code](../bench/binary-batch/README.md) · [Project overview](../README.md)

## Q01 · When does a numerical difference change the number of dimensions?

**Open · 2026-12-24.** In one binary benchmark, the largest discrepancy between CUDA and the current EGAnet estimator was about 0.0051% of the corresponding pair’s bootstrap SD. This compares two errors on a common scale. It does not bound changes in community assignments.

Generate independent datasets around a transition between one and two factors. Vary cross-loadings and factor correlation. Reuse the same resampling indices and random streams across implementations. Log the first disagreement at the correlation matrix, EBIC choice, edge set, partition or item stability. Report both the rate of disagreement and uncertainty across independent datasets. Keep the first reproducible counterexample.

## Q02 · When does exact table reuse save time?

**Open · 2026-12-24.** The binary experiment contained 25,678 distinct tables among 792,000 estimates. Distinct tables and cache hits are different quantities. Each thread has its own cache and collisions lead to recomputation.

Interleave the plain and cached wrappers at the same thread count in the same session. Vary sample size, item prevalence and batch size. Record hits, misses, per-batch time and peak memory. Retain cases where caching is slower. Require exact agreement with the same upstream solver before comparing performance.

## Q03 · When should a researcher choose CUDA?

**Open · 2026-12-24.** CUDA beat the package CPU path on the binary correlation stage. The new C wrapper was faster still. On a separate five-category bootEGA task the package CPU path won.

Measure end-to-end wall time across sample sizes, item counts, categories, missingness and batch sizes. Report cold and warm runs separately. Include transfers, compilation and any CPU fallback. Establish a crossover on held-out cases before changing automatic device selection.

## Q04 · What happens near the limits of the estimator?

**Open · 2026-12-24.** The current binary experiment had no boundary solutions. Its symmetric subset allows a closed-form check. The remaining estimates use numerical integration and root finding.

Test rare responses, empty cells, constant items and near-perfect correlations separately. Specify the empty-cell convention before fitting. Use the analytic result for symmetric tables and independently evaluated probability residuals elsewhere. Report invalid inputs and failed fits alongside successful estimates.

## Adding evidence

Keep question IDs stable. Append a dated entry under the relevant question with the reference commit, data generator and seed, comparison, result, limitation and a relative link to the script and raw measurements. Distinguish exploratory results from independent replications. Never include participant records.
