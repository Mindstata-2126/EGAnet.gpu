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

## Evidence update · 2026-12-24

**Q01.** [Replicate 45](../bench/binary-batch/shared/trace.log) is a counterexample to inferring partition equivalence from coefficient equality. For the same synthetic 12-item dataset, seed 1 and 1,000 resamples, C16 gave identical correlations but different estimated networks and a 4-to-3 dimension change in replicate 45. The old and new wrappers gave the same trace. Test the regularization path, model selection and community algorithm separately before assigning cause. CPU and CUDA in the existing package instead differed at replicate 378, with unchanged dimension count.

**Q02–Q03.** [Shared-table results](../bench/binary-batch/shared/README.md). The gain is large in a binary batch, but the full bootstrap does not favor replacing the default. Next vary prevalence and independent sample size, and measure cache occupancy and eviction pressure. Include a no-reuse control and report the CPU/GPU crossover separately for each computational stage.

## Q05 · Which backend preserves the full solution on a difficult dataset?

**Evidence, December 24.** In the [100-item binary bootstrap](../bench/full160/README.md), replacing correlations alone preserved 150 of 160 partitions. Reusing the upstream network and community stages restored all 160. Compare the regularization path and EBIC decisions before attributing the divergence to a single cause. Test independent seeds and less extreme ratios of respondents to items.

## Q06 · How many repeated analyses justify GPU startup costs?

**Evidence, December 24.** The [co-assignment experiment](../bench/coassignment/README.md) found a crossover between 200 and 300 items at 10,000 synthetic partitions. The GPU saved about 36 ms on a 1,000-item matrix. Next measure total session time including first compilation, and compare sparse and dense approaches on realistic partitions. Repeat on other devices before suggesting an automatic threshold.

## When can a regularization path be shared across EBIC penalties?

The [binary experiment](../bench/full160/README.md) checks equality of solver inputs before reuse. Can we reproduce the same selected models on independent questionnaires near EBIC ties? Record the gap between the two best scores, solver inputs, graph equality and partition changes across compiler builds. Vary sample size and sparsity independently. Repeated timings on one seed cannot estimate the probability of disagreement.
