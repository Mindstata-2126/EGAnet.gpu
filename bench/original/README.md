# Pairwise assignment frequencies against the upstream R function

Input is a simulated matrix of bootstrap assignments with 2% missing values. The reference is EGAnet:::create_consensus at bce5f9a, used for plotting. It divides by all replicates, so we explicitly set denominator="all". This is different from the pairwise-complete default. Neither timing includes the bootstrap itself.

Each file contains item count, partition count, iteration, engine and elapsed seconds. The next two experiments use the standalone native build of bench/coassignment, compiled with -march=native. The updated scripts call the installed package for future comparisons.

- runs.txt: three rotating rounds including upstream. At 1,000 items and 10,000 partitions, medians were 19.392 s in upstream R, 51.07 ms in 16-thread C and 94.67 ms with CUDA. GPU timings ranged from 16.85 to 104.76 ms.
- series.txt: with no long R calculation between calls, median latency at that size was 51.67 ms in native C and 18.72 ms on CUDA. The 2.76x ratio applies to repeated calls. Both tests included output materialization.
- installed-series.tsv: separate run with EGA.optimization 0.3.0.9001 built using R defaults. All 96 outputs matched the corresponding upstream matrix. At 1,000 items, median elapsed time was 91.19 ms on CPU and 17.87 ms on GPU. The first 500-item CUDA call took 8.505 s including initialization. The 500-item mean including startup favored CPU. Do not mix ratios across builds.

From the repository root run Rscript bench/original/original.R or Rscript bench/original/series.R. Requires an NVIDIA GPU and compatible torch. The console prints the timings. Each comparison stops on the first mismatch.
