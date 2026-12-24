# EGA Optimization

How much of a bootstrap stability analysis can we reuse without changing which items cluster together? This independent R project tests that question against [EGAnet](https://github.com/hfgolino/EGAnet/tree/bce5f9a2c8c537f6d0792db62b4cf856daa275b6).

## Strict CPU experiment · complete binary data

Median wall time for 160 resamples of one simulated 100 × 100 questionnaire, three runs per configuration on a Ryzen 9 9950X. All rows use 16 R workers.

| glasso build | EGAnet | Strict pipeline | Ratio within build |
|---|---:|---:|---:|
| Stock | 37.406 s | 17.681 s | 2.12× |
| Local, native instructions | 25.194 s | 11.728 s | 2.15× |

The combined ratio of 3.19× includes recompiling glasso. All 160 partitions, dimension counts, correlation matrices and networks matched the fixed reference in each run. The experiment uses private R functions in isolated processes. Installing EGA.optimization alone does not activate it.

[Reproduce the CPU experiment](bench/full160/README.md) · [All measurements](bench/full160/refine/paired.csv) · [Open questions](Научные%20вопросы/README.md)

For the [binary correlation stage alone](bench/binary-batch/shared/README.md), 792,000 estimates took 724.41 ms in sequential EGAnet, 105.57 ms with 16 R workers and 2.89 ms in shared C with 16 threads. The 250.7× ratio uses the sequential baseline. The two benchmarks draw different resamples.

## GPU application · repeated co-assignment matrices

Given existing partitions, count how frequently each pair of items shares a community. With 10,000 simulated partitions and 2% missing assignments, the denominator is all partitions, as in the upstream plotting function.

| Items | Native C, 16 threads | CUDA | Ratio |
|---|---:|---:|---:|
| 500 | 10.84 ms | 6.22 ms | 1.74× |
| 1,000 | 51.67 ms | 18.72 ms | 2.76× |

Medians of 24 repeated calls per backend including output materialization. Startup and idle periods can reverse the advantage. [GPU example](examples/gpu/README.md) · [Timing protocol and variability](bench/original/README.md)

The results above apply only to the named experiments. Other research prototypes in the repository are outside the strict comparison. See [provenance](CLEANROOM.md) and [license](LICENSE).
