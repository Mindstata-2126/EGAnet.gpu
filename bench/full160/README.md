# Strict binary bootEGA benchmark

Use Linux, R, OpenMP, EGAnet bce5f9a2c8c537f6d0792db62b4cf856daa275b6 and glasso 1.11. Run in a clean Rscript environment without a CUDA context. From the repository root:

    bash bench/full160/refine/reproduce.sh test
    GLASSO_SRC=/absolute/path/glasso_1.11.tar.gz EXTRA_FLAGS=-mpopcnt bash bench/full160/refine/reproduce.sh full

Use -mpopcnt only on supporting CPUs. The script prints a new working directory. Full mode installs a second glasso build there, saves a fixed stock reference and writes paired.csv. The native flags disable fast math and contraction. Worker processes use one BLAS thread each.

[Input](input.R) uses seed 307, latent correlation 0.35 and complete binary responses coded 1 and 2. The bootstrap seed is 1. With as many variables as respondents, duplicate rows make positive-definite repair particularly relevant. The three rounds repeat the same data and seed. Round two reverses order.

[Results](refine/paired.csv) use reference for upstream, previous for batched exact correlations and balanced scheduling, and reuse for the same pipeline plus one cached glassopath result per process. Stock medians at 16 workers were 37.406, 34.845 and 17.681 seconds respectively. Native reuse took 11.728 seconds with 16 workers and 11.627 with 24. Their ranges overlap.

Gamma changes EBIC scoring. When the entire evaluated argument list of glassopath repeats, the wrapper returns the last path and EGAnet scores it again. The temporary binding is restored on exit. Restrict use to this pinned implementation, deterministic solver and fresh processes. The validation compares canonical partitions, missingness, dimensions, numeric correlations, graphs, stability summaries, TEFI and model attributes. It does not certify all R object metadata or generalize to other inputs.

Method notes: Gregg, Systems Performance, 2e (CPU profiling), McConnell, Code Complete, 2e (caching expensive results), Aho et al., Compilers, 2e §8.5.2 (common subexpressions). The reuse across calls is implemented explicitly in R. The compiler cannot infer it across the R/Fortran boundary.
