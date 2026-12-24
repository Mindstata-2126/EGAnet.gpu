# CUDA co-assignment example

With EGA.optimization installed and CUDA available, run `Rscript bench/original/series.R`. It checks every output against EGAnet. The installed build can differ in speed from the standalone native build.

For an existing matrix x with one row per partition and one column per item:

    cpu <- EGA.optimization::coassignment(x, "cpu", 16L, "all")
    gpu <- EGA.optimization::coassignment(x, "cuda", 16L, "all")
    stopifnot(identical(cpu, gpu))

Keep the process warm for repeated calls. For a single matrix, include initialization in the timing.
