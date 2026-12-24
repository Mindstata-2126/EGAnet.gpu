# CUDA · estimate many ordinal correlations

Run `Rscript examples/gpu/correlations.R` from the repository root after installing the package and a CUDA build of torch. The example requires working kernels. It processes 160 matrices, compares both companion paths with the upstream estimator and reports maximum absolute differences. The GPU is optional for the project.

For a full-pipeline comparison, see [the 160-resample study](../../bench/full160/README.md). A faster batch of correlations does not establish a faster or equally accurate bootstrap. GPU timings include CPU work inside the CUDA path.

## Reading for the next experiment

1. Hwu, Kirk and El Hajj, [Programming Massively Parallel Processors, fifth edition](https://shop.elsevier.com/books/programming-massively-parallel-processors/hwu/978-0-443-43900-1). Review tiled computation and reductions before changing the sparse network estimator.
2. Cheng, Grossman and McKercher, [Professional CUDA C Programming](https://www.wiley.com/en-in/professional-cuda-c-programming-p-9781118739310). Use the memory and concurrency chapters to design small kernel tests.
3. [GPU Programming with C++ and CUDA](https://www.packtpub.com/en-us/product/gpu-programming-with-c-and-cuda-9781805124542). Use the implementation examples as exercises.
4. NVIDIA, [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html). Check hardware-specific advice against the current toolkit.

Measure each change against the same reference, on the same data. Include CPU transfers, initialization and agreement checks.
