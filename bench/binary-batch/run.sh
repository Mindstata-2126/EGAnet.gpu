#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
PKG_CFLAGS="-fopenmp -ffp-contract=off -mpopcnt" PKG_LIBS="-fopenmp" R CMD SHLIB --preclean batch.c polychoric_matrix.c
Rscript test.R
Rscript extra.R
Rscript compare.R 100 100 160 2 8 >repeat.log
Rscript noise.R
Rscript precise.R
mkdir "boot-$$"
cp api.R batch.so adapter.R boot.R ../../tests/testthat/fixtures/data.rds "boot-$$/"
(cd "boot-$$" && Rscript boot.R 300 12 1000 resampling)

