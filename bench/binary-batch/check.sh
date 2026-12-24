#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
PKG_CFLAGS="-fopenmp -ffp-contract=off" PKG_LIBS="-fopenmp" R CMD SHLIB --preclean batch.c polychoric_matrix.c
Rscript check-native.R
