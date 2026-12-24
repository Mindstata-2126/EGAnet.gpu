#!/bin/bash
source workspace.sh
cd "$w"
PKG_CFLAGS="-fopenmp -ffp-contract=off" PKG_LIBS="-fopenmp" R CMD SHLIB batch.c polychoric_matrix.c
Rscript check-native.R
